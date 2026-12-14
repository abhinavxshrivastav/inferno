"""`inferno` - the command line entry point.

    inferno env                    what this machine can actually run
    inferno zoo                    list the built-in models
    inferno bench resnet50 ...     run a sweep and print the comparison table
    inferno api                    start the control plane
    inferno worker                 start a GPU worker that pulls jobs from the API

The CLI talks to the same core library the worker uses, so a number you get here is the
number the dashboard would record.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from inferno.core.config import (
    BenchmarkSpec,
    Constraints,
    EngineName,
    ModelRef,
    Precision,
    TrtProfileMode,
)
from inferno.settings import settings

app = typer.Typer(
    add_completion=False,
    help="Inferno - GPU inference benchmark & optimization platform",
    no_args_is_help=True,
)
console = Console()


def _split(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


@app.command()
def env() -> None:
    """Check what this machine can run, and record the fingerprint every result carries."""
    from inferno.core.env import capability_report
    from inferno.engines.registry import all_availability

    info, checks = capability_report(settings.gpu_index)

    table = Table(title="Inferno environment", show_lines=False)
    table.add_column("check")
    table.add_column("", width=3)
    table.add_column("detail", overflow="fold")
    for name, ok, detail in checks:
        table.add_row(name, "[green]OK[/]" if ok else "[red]--[/]", str(detail))
    console.print(table)

    device = "cuda" if info.get("cuda_available") else "cpu"
    eng = Table(title=f"Engines (device={device})")
    eng.add_column("engine")
    eng.add_column("", width=3)
    eng.add_column("detail", overflow="fold")
    for name, (ok, detail) in all_availability(device).items():
        eng.add_row(name, "[green]OK[/]" if ok else "[red]--[/]", detail)
    console.print(eng)

    console.print(f"fingerprint: [bold]{info['fingerprint_hash']}[/]  ({info['os']})")
    if not info.get("cuda_available"):
        console.print(
            "[yellow]No CUDA device.[/] Benchmarks will run on the CPU, which is useful for "
            "testing the plumbing but says nothing about GPU performance."
        )


@app.command()
def zoo() -> None:
    """List the built-in models."""
    from inferno.models.zoo import list_zoo

    table = Table(title="Model zoo")
    table.add_column("name")
    table.add_column("task")
    table.add_column("input")
    table.add_column("why it is here", overflow="fold")
    for entry in list_zoo():
        table.add_row(
            entry.name,
            entry.task,
            "x".join(map(str, entry.input_shape)),
            entry.description,
        )
    console.print(table)


@app.command()
def bench(
    model: Annotated[str, typer.Argument(help="Zoo model name, or a path to an .onnx file")],
    engines: str = typer.Option("pytorch,onnxruntime,tensorrt", help="Comma separated"),
    precisions: str = typer.Option("fp32,fp16", help="fp32 (strict), tf32, fp16"),
    batch_sizes: str = typer.Option("1,8,16,32"),
    device: str = typer.Option("cuda", help="cuda or cpu"),
    iters: int = typer.Option(300, help="Timed iterations per repeat"),
    repeats: int = typer.Option(3, help="Independent repeats of the latency phase"),
    warmup: int = typer.Option(50, help="Warmup iterations (also >= --warmup-seconds)"),
    warmup_seconds: float = typer.Option(2.0),
    throughput_iters: int = typer.Option(100),
    cooldown: float = typer.Option(0.0, help="Seconds between repeats; use on a laptop"),
    pretrained: bool = typer.Option(True, help="--no-pretrained uses random weights (no download)"),
    trt_profile: str = typer.Option("per_batch", help="per_batch | shared"),
    objective: str = typer.Option("throughput", help="throughput | latency | memory | cost"),
    max_p99_ms: float = typer.Option(None, help="Latency SLO for the recommendation"),
    gpu_hourly_usd: float = typer.Option(None, help="Enables cost per 1M inferences"),
    out: Path = typer.Option(None, help="Write the full result JSON here"),
    workdir: Path = typer.Option(None, help="Where run logs and artifacts go"),
) -> None:
    """Benchmark one model across engines, precisions and batch sizes."""
    from inferno.core.sweep import run_sweep

    if model.endswith(".onnx"):
        from inferno.models.export import onnx_input_spec

        path = Path(model).resolve()
        input_name, shape, _ = onnx_input_spec(path)
        ref = ModelRef(
            name=path.stem, source="onnx", path=path, input_name=input_name, input_shape=shape
        )
    else:
        from inferno.models.zoo import model_ref

        ref = model_ref(model, pretrained=pretrained)

    spec = BenchmarkSpec(
        model=ref,
        engines=[EngineName(e) for e in _split(engines)],
        precisions=[Precision(p) for p in _split(precisions)],
        batch_sizes=[int(b) for b in _split(batch_sizes)],
        device=device,  # type: ignore[arg-type]
        iters=iters,
        repeats=repeats,
        warmup_iters=warmup,
        warmup_seconds=warmup_seconds,
        throughput_iters=throughput_iters,
        cooldown_s=cooldown,
        trt_profile_mode=TrtProfileMode(trt_profile),
        constraints=Constraints(
            objective=objective,  # type: ignore[arg-type]
            max_p99_ms=max_p99_ms,
            gpu_hourly_usd=gpu_hourly_usd,
        ),
    )

    settings.ensure_dirs()
    work = Path(workdir) if workdir else settings.data_dir / "runs" / time.strftime("%Y%m%d-%H%M%S")

    def progress(phase, cfg, i, total, result):
        if phase == "reference":
            console.print(f"[dim]computing FP32 reference outputs (batch {cfg.batch_size})...[/]")
        elif phase == "start":
            console.print(f"[dim]({i}/{total})[/] {cfg.label} ...")
        elif result is not None:
            if result.status == "succeeded":
                m = result.metrics or {}
                console.print(
                    f"[dim]({i}/{total})[/] {cfg.label} "
                    f"[green]p50 {m['latency']['p50_ms']:.2f} ms  "
                    f"p99 {m['latency']['p99_ms']:.2f} ms  "
                    f"{m['throughput_items_s']:,.0f} items/s[/]"
                )
                for w in result.warnings:
                    console.print(f"    [yellow]! {w}[/]")
            else:
                console.print(f"[dim]({i}/{total})[/] {cfg.label} [red]failed:[/] {result.error}")

    sweep = run_sweep(spec, workdir=work, progress=progress)
    _print_report(sweep)

    out_path = Path(out) if out else work / "sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sweep.as_dict(), indent=2, default=str))
    console.print(f"\nfull results: [bold]{out_path}[/]")


def _print_report(sweep) -> None:
    table = Table(title=f"{sweep.spec.model.name} on {sweep.spec.device}", show_lines=False)
    columns = (
        "engine", "precision", "batch", "p50 ms", "p99 ms",
        "items/s", "GPU MB", "cosine", "build s",
    )
    for col in columns:
        table.add_column(col, justify="right" if col != "engine" else "left")

    rows = sorted(
        [r for r in sweep.results if r.status == "succeeded" and r.metrics],
        key=lambda r: (r.metrics["engine"], r.metrics["precision"], r.metrics["batch_size"]),
    )
    for r in rows:
        m = r.metrics
        fid = (m.get("fidelity") or {}).get("cosine")
        mem = m.get("gpu_mem_delta_mb") or m.get("gpu_mem_framework_mb")
        table.add_row(
            m["engine"],
            m["precision"],
            str(m["batch_size"]),
            f"{m['latency']['p50_ms']:.2f}",
            f"{m['latency']['p99_ms']:.2f}",
            f"{m['throughput_items_s']:,.0f}",
            f"{mem:.0f}" if mem else "-",
            f"{fid:.5f}" if fid is not None else "-",
            f"{m['build_time_ms'] / 1000:.1f}",
        )
    console.print(table)

    for r in sweep.results:
        if r.status != "succeeded":
            console.print(f"[red]failed[/] {r.engine}/{r.precision}/bs{r.batch_size}: {r.error}")
    for s in sweep.skipped:
        console.print(f"[dim]skipped {s.engine}/{s.precision}/bs{s.batch_size}: {s.reason}[/]")

    rec = sweep.recommendation
    if rec and rec.chosen:
        console.print(f"\n[bold green]Recommendation: {rec.chosen['label']}[/]")
        for line in rec.rationale:
            console.print(f"  - {line}")
    elif rec:
        console.print("\n[yellow]No configuration met the constraints.[/]")
        for line in rec.rationale:
            console.print(f"  - {line}")


@app.command("import")
def import_results(
    path: Annotated[Path, typer.Argument(help="A sweep JSON written by `inferno bench`")],
) -> None:
    """Load results measured elsewhere (a cloud GPU, say) into the dashboard's database."""
    from inferno.ingest import import_sweep

    summary = import_sweep(Path(path))
    table = Table(title="Imported")
    table.add_column("field")
    table.add_column("value", overflow="fold")
    for key, value in summary.items():
        table.add_row(key, str(value))
    console.print(table)
    console.print(f"open: [bold]/benchmarks/{summary['job_id']}[/] in the dashboard")


@app.command()
def api(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
    reload: bool = typer.Option(False),
) -> None:
    """Start the control plane (FastAPI)."""
    import uvicorn

    uvicorn.run("inferno.api.main:app", host=host, port=port, reload=reload)


@app.command()
def worker(
    api_url: str = typer.Option(None, help="Defaults to $INFERNO_API_URL"),
    name: str = typer.Option(None, help="Worker name shown in the dashboard"),
    poll_seconds: float = typer.Option(3.0),
    once: bool = typer.Option(False, help="Run a single claimed job and exit"),
    device: str = typer.Option(None, help="Force cuda or cpu (default: auto-detect)"),
) -> None:
    """Start a GPU worker that pulls jobs from the control plane."""
    from inferno.worker.agent import WorkerAgent

    agent = WorkerAgent(
        api_url=api_url or settings.api_url,
        name=name,
        poll_seconds=poll_seconds,
        device_override=device,
    )
    agent.run(once=once)


if __name__ == "__main__":  # pragma: no cover
    app()
