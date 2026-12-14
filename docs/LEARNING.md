# Learning guide: GPUs, ONNX and TensorRT, beginner to advanced

Everything you need to understand the code in this repository, and to defend it in an
interview. Each section goes from the mental model to the details that actually bite.

Read §1 and §2 before touching anything. The rest is written to be read *while* building -
each block names the week of [ROADMAP.md](ROADMAP.md) where you will need it.

---

## 1. GPU fundamentals

### Level 1: the mental model

**CPU vs GPU.** A CPU has a few powerful cores optimised for finishing one thing quickly.
A GPU has thousands of simple cores optimised for finishing enormous numbers of identical
things per second. Neural networks are mostly large matrix multiplications and
convolutions - the same operation over millions of numbers - which is why they run on GPUs.

**Host and device.** The *host* is the CPU and system RAM. The *device* is the GPU and its
own memory (VRAM: 8 GB on an RTX 4060 Laptop). Data moves host→device (H2D) and back
(D2H) over PCIe, and those copies are slow relative to compute. The first rule of fast
inference is: keep the tensors on the GPU.

**Kernels.** A kernel is a function that runs on the GPU across many threads at once. One
forward pass of ResNet-50 is hundreds of kernel launches, one or more per layer.

### Level 2: why benchmarking a GPU is tricky

**Asynchronous execution.** `output = model(x)` does not wait for the GPU. It *enqueues*
kernels on a CUDA stream and returns to Python immediately. Timing without an explicit
`torch.cuda.synchronize()` therefore measures how long it took to *ask* for the work -
microseconds - not how long the work took.

> Try it: `inferno bench resnet50 --engines pytorch`, then delete the `engine.sync()` line
> in `core/harness.py` and run it again. The model gets "10x faster". That is the bug this
> whole project is built to avoid.

**Streams and events.** A stream is an ordered queue of GPU work; work in different streams
can overlap. An event is a marker you can place in a stream, which is how you time work on
the device itself rather than from the host.

**Warmup.** The first iterations pay for CUDA context creation (hundreds of MB and up to
seconds), lazy loading of kernel modules, cuDNN's algorithm search, memory-pool growth and
the GPU clocking up from idle. They are not the steady state.

**Allocated vs reserved memory.** PyTorch's caching allocator keeps freed blocks instead of
returning them to the driver, so `nvidia-smi` shows more than `torch.cuda.memory_allocated()`.
Every runtime does something similar, which is why Inferno measures device-level memory in
an isolated process.

**"GPU utilisation" is not efficiency.** NVML reports the fraction of *time* during which
at least one kernel was resident. A single tiny kernel looping forever reads 100%. It
answers "was the GPU idle?", not "was the GPU busy doing useful work?".

### Level 3: reasoning about performance

**SMs, warps, occupancy.** A GPU is a grid of Streaming Multiprocessors (24 on an RTX 4060
Laptop). Threads execute in lockstep groups of 32 called warps. Occupancy is how many warps
an SM has resident - enough of them and the GPU can hide memory latency by switching
between them.

**Memory-bound vs compute-bound (the roofline).** Every kernel has an *arithmetic
intensity*: FLOPs performed per byte moved. The RTX 4060 Laptop has ~256 GB/s of memory
bandwidth and far more FLOP/s than that bandwidth can feed for low-intensity work. At
batch 1, CNNs are often bound by memory traffic or by kernel-launch overhead, not by maths.
Increasing the batch size raises arithmetic intensity - the same weights are reused for
more inputs - so throughput climbs until compute saturates or VRAM runs out.

> **This is the chart.** "Throughput vs batch size" finds that knee. Explaining *why* a
> particular model's curve flattens where it does is the most interesting thing you can
> put in the README.

**Tensor Cores.** Dedicated matrix-multiply units that operate on FP16, BF16, TF32, INT8
and (on Ada) FP8. FP16 wins twice: half the bytes to move, and a much higher maths rate.

**TF32.** A format with FP32's range but a 10-bit mantissa, executed on Tensor Cores. It is
*on by default* for cuDNN convolutions in PyTorch and in TensorRT, so an uncontrolled
"FP32 baseline" is usually TF32 already. Inferno makes it an explicit, separately
measurable precision.

**Kernel fusion.** Running conv → batch-norm → ReLU as three kernels writes two
intermediate tensors to VRAM and reads them back. Fused into one kernel, the intermediates
never leave the chip. This is the main reason TensorRT and `torch.compile` beat eager
PyTorch.

**Kernel-launch overhead and CUDA Graphs.** Each launch costs a few microseconds of CPU
work. For a small model at batch 1, the CPU cannot issue launches fast enough and the GPU
starves - Inferno detects this as `launch_overhead_ratio`. CUDA Graphs record a whole
launch sequence once and replay it with a single call.

**Pinned memory.** Page-locked host memory can be DMA'd asynchronously, making H2D copies
faster; pageable memory forces a staging copy.

**Clocks, power and heat.** Laptop GPUs boost aggressively, then throttle when they hit a
thermal or power limit. The same benchmark can be 20% slower after 30 seconds. This is why
Inferno records SM clock and temperature, supports cooldowns, and flags throttled runs.

### Level 4: advanced (not needed for v1)

Nsight Systems (a timeline of CPU launches, copies and kernels - where you *see* the gaps),
Nsight Compute (per-kernel occupancy and memory throughput), FP8 on Ada (compute capability
8.9), MPS and MIG for sharing a GPU between processes, and writing your own kernels in CUDA
C++ or OpenAI Triton.

---

## 2. Benchmarking statistics

- **The mean lies.** Latency distributions are right-skewed; one stall barely moves the
  mean. Serving SLOs are written in percentiles, so report p50/p90/p95/p99.
- **A tail statistic needs a tail.** p99 over 100 samples is interpolated between the 99th
  and 100th value. Collect hundreds of samples per repeat.
- **Repeat, then compare medians.** Independent repeats catch drift that a single long run
  hides.
- **Coefficient of variation (std/mean) is your noise meter.** Above ~5% on an idle machine,
  something else is going on: thermal drift, a background process, or too few iterations.
- **Interleave, don't group.** If you run all of engine A then all of engine B, and the GPU
  heats up, you have measured the heating, not the engines.

---

## 3. ONNX (week 2)

### Level 1: what it is

ONNX (Open Neural Network Exchange) is a file format - protobuf - describing a model as a
**graph**: nodes (operators such as `Conv`, `Relu`, `MatMul`), initializers (the weights),
and typed inputs and outputs. An **opset** is a versioned set of operator definitions
(this project exports opset 17).

Why it exists: it decouples the framework you trained in from the runtime you serve with.
Export once; run on ONNX Runtime, TensorRT, OpenVINO or CoreML.

> Install **Netron** and open `~/.cache/inferno/onnx/resnet18-*.onnx`. Seeing the graph -
> and finding the fused nodes after optimisation - makes everything below concrete.

### Level 2: exporting

`torch.onnx.export` has two exporters:

- the **dynamo exporter** (`dynamo=True`, the default since PyTorch 2.9, needs
  `onnxscript`): traces symbolically via `torch.export`;
- the **legacy TorchScript exporter** (`dynamo=False`): traces one concrete run, so Python
  `if`/`else` is frozen to whichever branch your example input took.

`models/export.py` tries the first and falls back to the second, recording which was used
next to the artifact - because that choice can change the graph.

Two things to always do:

1. **Mark the batch dimension dynamic**, or the graph is pinned to batch 1.
2. **Verify numerically.** Inferno runs the exported graph on ONNX Runtime CPU and compares
   with PyTorch; an export that drifts more than 1e-2 is refused. An export that does not
   reproduce PyTorch is not a faster model, it is a different model.

### Level 3: ONNX Runtime

- **Execution Providers (EPs)** are backends: CPU, CUDA, TensorRT, DirectML, OpenVINO.
- **Silent fallback is the trap.** ORT partitions the graph and runs any node the EP does
  not support on the CPU, with copies in between - silently. Worse, if the CUDA libraries
  cannot be loaded, the *entire* session runs on CPU with only a warning, and your "GPU
  benchmark" is a CPU benchmark. `engines/onnxruntime_engine.py` asserts the active
  provider and raises instead.
- **Graph optimisation levels** (basic / extended / all): constant folding, node fusions.
- **I/O binding** keeps inputs and outputs on the device so each call does not copy through
  the host. Without it you are measuring PCIe.
- ORT's own profiler (`enable_profiling`) writes a JSON trace you can open in Perfetto to
  see per-node time.

### Level 4

FP16 conversion (`onnxconverter_common.float16`, with `keep_io_types=True` so the session
still takes FP32 in and out); quantisation, dynamic vs static, in QDQ format
(QuantizeLinear/DequantizeLinear pairs - also how you feed explicit INT8 to TensorRT); the
TensorRT EP (TensorRT inside ORT, with CPU fallback); external-data format for models over
protobuf's 2 GB limit.

---

## 4. TensorRT (week 3)

### Level 1: what it is

TensorRT is NVIDIA's inference **compiler and runtime**. You give it a network - almost
always ONNX - and it builds an **engine** (a `.plan`) optimised for your exact GPU. At
runtime you just execute the engine.

Analogy: ONNX is source code; the engine is a binary compiled for one machine.

### Level 2: the two phases

```
build:   Logger → Builder → NetworkDefinition (OnnxParser) → BuilderConfig
                → build_serialized_network() → .plan
runtime: Runtime → deserialize_cuda_engine → ExecutionContext
                → set_input_shape + set_tensor_address → execute_async_v3(stream)
```

What the builder actually does:

- **fuses** layers and tensors,
- **selects a kernel ("tactic") per layer by timing candidates on your machine** - this is
  why a build takes minutes, and why two builds of the same graph can differ slightly,
- **chooses precision per layer** within the flags you allow,
- **plans memory reuse** across the whole network.

### Level 3: the things that bite

- **Engines are not portable.** They are tied to the GPU architecture (SM 8.9 here) and the
  TensorRT version. Ship an engine built on your laptop to a T4 server and it will not
  load. Inferno's cache key encodes all of it.
- **Dynamic shapes need an optimization profile** (min / opt / max). Kernels are tuned for
  `opt`. One engine per batch size is fastest but means N builds; one engine spanning the
  sweep is convenient but can be slower at the extremes. Inferno can measure both
  (`--trt-profile per_batch|shared`) - that comparison is a genuinely interesting result.
- **Precision flags**: FP32 (with TF32 on by default - Inferno clears it), FP16 (the
  builder may still keep some layers in FP32), INT8 (needs calibration), FP8 on Ada.
- **Workspace limit** matters on 8 GB: too small and the builder rejects the fastest
  tactics; too large and the build itself runs out of memory.
- **Timing cache**: persist it and rebuilds skip most of the tactic search.

### Level 4: tooling

`trtexec` (CLI build + benchmark - use it to sanity-check your own harness), **Polygraphy**
(compare TensorRT against ONNX Runtime layer by layer when numbers drift), TREx (engine
visualisation), strongly-typed networks, CUDA Graphs with TensorRT, and custom plugins for
unsupported operators.

---

## 5. Quantisation (week 5)

- **FP16** is a format change with no calibration: values are representable or they are not
  (watch for overflow in large activations).
- **INT8** needs a *scale* per tensor, derived from representative data - **calibration**.
  Post-training quantisation (PTQ) runs a few hundred samples through the model and records
  activation ranges.
- Two ways to express it: implicit (a TensorRT calibrator; **deprecated in TensorRT 10**)
  and **explicit Q/DQ**, where QuantizeLinear/DequantizeLinear nodes are inserted into the
  ONNX graph (e.g. by NVIDIA's TensorRT Model Optimizer) and TensorRT honours them.
- **Measure accuracy, not just fidelity.** INT8 can hold a high cosine similarity to FP32
  while losing real accuracy on the classes that matter, which is why week 5 adds a
  labelled evaluation subset.

---

## 6. Serving vs runtimes (week 9)

Do not confuse these:

| Thing | What it is |
|---|---|
| **TensorRT** | a compiler + runtime **library**, running inside your process |
| **Triton Inference Server** | a **server process** (HTTP/gRPC) hosting models from many backends, adding dynamic batching, multiple model instances, versioning and metrics |
| **vLLM** | an LLM-specific serving engine: PagedAttention for KV-cache memory, continuous batching |
| **OpenAI Triton** | an unrelated GPU kernel language. The name collision is unfortunate |

Once a server is in play the question changes from "how fast is one request?" to
**"how much throughput can I get while keeping p99 under X?"** - a latency/throughput curve
under concurrency, where dynamic batching trades a little latency for a lot of throughput.
LLMs change the metrics again: time to first token, inter-token latency, tokens/second.

---

## 7. Ten questions to be able to answer

1. Why must you synchronise before stopping the timer?
2. Why report p99 rather than the mean, and what makes the tail?
3. Why does throughput flatten as batch size grows - compute, bandwidth, or VRAM?
4. What does "GPU utilisation 95%" actually measure?
5. How did you make the comparison fair? (TF32, I/O binding, identical inputs, warmup)
6. Why is TensorRT faster than eager PyTorch? Name three mechanisms.
7. Why can't you ship a TensorRT engine built on your laptop to a T4?
8. How do you know FP16 did not change the model's answers?
9. What happens if the worker dies halfway through a job?
10. Why is PostgreSQL a reasonable queue here, and when would it stop being one?
