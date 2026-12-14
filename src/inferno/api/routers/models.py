"""Model registration.

Two ways in, and one deliberate way *not* in:

* a name from the curated zoo;
* an uploaded `.onnx` file - a data-only graph format, safe to parse;
* **not** a pickled `.pt`/`.pth` checkpoint. `torch.load` unpickles, and unpickling runs
  arbitrary code, so accepting one would be remote code execution as a feature.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select

from inferno.api.deps import DbSession
from inferno.api.schemas import ModelCreate, ModelOut, ZooEntryOut
from inferno.db.models import Model
from inferno.models.zoo import ZOO, list_zoo
from inferno.settings import settings

router = APIRouter(tags=["models"])

MAX_UPLOAD_BYTES = 512 * 1024 * 1024


@router.get("/zoo", response_model=list[ZooEntryOut])
def get_zoo() -> list[ZooEntryOut]:
    return [
        ZooEntryOut(
            name=e.name, task=e.task, input_shape=list(e.input_shape), description=e.description
        )
        for e in list_zoo()
    ]


@router.post("/models", response_model=ModelOut, status_code=201)
def register_model(payload: ModelCreate, db: DbSession) -> Model:
    entry = ZOO.get(payload.zoo_name)
    if entry is None:
        raise HTTPException(404, f"unknown zoo model '{payload.zoo_name}'")
    row = Model(
        name=entry.name,
        source="zoo",
        task=entry.task,
        input_name="input",
        input_shape=list(entry.input_shape),
        pretrained=payload.pretrained,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@router.post("/models/upload", response_model=ModelOut, status_code=201)
async def upload_onnx(db: DbSession, file: UploadFile = File(...)) -> Model:
    if not (file.filename or "").endswith(".onnx"):
        raise HTTPException(
            400,
            "only .onnx files are accepted. PyTorch checkpoints are pickles and "
            "unpickling executes arbitrary code - export to ONNX first.",
        )
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // 1024**2} MB")

    settings.ensure_dirs()
    sha = hashlib.sha256(data).hexdigest()
    dest = settings.data_dir / "uploads" / f"{sha[:16]}.onnx"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)

    from inferno.models.export import onnx_input_spec

    try:
        input_name, shape, dtype = onnx_input_spec(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, f"could not read the ONNX graph: {exc}") from exc

    row = Model(
        name=Path(file.filename).stem,
        source="onnx",
        task="other",
        input_name=input_name,
        input_shape=list(shape),
        dtype=dtype,
        pretrained=True,
        file_path=str(dest),
        sha256=sha,
        size_bytes=len(data),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@router.get("/models", response_model=list[ModelOut])
def list_models(db: DbSession, limit: int = 50) -> list[Model]:
    stmt = select(Model).order_by(Model.created_at.desc()).limit(min(limit, 200))
    return list(db.execute(stmt).scalars())


@router.get("/models/{model_id}", response_model=ModelOut)
def get_model(model_id: str, db: DbSession) -> Model:
    row = db.get(Model, model_id)
    if row is None:
        raise HTTPException(404, "model not found")
    return row


@router.get("/models/{model_id}/file")
def download_model(model_id: str, db: DbSession) -> FileResponse:
    """Lets a worker on another machine fetch an uploaded graph."""
    row = db.get(Model, model_id)
    if row is None or not row.file_path:
        raise HTTPException(404, "no file for this model")
    return FileResponse(row.file_path, filename=f"{row.name}.onnx")
