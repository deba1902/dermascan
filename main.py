"""DermaScan web app: one prediction endpoint and the page that calls it.

Start it with::

    uvicorn main:app --reload
"""

from __future__ import annotations

import io
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.predict import DEFAULT_CHECKPOINT, predict_image

STATIC_DIR = Path(__file__).parent / "static"
CHECKPOINT = Path(DEFAULT_CHECKPOINT)

app = FastAPI(title="DermaScan", description="HAM10000 skin lesion classifier")


@app.get("/")
def index() -> FileResponse:
    """The one page."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, object]:
    """Whether a trained checkpoint is present."""
    return {"checkpoint": str(CHECKPOINT), "ready": CHECKPOINT.exists()}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    """Score one uploaded image."""
    if not CHECKPOINT.exists():
        raise HTTPException(
            status_code=503,
            detail="No trained checkpoint yet. Run `python -m src.train` first.",
        )

    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="That file is not an image.") from error

    temporary = Path("/tmp") / f"dermascan_{uuid.uuid4().hex}.png"
    image.save(temporary)

    try:
        result = predict_image(temporary, CHECKPOINT)
    finally:
        temporary.unlink(missing_ok=True)

    return JSONResponse(result)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
