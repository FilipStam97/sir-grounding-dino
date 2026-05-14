import os
import shutil
from uuid import uuid4

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from predictor import GroundingDINOPredictor

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UPLOADS_DIR = os.path.join(PROJECT_ROOT, "uploads")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

app = FastAPI(title="GroundingDINO Demo")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = GroundingDINOPredictor(PROJECT_ROOT)

app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")


@app.get("/health")
def health():
    return {"status": "ok"}



@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(PROJECT_ROOT, "frontend", "index.html"))

@app.post("/predict")
async def predict_endpoint(
    file: UploadFile = File(...),
    prompt: str = Form(...),
    box_threshold: float = Form(0.35),
    text_threshold: float = Form(0.25),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    extension = os.path.splitext(file.filename)[1] or ".jpg"
    unique_name = f"{uuid4().hex}{extension}"
    upload_path = os.path.join(UPLOADS_DIR, unique_name)

    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        output_path, detections, metrics  = predictor.run(
            image_path=upload_path,
            prompt=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    output_filename = os.path.basename(output_path)

    return {
        "message": "Prediction successful",
        "resultImageUrl": f"/outputs/{output_filename}",
        "detections": detections,
        "metrics": metrics
    }


@app.get("/result/{filename}")
def get_result(filename: str):
    file_path = os.path.join(OUTPUTS_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Result image not found.")
    return FileResponse(file_path)