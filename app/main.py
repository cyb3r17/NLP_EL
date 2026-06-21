from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import torch
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

MODEL_PATH = Path(__file__).parent / "model" / "hate_probe.joblib"
STATIC_DIR = Path(__file__).parent.parent / "static"
THRESHOLD = 0.5

encoder: SentenceTransformer | None = None
classifier = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global encoder, classifier
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    classifier = joblib.load(MODEL_PATH)
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    label: str
    probability: float


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    emb = encoder.encode(
        [req.text],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    prob = float(classifier.predict_proba(emb)[0, 1])
    return PredictResponse(
        label="HATE" if prob >= THRESHOLD else "NOT HATE",
        probability=round(prob, 4),
    )


# Mount static files last so API routes take priority
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
