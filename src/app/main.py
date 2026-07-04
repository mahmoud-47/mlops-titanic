import logging
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.model_loader import get_metadata, get_model, load
from app.schemas import PredictRequest, PredictResponse

APP_DIR = Path(__file__).resolve().parent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("titanic_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load()
    yield


app = FastAPI(title="Titanic Survival API", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
templates = Jinja2Templates(directory=APP_DIR / "templates")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    return get_metadata()


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    model = get_model()
    metadata = get_metadata()
    row = pd.DataFrame([payload.model_dump()])
    probability = float(model.predict_proba(row)[0][1])
    response = PredictResponse(
        survived=probability >= 0.5,
        probability=probability,
        model_version=str(metadata.get("version", "unknown")),
    )
    logger.info("prediction input=%s output=%s", payload.model_dump(), response.model_dump())
    return response


@app.get("/ui", response_class=HTMLResponse)
def ui(request: Request):
    return templates.TemplateResponse(request, "ui.html")
