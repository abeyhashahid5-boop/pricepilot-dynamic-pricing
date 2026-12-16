"""
Step 8 - FastAPI backend.

Start it from the backend folder:
    uvicorn api.main:app --reload

Then open:
    http://127.0.0.1:8000/docs   interactive API documentation (try /predict here)
    http://127.0.0.1:8000/       your PricePilot website, served unchanged, with
                                 the trained-model panel added (see README)

Endpoints:
    GET  /health       is the server up and the model loaded?
    GET  /model-info   model settings and evaluation metrics
    GET  /categories   categories the API accepts
    POST /predict      market price prediction for one product
"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import os  # noqa: E402

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse  # noqa: E402

import config  # noqa: E402
from api.schemas import PredictRequest, PredictResponse  # noqa: E402
from prediction import PricePredictor  # noqa: E402

CONNECTOR_FILE = BACKEND_DIR / "frontend_connector" / "pricepilot-backend.js"
CONNECTOR_TAG = '<script src="/backend-connector.js" defer></script>'
FRONTEND_FILE_TYPES = {".html", ".js", ".css", ".png", ".jpg", ".jpeg", ".svg", ".ico", ".webp"}

state = {}


def frontend_dir():
    """Folder holding index.html / app.js / styles.css (override with PRICEPILOT_FRONTEND_DIR)."""
    return Path(os.environ.get("PRICEPILOT_FRONTEND_DIR", config.FRONTEND_DIR)).resolve()


@asynccontextmanager
async def lifespan(app):
    state["predictor"] = PricePredictor()      # load the model once, at start-up
    yield
    state.clear()


app = FastAPI(
    title="PricePilot backend",
    description="Market-supported price prediction for small businesses in Pakistan (TensorFlow/Keras MLP).",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow the frontend to call the API from another address (e.g. GitHub Pages).
# For a public deployment, replace "*" with your website's address.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "predictor" in state}


@app.get("/model-info")
def model_info():
    return state["predictor"].model_info()


@app.get("/categories")
def categories():
    return {"categories": config.FRONTEND_CATEGORIES, "model_groups": config.FRONTEND_TO_MODEL_GROUP}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        return state["predictor"].predict(request.model_dump())
    except Exception as exc:                      # never crash the server on one bad request
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Serving the (unchanged) frontend
# ---------------------------------------------------------------------------
@app.get("/backend-connector.js", include_in_schema=False)
def connector_script():
    return FileResponse(CONNECTOR_FILE, media_type="application/javascript")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    index = frontend_dir() / "index.html"
    if not index.exists():
        return HTMLResponse("<h1>PricePilot backend is running</h1>"
                            "<p>Open <a href='/docs'>/docs</a> to try the API.</p>")
    html = index.read_text(encoding="utf-8")
    # The file on disk is NOT modified; the connector is added to this response only.
    if CONNECTOR_TAG not in html:
        html = html.replace("</body>", f"    {CONNECTOR_TAG}\n  </body>", 1)
    return HTMLResponse(html)


@app.get("/{filename}", include_in_schema=False)
def frontend_file(filename: str):
    folder = frontend_dir()
    path = (folder / filename).resolve()
    if (path.parent != folder or path.suffix.lower() not in FRONTEND_FILE_TYPES
            or not path.is_file()):
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path)
