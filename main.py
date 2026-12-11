from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, List
import atexit
import logging
import os

from app.store import ModelStore
from app.manager import ModelManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI()

# Create model manager
config_path = os.environ.get(
    "MODELS_CONFIG",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "models.json"),
)
manager = ModelManager(
    model_store=ModelStore(config_path),
    max_models=int(os.environ.get("MAX_MODELS", "2")),
)

def cleanup():
    try:
        manager.unload_all()
    except Exception:
        logger.exception("Error during model manager cleanup")

atexit.register(cleanup)

class PredictRequest(BaseModel):
    input: Any

class PredictResponse(BaseModel):
    model_id: str
    version: str
    predictions: Any

@app.get("/models")
def list_models() -> List[Dict[str, Any]]:
    loaded = manager.list_loaded_models()
    return [
        {"id": m.id, "name": m.name, "framework": m.framework, "loaded": m.id in loaded}
        for m in manager.model_store.list_models().values()
    ]

@app.get("/models/loaded")
def list_loaded_models() -> Dict[str, str]:
    return manager.list_loaded_models()

# predict blocks (inference, and a cold model load on a cache miss), so this
# is a plain `def`: FastAPI runs it in its threadpool.
@app.post("/models/{model_id}/predict", response_model=PredictResponse)
def predict(model_id: str, request: PredictRequest):
    try:
        worker = manager.get_model_worker(model_id)
    except RuntimeError as e:
        # The model is registered but failed to load
        logger.exception("Failed to load model %s", model_id)
        raise HTTPException(status_code=503, detail=str(e))
    except ImportError as e:
        # The model's framework isn't installed on this host
        logger.exception("Missing dependency for model %s", model_id)
        raise HTTPException(status_code=503, detail=f"Missing dependency for model {model_id}: {e}")
    if worker is None:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model_id}")
    predictions = worker.predict(request.input)
    return PredictResponse(
        model_id=worker.model_metadata.id,
        version=worker.model_metadata.version,
        predictions=predictions,
    )

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
