# multi-model-llm-serving

A FastAPI service that serves several models from one process behind a shared
`/models/{id}/predict` endpoint, keeping at most `MAX_MODELS` of them in
memory with an LRU cache. Built to understand what multi-model routers and
model servers do under the hood.

## Architecture

```
FastAPI (main.py)
  └── ModelManager (app/manager.py) — LRU cache of loaded workers
        ├── ModelStore (app/store.py) — model metadata from config/models.json
        └── ModelEngine (app/engine.py) — picks the worker class per framework
              ├── TransformerWorker   (Hugging Face sequence classification)
              ├── TorchVisionWorker   (MobileNetV2 image classification)
              └── TritonWorker        (model loaded in a Triton server)
```

- **Cache miss**: the first request for a model loads it; concurrent requests
  for the same model wait for that load instead of starting their own.
- **Eviction**: the least recently used model is evicted only after the new
  one has loaded successfully. Triton models are unloaded through the
  management API; in-process models are freed when dropped.

## Endpoints

| Endpoint | Body | Notes |
|---|---|---|
| `POST /models/{id}/predict` | `{"input": ...}` | text for `transformers`, image path/PIL image for `torchvision`, tensors for `triton` |
| `GET /models` | – | registered models, with a `loaded` flag |
| `GET /models/loaded` | – | currently cached models |

## Run

```bash
pip install -r requirements.txt
python main.py                       # starts uvicorn on :8000
```

Environment variables:

| Var | Default | Meaning |
|---|---|---|
| `MAX_MODELS` | `2` | max number of models kept loaded at once |
| `MODELS_CONFIG` | `config/models.json` | path to the model registry |
| `PORT` | `8000` | server port |

## Known trade-offs (intentional, learning scope)

- **Capacity is a model count**, not memory: a MobileNet and a transformer
  count the same against `MAX_MODELS`.
- **Triton settings are hardcoded** in `TritonWorker`: server address
  (`0.0.0.0:8009`) and output tensor (`fc6_1`, DenseNet).
- **PyTorch workers run on CPU** and don't batch requests across calls.
