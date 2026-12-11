from collections import OrderedDict
import threading
from typing import Dict, Optional
from .store import ModelStore
from .worker import ModelWorker
from .engine import ModelEngine

class ModelManager:
    def __init__(self, model_store: ModelStore, max_models: int=2):
        if max_models < 1:
            raise ValueError("max_models must be at least 1")
        self.model_store = model_store
        self.max_models = max_models
        self.model_cache = OrderedDict()
        self.model_engine = ModelEngine()
        self._lock = threading.Lock()
        self._loading: Dict[str, threading.Event] = {} #{model_id: set when the load finishes}

    def get_model_worker(self, model_id: str) -> Optional[ModelWorker]:
        with self._lock:
            worker = self._get_cached(model_id)
            if worker is not None:
                return worker

            # Get model metadata
            model_metadata = self.model_store.get_model(model_id)
            if not model_metadata:
                return None

            # Only the first caller loads; the rest wait for it instead of
            # loading a second copy of the same model
            is_loader = model_id not in self._loading
            if is_loader:
                self._loading[model_id] = threading.Event()
            loaded = self._loading[model_id]

        if not is_loader:
            loaded.wait()
            with self._lock:
                worker = self._get_cached(model_id)
            if worker is None:
                raise RuntimeError(f"Model {model_id} failed to load")
            return worker

        # Load outside the lock so other models keep serving meanwhile
        try:
            worker = self.model_engine.create_worker(model_metadata)
        except BaseException:
            self._finish_loading(model_id)
            raise

        # The new model loaded, so it's safe to evict the least recently used ones
        with self._lock:
            victims = []
            while self.model_cache and len(self.model_cache) >= self.max_models:
                id, victim = self.model_cache.popitem(last=False)
                self.model_engine.delete_worker(id)
                victims.append(victim)
            self.model_cache[model_id] = worker
            self._finish_loading(model_id)

        for victim in victims:
            victim.unload()

        return worker

    def _get_cached(self, model_id: str) -> Optional[ModelWorker]:
        """Cache lookup + LRU touch. Callers must hold the lock."""
        if model_id in self.model_cache:
            # Move to end (most recently used)
            self.model_cache.move_to_end(model_id)
            return self.model_cache[model_id]
        return None

    def _finish_loading(self, model_id: str):
        """Callers must hold the lock."""
        self._loading.pop(model_id).set()

    def unload_all(self):
        """Evict every cached model, e.g. on shutdown."""
        with self._lock:
            victims = list(self.model_cache.values())
            self.model_cache.clear()
            for id in list(self.model_engine.workers):
                self.model_engine.delete_worker(id)
        for victim in victims:
            victim.unload()

    def list_loaded_models(self) -> Dict[str, str]:
        with self._lock:
            return {model_id: worker.model_metadata.name for model_id, worker in self.model_cache.items()}
