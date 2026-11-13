from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request

from . import config
from .engine import SearchEngine


def create_app(engine: SearchEngine | None = None, index_dir: Path = config.INDEX_DIR) -> FastAPI:
    lock = threading.Lock()  # one query at a time: the encoder is not guaranteed thread-safe

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        eng = engine or SearchEngine.load(Path(index_dir))
        eng.warmup()
        app.state.engine = eng
        yield

    app = FastAPI(title="LinuxLens search service", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict:
        eng = request.app.state.engine
        return {"status": "ok", "documents": len(eng.doc_ids), "modes": list(config.MODES)}

    @app.get("/search")
    def search(
        request: Request,
        q: str = Query(..., description="free-text query"),
        mode: Literal["bm25", "dense", "hybrid"] = "hybrid",
        k: int = Query(10, ge=1, le=100, description="number of results"),
    ) -> dict:
        if not q.strip():
            raise HTTPException(status_code=422, detail="q must not be empty")
        with lock:
            return request.app.state.engine.search(q.strip(), mode, k).to_dict()

    return app
