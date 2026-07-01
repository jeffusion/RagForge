from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.ask import router as ask_router
from app.api.conversations import router as conversations_router
from app.api.documents import router as documents_router
from app.api.ingest import router as ingest_router
from app.api.stats import router as stats_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    import logging
    logger = logging.getLogger(__name__)
    try:
        from app.config import get_settings
        if get_settings().RERANKER_MODE == "local":
            from app.retrieval.reranker import load_reranker
            model = load_reranker()
            if model is not None:
                logger.info("reranker_preloaded")
            else:
                logger.warning("reranker_preload_failed")
        else:
            logger.info("reranker_mode_api_skip_preload")
    except Exception:
        logger = logging.getLogger(__name__)
        logger.warning("reranker_preload_error", exc_info=True)
    yield


app = FastAPI(title="RAG Knowledge QA API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(ingest_router)
app.include_router(ask_router, tags=["ask"])
app.include_router(conversations_router)
app.include_router(documents_router)
app.include_router(stats_router)
