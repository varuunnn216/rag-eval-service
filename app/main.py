from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import AsyncGenerator, Dict, Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.retrieval.reranker import reranker_status
from app.config import get_settings
from app.db import get_db_connection, init_db
from app.ingestion.embedder import embedding_status
from app.ingestion.seed import load_corpus_documents
from app.ingestion.service import ingest_documents, list_documents
from app.security import (
    MAX_REQUEST_BODY_BYTES,
    SECURITY_HEADERS,
    check_rate_limit,
    friendly_error_payload,
    get_allowed_origins,
    is_admin_authenticated,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize PostgreSQL + pgvector schema and seed corpus on startup."""
    try:
        init_db()
    except Exception as exc:
        logger.info("Running with in-memory pgvector/tsvector mirror (%s)", exc)
    try:
        ingest_documents(load_corpus_documents())
    except Exception as exc:
        logger.warning("Startup corpus seeding skipped (%s)", exc)
    yield


_settings = get_settings()

app = FastAPI(
    title="RAG Service with Evaluation Harness",
    description=(
        "FastAPI RAG service featuring hybrid search (vector + keyword, merged with RRF) on "
        "PostgreSQL with pgvector or an in-memory index, reranking (a local cross-encoder where "
        "installed, otherwise Gemini or a word-overlap scorer), verifiable inline citations, and "
        "a 72-question eval harness."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url=None if _settings.demo_mode else "/docs",
    redoc_url=None if _settings.demo_mode else "/redoc",
    openapi_url=None if _settings.demo_mode else "/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Admin-Token", "Authorization"],
)
# The evaluation report is ~390 KB of JSON. Streamed answers (text/event-stream) are not compressed.
app.add_middleware(GZipMiddleware, minimum_size=1024)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host if request.client else "unknown"
    if not check_rate_limit(client_ip):
        return JSONResponse({"detail": "Rate limit exceeded"}, status_code=429, headers=SECURITY_HEADERS)
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_REQUEST_BODY_BYTES:
        return JSONResponse({"detail": "Request body too large"}, status_code=413, headers=SECURITY_HEADERS)
    try:
        response = await call_next(request)
    except Exception:
        err = friendly_error_payload()
        logger.exception("Unhandled error request_id=%s path=%s", err["request_id"], request.url.path)
        return JSONResponse(err, status_code=500, headers=SECURITY_HEADERS)
    for k, v in SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    if request.url.path.startswith("/static/fonts/"):
        response.headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
    return response

app.include_router(api_router)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_web_ui() -> FileResponse:
    """Serve the interactive RAG & Evaluation Harness Web UI."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/favicon.svg", include_in_schema=False)
@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "favicon.svg"), media_type="image/svg+xml")


@app.get("/health", tags=["system"])
def health_check(request: Request) -> Dict[str, Any]:
    """Report the search backend, embeddings and reranker this deployment actually uses, and corpus counts."""
    from app.security import VISITOR_COOKIE_NAME, verify_visitor_session_value

    settings = get_settings()
    visitor_sid = verify_visitor_session_value(request.cookies.get(VISITOR_COOKIE_NAME))
    docs = list_documents(session_id=visitor_sid)
    doc_count = len(docs)
    chunk_count = sum(int(d.get("chunk_count") or 0) for d in docs)
    try:
        with get_db_connection() as conn:
            ext_row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
            pgv_ver = ext_row["extversion"] if ext_row else None
            backend = "postgresql+pgvector"
            backend_label = "PostgreSQL with pgvector and full-text search"
    except Exception:
        pgv_ver = "in-memory-mirror"
        backend = "in-memory-hybrid"
        backend_label = "In-memory index: exact cosine search and keyword scoring"

    return {
        "status": "ok",
        "backend": backend,
        "pgvector_version": pgv_ver,
        "documents_count": doc_count,
        "chunks_count": chunk_count,
        "embedding_model": settings.embedding_model,
        "generation_model": settings.generation_model,
        "generator_model": settings.generator_model,
        "reranker_model": settings.reranker_model,
        # What this deployment actually uses, which the footer and Settings panel show.
        "search_backend": {"name": backend, "label": backend_label},
        "embeddings": embedding_status(),
        "reranker": reranker_status(),
        "demo_mode": settings.demo_mode,
        "is_admin": is_admin_authenticated(request.headers, request.cookies),
    }
