from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path


def _load_dotenv_file(env_path: Path) -> None:
    """Lightweight .env loader used if python-dotenv / pydantic-settings is not active."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key and not os.environ.get(key):
            os.environ[key] = val


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"Invalid configuration: {name} must be an integer, got {raw!r}") from None


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"Invalid configuration: {name} must be a number, got {raw!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"Invalid configuration: {name} must be a finite number, got {raw!r}")
    return value


_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Invalid configuration: {name} must be one of "
        f"{sorted(_TRUE_VALUES | _FALSE_VALUES)}, got {raw!r}"
    )


def env_flag(name: str) -> bool:
    """Return True when an opt-in switch env var is set to a truthy value.

    Accepts the same truthy spellings as the boolean settings (``1``, ``true``,
    ``yes``, ``on``), case-insensitively and ignoring surrounding whitespace.
    Anything else, including unset or blank, counts as off.
    """
    return os.getenv(name, "").strip().lower() in _TRUE_VALUES


@dataclass
class Settings:
    """Application configuration loaded from environment variables or .env file."""

    gemini_api_key: str = ""
    database_url: str = ""
    use_embedded_pg: bool = True
    embedded_pg_data_dir: str = ".pgdata"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    generation_model: str = "gemini-3.5-flash-lite"
    generator_model: str = "gemini-3.5-flash"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    demo_mode: bool = False
    admin_token: str = ""
    chunk_size_tokens: int = 350
    chunk_overlap_tokens: int = 50
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    default_candidate_pool: int = 20
    default_top_k: int = 5

    # Context Selection & Citation Verification Thresholds
    rerank_min_score: float = 0.25
    rerank_relative_factor: float = 0.60
    rerank_max_chunks: int = 3
    rerank_abstain_score: float = 0.25
    citation_min_similarity: float = 0.25
    min_sparse_score: float = 0.05
    min_chunk_tokens: int = 80

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(__file__).resolve().parent.parent
        _load_dotenv_file(root / ".env")
        min_rerank = _env_float("RERANK_MIN_SCORE", 0.25)
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            database_url=os.getenv("DATABASE_URL", ""),
            use_embedded_pg=_env_bool("USE_EMBEDDED_PG", True),
            embedded_pg_data_dir=os.getenv("EMBEDDED_PG_DATA_DIR", ".pgdata"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
            embedding_dim=_env_int("EMBEDDING_DIM", 768),
            generation_model=os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite"),
            generator_model=os.getenv("GENERATOR_MODEL", "gemini-3.5-flash"),
            reranker_model=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            demo_mode=_env_bool("DEMO_MODE", False),
            admin_token=os.getenv("ADMIN_TOKEN", ""),
            chunk_size_tokens=_env_int("CHUNK_SIZE_TOKENS", 350),
            chunk_overlap_tokens=_env_int("CHUNK_OVERLAP_TOKENS", 50),
            rrf_k=_env_int("RRF_K", 60),
            dense_weight=_env_float("DENSE_WEIGHT", 1.0),
            sparse_weight=_env_float("SPARSE_WEIGHT", 1.0),
            default_candidate_pool=_env_int("DEFAULT_CANDIDATE_POOL", 20),
            default_top_k=_env_int("DEFAULT_TOP_K", 5),
            rerank_min_score=min_rerank,
            rerank_relative_factor=_env_float("RERANK_RELATIVE_FACTOR", 0.60),
            rerank_max_chunks=_env_int("RERANK_MAX_CHUNKS", 3),
            rerank_abstain_score=_env_float("RERANK_ABSTAIN_SCORE", min_rerank),
            citation_min_similarity=_env_float("CITATION_MIN_SIMILARITY", 0.25),
            min_sparse_score=_env_float("MIN_SPARSE_SCORE", 0.05),
            min_chunk_tokens=_env_int("MIN_CHUNK_TOKENS", 80),
        ).validate()

    def validate(self) -> "Settings":
        """Fail fast on settings that would silently break chunking or retrieval."""
        errors = []
        if self.chunk_size_tokens <= 0:
            errors.append("CHUNK_SIZE_TOKENS must be > 0")
        if not 0 <= self.chunk_overlap_tokens < max(self.chunk_size_tokens, 1):
            errors.append("CHUNK_OVERLAP_TOKENS must be >= 0 and smaller than CHUNK_SIZE_TOKENS")
        if self.rrf_k <= 0:
            errors.append("RRF_K must be > 0")
        if self.dense_weight < 0 or self.sparse_weight < 0:
            errors.append("DENSE_WEIGHT and SPARSE_WEIGHT must be >= 0")
        if self.dense_weight == 0 and self.sparse_weight == 0:
            errors.append("DENSE_WEIGHT and SPARSE_WEIGHT cannot both be 0")
        if self.default_top_k <= 0:
            errors.append("DEFAULT_TOP_K must be > 0")
        if self.default_candidate_pool < self.default_top_k:
            errors.append("DEFAULT_CANDIDATE_POOL must be >= DEFAULT_TOP_K")
        if self.rerank_max_chunks <= 0:
            errors.append("RERANK_MAX_CHUNKS must be > 0")
        if not 0 < self.rerank_relative_factor <= 1:
            errors.append("RERANK_RELATIVE_FACTOR must be in (0, 1]")
        if not 0 <= self.citation_min_similarity <= 1:
            errors.append("CITATION_MIN_SIMILARITY must be in [0, 1]")
        if not 0 <= self.rerank_min_score <= 1:
            errors.append("RERANK_MIN_SCORE must be in [0, 1]")
        if not 0 <= self.rerank_abstain_score <= 1:
            errors.append("RERANK_ABSTAIN_SCORE must be in [0, 1]")
        if self.embedding_dim <= 0:
            errors.append("EMBEDDING_DIM must be > 0")
        if self.min_sparse_score < 0:
            errors.append("MIN_SPARSE_SCORE must be >= 0")
        if self.min_chunk_tokens < 0:
            errors.append("MIN_CHUNK_TOKENS must be >= 0")
        if errors:
            raise ValueError("Invalid configuration: " + "; ".join(errors))
        return self

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent


@lru_cache
def get_settings() -> Settings:
    return Settings.from_env()
