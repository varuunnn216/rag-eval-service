from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import env_flag, get_settings
from app.retry import EVAL_TRIES, call_with_retries

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "is", "are", "was", "were", "be", "been", "as", "at", "from", "that", "this",
    "it", "what", "how", "when", "which", "does", "do", "can", "into", "using",
    "who", "where", "why", "must", "want", "wants", "should", "would", "could",
    "have", "has", "had", "will", "shall", "may", "might", "if", "then", "than",
}


def _stem_token(tok: str) -> str:
    """Lightweight suffix stripping so morphological variants share vector dimensions."""
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("es"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _normalize_vector(values: List[float]) -> List[float]:
    """L2-normalize a vector to unit length (||v||_2 = 1.0) for cosine similarity."""
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 1e-12:
        return [0.0 for _ in values]
    return [v / norm for v in values]


def is_l2_normalized(values: List[float], tol: float = 1e-3) -> bool:
    """Verify that an embedding vector has unit L2 norm within tolerance."""
    if not values:
        return False
    norm = math.sqrt(sum(v * v for v in values))
    return abs(norm - 1.0) <= tol


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Compute cosine similarity (1.0 - cosine_distance) matching pgvector `1 - (a <=> b)`.
    Both vectors are normalized to unit L2 norm so dot product == cosine similarity in [-1.0, 1.0].
    """
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    sim = dot / (norm_a * norm_b)
    return max(-1.0, min(1.0, sim))


def _deterministic_feature_embedding(text: str, dim: int = 768) -> List[float]:
    """
    Compute a deterministic L2-normalized feature-hashed vector (stems + bigrams + char n-grams).
    Used as an offline fallback when GEMINI_API_KEY is not configured or network is unavailable.
    """
    vec = [0.0] * dim
    raw_tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    stems = [_stem_token(t) for t in raw_tokens]

    features: List[tuple[str, float]] = []
    for s in stems:
        features.append((f"u:{s}", 2.0))
        if len(s) >= 4:
            for i in range(len(s) - 2):
                features.append((f"c3:{s[i:i+3]}", 0.35))
    for i in range(len(stems) - 1):
        features.append((f"b:{stems[i]}_{stems[i+1]}", 1.5))

    if not features:
        features = [("empty", 1.0)]

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    return _normalize_vector(vec)


class EmbeddingError(RuntimeError):
    """Raised in strict mode when Gemini embeddings fail."""


EMBED_BATCH_SIZE = 50
DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"

# Gemini requests that failed outside strict mode since this process started. Each one left a
# query or an upload to keyword search; none was replaced with an offline vector.
_failed_requests = 0


def text_key(text: str) -> str:
    """Key of a saved vector: the SHA-256 of the exact text that was embedded."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def saved_vectors_path() -> Path:
    return get_settings().project_root / "data" / "corpus_embeddings.npz"


# (path, modification time) -> (model, dim, {text_key: vector}); loaded once per file version.
_saved_vectors: Dict[Tuple[str, float], Tuple[str, int, Dict[str, List[float]]]] = {}


def load_saved_vectors(path: Optional[Path] = None) -> Tuple[str, int, Dict[str, List[float]]]:
    """
    Read the corpus vectors saved by `scripts/embed_corpus.py`: (model, dimension, vectors by
    text key). A missing or unreadable file gives no vectors. Never unpickles anything.
    """
    path = path or saved_vectors_path()
    try:
        stamp = (str(path), path.stat().st_mtime)
    except OSError:
        return "", 0, {}
    if stamp not in _saved_vectors:
        try:
            import numpy as np

            with np.load(path, allow_pickle=False) as data:
                model, dim = str(data["model"]), int(data["dim"])
                keys, vectors = data["keys"], data["vectors"]
                if vectors.shape != (len(keys), dim):
                    raise ValueError(f"vectors have shape {vectors.shape}, expected ({len(keys)}, {dim})")
                by_key = {str(k): _normalize_vector(v.astype(float).tolist()) for k, v in zip(keys, vectors)}
        except Exception as exc:
            logger.warning("Saved corpus vectors in %s can't be read (%s); ignoring them.", path, exc)
            model, dim, by_key = "", 0, {}
        _saved_vectors.clear()
        _saved_vectors[stamp] = (model, dim, by_key)
    return _saved_vectors[stamp]


def embedding_label() -> str:
    """Name the embeddings this process has been using, including any failed requests."""
    service = EmbeddingService()
    if not service._has_real_api_key():
        return "offline-hash"
    if _failed_requests:
        return f"{service.model} (keyword search only after {_failed_requests} failed requests)"
    return service.model


def embedding_status() -> Dict[str, Any]:
    """What /health reports about embeddings: the model, and where the corpus vectors come from."""
    service = EmbeddingService()
    if not service._has_real_api_key():
        return {"model": "offline-hash", "corpus_vectors": "offline-hash", "saved_vectors": 0,
                "failed_requests": 0, "label": "Offline hash vectors (no API key)"}
    saved = service._saved()
    label = f"{service.model}, " + ("corpus vectors saved in advance" if saved else "corpus embedded at start-up")
    if _failed_requests:
        label += f"; {_failed_requests} failed request(s) fell back to keyword search"
    return {
        "model": service.model,
        "corpus_vectors": "saved" if saved else "computed at start-up",
        "saved_vectors": len(saved),
        "failed_requests": _failed_requests,
        "label": label,
    }


# Real Gemini vectors only: a failure is never stored, so the next request tries again.
_EMBEDDING_CACHE: Dict[Tuple[str, int, str, str], List[float]] = {}


class EmbeddingService:
    """
    L2-normalized document and query embeddings from Gemini.

    - Without a real API key every vector is an offline hash vector, so documents and queries
      always match each other.
    - With a real key, documents whose exact text was saved by `scripts/embed_corpus.py` use the
      saved vector and make no request. Anything else is sent to Gemini once; if that fails, the
      result is None and the text is searched by keywords only. Real and offline vectors are
      never mixed.
    - `strict=True` (evaluation runs) never uses the saved vectors, retries a 429 or 503, and
      raises `EmbeddingError` on any other failure.
    """

    def __init__(self, strict: bool = False) -> None:
        self.strict = strict
        self.settings = get_settings()
        self.dim = self.settings.embedding_dim
        self.model = self.settings.embedding_model

    def _has_real_api_key(self) -> bool:
        if env_flag("DISABLE_GEMINI_EMBEDDINGS"):
            return False
        key = (self.settings.gemini_api_key or "").strip()
        return bool(key and key != "your_gemini_api_key_here")

    def _saved(self) -> Dict[str, List[float]]:
        """Saved corpus vectors, if they were made with this model and dimension."""
        model, dim, vectors = load_saved_vectors()
        if vectors and (model, dim) != (self.model, self.dim):
            logger.warning(
                "Saved corpus vectors are for %s/%d, not %s/%d; ignoring them.", model, dim, self.model, self.dim
            )
            return {}
        return vectors

    def _rest_embed_batch(self, texts: List[str], task_type: str) -> List[List[float]]:
        """Call Gemini REST batchEmbedContents directly without requiring google-genai."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:batchEmbedContents"
        requests_payload = [
            {
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
                "outputDimensionality": self.dim,
            }
            for text in texts
        ]
        req = urllib.request.Request(
            url,
            data=json.dumps({"requests": requests_payload}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.settings.gemini_api_key,
            },
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [_normalize_vector(list(emb["values"])) for emb in data["embeddings"]]

    def _request(self, texts: List[str], task_type: str, tries: int) -> List[List[float]]:
        """One Gemini request for `texts`, tried up to `tries` times on 429 or 503. Raises `EmbeddingError`."""
        try:
            from google import genai
            from google.genai import types

            def request() -> List[List[float]]:
                # Keep a reference: the library closes the connection when the client is discarded.
                client = genai.Client(api_key=self.settings.gemini_api_key)
                response = client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim),
                )
                return [_normalize_vector(list(emb.values)) for emb in response.embeddings]
        except ImportError:

            def request() -> List[List[float]]:
                return self._rest_embed_batch(texts, task_type)

        try:
            vectors = call_with_retries(request, tries)
        except Exception as exc:
            raise EmbeddingError(f"Gemini embeddings failed ({task_type}): {exc}") from exc
        if len(vectors) != len(texts):
            raise EmbeddingError(f"Gemini returned {len(vectors)} embeddings for {len(texts)} texts.")
        return vectors

    def _embed_strict(self, texts: List[str], task_type: str) -> List[List[float]]:
        """One Gemini request for `texts`: retried if Gemini is busy, never replaced by a fallback."""
        return self._request(texts, task_type, EVAL_TRIES)

    def _embed_live(self, texts: List[str], task_type: str) -> Optional[List[List[float]]]:
        """One Gemini request for `texts`, not retried; None if it fails, so nothing waits."""
        global _failed_requests
        try:
            return self._request(texts, task_type, 1)
        except EmbeddingError as exc:
            _failed_requests += 1
            logger.warning("%s Using keyword search only for these %d text(s).", exc, len(texts))
            return None

    def embed_documents(
        self, texts: List[str], batch_size: int = EMBED_BATCH_SIZE
    ) -> List[Optional[List[float]]]:
        """
        Embed document chunks for indexing (L2-normalized). Outside strict mode a chunk whose
        request failed gets None: keyword search only, never an offline vector.
        """
        if not texts:
            return []

        if not self._has_real_api_key():
            return [_deterministic_feature_embedding(t, self.dim) for t in texts]

        def cache_key(text: str) -> Tuple[str, int, str, str]:
            return (self.model, self.dim, DOCUMENT_TASK, text)

        saved = {} if self.strict else self._saved()
        missing = list(dict.fromkeys(
            t for t in texts if cache_key(t) not in _EMBEDDING_CACHE and text_key(t) not in saved
        ))
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            if self.strict:
                vectors: Optional[List[List[float]]] = self._embed_strict(batch, DOCUMENT_TASK)
            else:
                vectors = self._embed_live(batch, DOCUMENT_TASK)
            for text, vec in zip(batch, vectors or []):
                _EMBEDDING_CACHE[cache_key(text)] = vec

        return [_EMBEDDING_CACHE.get(cache_key(t)) or saved.get(text_key(t)) for t in texts]

    def embed_query(self, query: str) -> Optional[List[float]]:
        """
        Embed a search query (L2-normalized). Outside strict mode a failed request gives None,
        meaning keyword search only for this query; the failure isn't cached.
        """
        if not self._has_real_api_key():
            return _deterministic_feature_embedding(query, self.dim)

        key = (self.model, self.dim, QUERY_TASK, query)
        if key not in _EMBEDDING_CACHE:
            vectors = self._embed_strict([query], QUERY_TASK) if self.strict else self._embed_live([query], QUERY_TASK)
            if vectors is None:
                return None
            _EMBEDDING_CACHE[key] = vectors[0]
        return _EMBEDDING_CACHE[key]
