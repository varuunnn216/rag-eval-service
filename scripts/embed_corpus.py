"""
Embed the bundled corpus once with Gemini and save the vectors, so the live app needs no
embedding requests for the corpus at start-up.

    python -m scripts.embed_corpus

Uses strict mode: a failed request stops the script instead of saving an offline vector.
Writes data/corpus_embeddings.npz (float32, readable with allow_pickle=False):
  keys     SHA-256 of the exact text embedded for each chunk
  vectors  one L2-normalized float32 row per key
  model    the embedding model, e.g. gemini-embedding-001
  dim      the vector dimension
Run it again whenever a corpus document, the chunker or the chunk settings change: a test
fails until every corpus chunk has a saved vector.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from app.ingestion.embedder import EmbeddingService, load_saved_vectors, saved_vectors_path, text_key
from app.ingestion.seed import corpus_embedding_texts


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=None, help="Default: data/corpus_embeddings.npz")
    args = parser.parse_args(argv)
    output = args.output or saved_vectors_path()

    service = EmbeddingService(strict=True)
    if not service._has_real_api_key():
        print("A real GEMINI_API_KEY is needed, with DISABLE_GEMINI_EMBEDDINGS unset.", file=sys.stderr)
        return 1
    texts = list(dict.fromkeys(corpus_embedding_texts()))
    vectors = service.embed_documents(texts)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        keys=np.array([text_key(t) for t in texts], dtype="<U64"),
        vectors=np.array(vectors, dtype=np.float32),
        model=np.array(service.model),
        dim=np.array(service.dim),
    )
    model, dim, saved = load_saved_vectors(output)
    print(f"Saved {len(saved)} vectors ({model}, {dim} dimensions) to {output}.")
    return 0 if len(saved) == len(texts) else 1


if __name__ == "__main__":
    sys.exit(main())
