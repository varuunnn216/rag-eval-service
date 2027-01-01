#!/usr/bin/env python3
"""Ingest one or more markdown/text documents into a remote or local RAG service.

Reads ADMIN_TOKEN from the environment (never pass secrets on the command line).

Usage:
  ADMIN_TOKEN=... python3 scripts/ingest_remote.py \
      --base-url https://rag-eval-service.vercel.app \
      --file data/corpus/14_meridian_transit_handbook.md

  ADMIN_TOKEN=... python3 scripts/ingest_remote.py \
      --base-url https://rag-eval-service.vercel.app \
      --dir data/corpus
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def _derive_doc_id(path: Path) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem).strip("_").lower()
    if not stem:
        raise ValueError(
            f"cannot derive a document ID from the file name {path.name!r}; "
            "rename the file or pass --doc-id"
        )
    if stem.startswith("doc_"):
        return stem
    return f"doc_{stem}"


def _derive_title(content: str, fallback: str) -> str:
    for line in content.splitlines():
        stripped = line.strip()
        # Skip an empty "# " heading rather than sending a blank title.
        if stripped.startswith("# ") and stripped[2:].strip():
            return stripped[2:].strip()
    return fallback.replace("_", " ").replace("-", " ").title()


def _ingest_one(
    base_url: str,
    admin_token: str,
    file_path: Path,
    *,
    doc_id: str | None = None,
    title: str | None = None,
    source: str | None = None,
) -> dict:
    content = file_path.read_text(encoding="utf-8")
    resolved_id = doc_id or _derive_doc_id(file_path)
    resolved_title = title or _derive_title(content, file_path.stem)
    resolved_source = source or file_path.name

    payload = {
        "documents": [
            {
                "id": resolved_id,
                "document_id": resolved_id,
                "title": resolved_title,
                "source": resolved_source,
                "content": content,
                "metadata": {"uploaded_via": "ingest_remote.py"},
            }
        ]
    }
    url = f"{base_url.rstrip('/')}/api/v1/ingest"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Admin-Token": admin_token,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Request failed for {url}: {exc.reason}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingest markdown/text files into a deployed RAG service using ADMIN_TOKEN."
    )
    parser.add_argument(
        "--base-url",
        # A blank RAG_BASE_URL (e.g. left empty in a .env) means the default.
        default=(os.environ.get("RAG_BASE_URL") or "").strip() or DEFAULT_BASE_URL,
        help="Target service base URL (default: $RAG_BASE_URL or http://127.0.0.1:8000)",
    )
    parser.add_argument("--file", type=Path, help="Single .md or .txt file to ingest")
    parser.add_argument("--dir", type=Path, help="Directory of .md/.txt files to ingest")
    parser.add_argument("--doc-id", help="Optional explicit document ID (only with --file)")
    parser.add_argument("--title", help="Optional explicit document title (only with --file)")
    parser.add_argument("--source", help="Optional explicit source label (only with --file)")
    args = parser.parse_args()

    args.base_url = args.base_url.strip()
    parts = urlsplit(args.base_url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        parser.error(
            f"--base-url must be an http:// or https:// URL such as {DEFAULT_BASE_URL}, "
            f"got {args.base_url!r}"
        )
    if bool(args.file) == bool(args.dir):
        parser.error("Provide exactly one of --file or --dir")
    if args.dir:
        # These name one document; with --dir they used to apply silently when
        # the directory happened to hold a single file and be ignored otherwise.
        per_file = [
            flag for flag, value in (("--doc-id", args.doc_id), ("--title", args.title), ("--source", args.source))
            if value is not None
        ]
        if per_file:
            parser.error(f"{', '.join(per_file)} can only be used with --file, not --dir")

    admin_token = (os.environ.get("ADMIN_TOKEN") or "").strip()
    if not admin_token:
        print("Error: ADMIN_TOKEN environment variable is required.", file=sys.stderr)
        return 1

    files: list[Path] = []
    if args.file:
        if not args.file.is_file():
            print(f"Error: File not found: {args.file}", file=sys.stderr)
            return 1
        files = [args.file]
    elif args.dir:
        if not args.dir.is_dir():
            print(f"Error: Directory not found: {args.dir}", file=sys.stderr)
            return 1
        files = sorted(
            p for p in args.dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".md", ".markdown", ".txt"}
        )
        if not files:
            print(f"Error: No .md or .txt files found in {args.dir}", file=sys.stderr)
            return 1

    total_chunks = 0
    for done, fpath in enumerate(files):
        try:
            result = _ingest_one(
                args.base_url,
                admin_token,
                fpath,
                doc_id=args.doc_id,
                title=args.title,
                source=args.source,
            )
        except UnicodeDecodeError:
            result = None
            reason = "not a UTF-8 text file"
        except (RuntimeError, ValueError) as exc:
            result = None
            reason = str(exc)
        if result is None:
            # Stop at the first failure: the rest would most likely fail the same way
            # (bad token, service down), and the summary says which files are in.
            print(f"Error: could not ingest {fpath}: {reason}", file=sys.stderr)
            print(
                f"Stopped after {done} of {len(files)} file(s) ({total_chunks} chunk(s) created).",
                file=sys.stderr,
            )
            return 1
        chunks = int(result.get("chunks_created", 0))
        total_chunks += chunks
        doc_ids = ", ".join(result.get("document_ids", []))
        print(f"Ingested {fpath.name} -> {doc_ids} ({chunks} chunks)")

    print(f"Done: {len(files)} file(s), {total_chunks} chunk(s) created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
