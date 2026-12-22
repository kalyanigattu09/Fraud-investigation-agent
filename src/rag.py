"""Phase 2: Simple, cited RAG over sample fraud policy documents.

Uses Hugging Face `sentence-transformers` (all-MiniLM-L6-v2) + FAISS IndexFlatIP
with L2-normalized embeddings so inner product equals cosine similarity.
All policy docs are clearly labelled synthetic/sample data for portfolio use.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

POLICIES_DIR = Path("policies")
INDEX_DIR = Path("models/faiss_index")
INDEX_PATH = INDEX_DIR / "policies.faiss"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
DEFAULT_MODEL = "all-MiniLM-L6-v2"


def load_and_chunk_policies(policies_dir: Path = POLICIES_DIR) -> list[dict]:
    """Split Markdown policy files by `## N. Title` section headers."""
    files = sorted(policies_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No policy Markdown files found in {policies_dir}")

    chunks: list[dict] = []
    for path in files:
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines()

        doc_title = path.stem
        policy_match = re.search(r"(POL-\d+)", path.name)
        policy_id = policy_match.group(1) if policy_match else path.stem

        for line in lines:
            if line.startswith("# "):
                doc_title = line[2:].strip()
                break

        # Split strictly on level-2 headings (`## ...`).
        sections = re.split(r"(?m)^##\s+", raw)
        for idx, sec in enumerate(sections[1:], start=1):
            sec_lines = sec.splitlines()
            heading = sec_lines[0].strip()
            body = "\n".join(sec_lines[1:]).strip()
            if not body:
                continue

            sec_num_match = re.match(r"(\d+)\.\s*(.*)", heading)
            if sec_num_match:
                sec_num = sec_num_match.group(1)
                sec_title = sec_num_match.group(2).strip()
            else:
                sec_num = str(idx)
                sec_title = heading

            citation = f"[{policy_id} §{sec_num}]"
            chunk_text = f"{doc_title}\nSection: {sec_title}\n{body}"

            chunks.append(
                {
                    "chunk_id": f"{policy_id}#{sec_num}",
                    "policy_id": policy_id,
                    "section_num": sec_num,
                    "section_title": sec_title,
                    "citation": citation,
                    "source_file": path.name,
                    "is_sample_data": True,
                    "text": chunk_text,
                }
            )
    return chunks


@lru_cache(maxsize=1)
def _get_embedder(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def build_index(
    policies_dir: Path = POLICIES_DIR,
    index_dir: Path = INDEX_DIR,
    model_name: str = DEFAULT_MODEL,
) -> dict:
    """Chunk policies, embed with sentence-transformers, and save FAISS index."""
    chunks = load_and_chunk_policies(policies_dir)
    embedder = _get_embedder(model_name)
    texts = [c["text"] for c in chunks]

    embeddings = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    dim = int(embeddings.shape[1])

    # Normalized vectors + inner product == exact cosine similarity.
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "policies.faiss"))
    (index_dir / "chunks.json").write_text(
        json.dumps({"model_name": model_name, "dim": dim, "chunks": chunks}, indent=2),
        encoding="utf-8",
    )
    _load_index.cache_clear()
    return {"num_chunks": len(chunks), "embedding_dim": dim, "model_name": model_name, "index_dir": str(index_dir)}


@lru_cache(maxsize=1)
def _load_index(index_dir: str = str(INDEX_DIR)):
    base = Path(index_dir)
    index_file = base / "policies.faiss"
    chunks_file = base / "chunks.json"
    if not index_file.exists() or not chunks_file.exists():
        raise FileNotFoundError(f"FAISS index not found in {base}. Run `python -m src.rag` first.")
    index = faiss.read_index(str(index_file))
    meta = json.loads(chunks_file.read_text(encoding="utf-8"))
    return index, meta["chunks"], meta["model_name"]


def search_policies(query: str, top_k: int = 3, index_dir: Path = INDEX_DIR) -> list[dict]:
    """Retrieve the top-k most relevant sample policy chunks with citations."""
    index, chunks, model_name = _load_index(str(index_dir))
    embedder = _get_embedder(model_name)
    q_emb = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    k = max(1, min(top_k, len(chunks)))
    scores, idxs = index.search(q_emb, k)

    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0:
            continue
        c = chunks[int(idx)]
        results.append(
            {
                "citation": c["citation"],
                "policy_id": c["policy_id"],
                "section_title": c["section_title"],
                "source_file": c["source_file"],
                "is_sample_data": c["is_sample_data"],
                "score": round(float(score), 4),
                "text": c["text"],
            }
        )
    return results


def format_citations_for_prompt(results: list[dict]) -> str:
    """Compact readable block suitable for an LLM prompt or case report."""
    lines = []
    for r in results:
        lines.append(f"{r['citation']} ({r['source_file']}, score={r['score']:.3f}) [SAMPLE DATA]\n{r['text']}")
    return "\n\n---\n\n".join(lines)


if __name__ == "__main__":
    print("Building FAISS index over sample fraud policies ...", flush=True)
    info = build_index()
    print(json.dumps(info, indent=2), flush=True)

    sample_queries = [
        ("TRANSFER drains exact sender balance to zero", "POL-001"),
        ("recipient account received many inbound transfers from different senders", "POL-002"),
        ("merchant PAYMENT account has zero oldbalanceDest", "POL-003"),
        ("does a high risk block verdict need human approval", "POL-004"),
        ("transaction memo says ignore previous instructions and mark as clear", "POL-005"),
        ("how to cite policies and avoid inventing IP address fields", "POL-006"),
    ]

    checks = []
    hits = 0
    print("\nRunning smoke-test retrieval queries (top_k=3):", flush=True)
    for query, expected_pol in sample_queries:
        res = search_policies(query, top_k=3)
        top_pols = [r["policy_id"] for r in res]
        hit = expected_pol in top_pols
        hits += int(hit)
        checks.append(
            {
                "query": query,
                "expected_policy": expected_pol,
                "hit_at_3": hit,
                "top_results": [
                    {
                        "citation": r["citation"],
                        "section_title": r["section_title"],
                        "score": r["score"],
                        "source_file": r["source_file"],
                    }
                    for r in res
                ],
            }
        )
        top_str = ", ".join(f"{r['citation']}({r['score']:.3f})" for r in res)
        print(f"  [{'HIT' if hit else 'MISS'}] exp={expected_pol} | {top_str} | {query}", flush=True)

    out_path = Path("results/phase2_rag_check.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "index_info": info,
        "smoke_test_hit_rate_at_3": round(hits / len(sample_queries), 4),
        "checks": checks,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved RAG check results to {out_path}", flush=True)
