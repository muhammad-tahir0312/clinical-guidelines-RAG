import argparse
import json
import os
import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

DEFAULT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
DEFAULT_GEMINI_MODEL = "gemini-1.5-pro"
DEFAULT_MANIFEST = "data/vectorstore/index_manifest.json"
RRF_K = 60


def resolve_manifest_path(manifest_path: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    base_dir = manifest_path.parent
    project_root = base_dir.parent.parent
    candidates = [base_dir / candidate, project_root / candidate, candidate]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def tokenize_for_bm25(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_indexes(manifest_path: Path, model_name: str):
    model = SentenceTransformer(model_name, device="cpu")
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        indexes = {}
        for label, entry in manifest.get("indexes", {}).items():
            index_path = resolve_manifest_path(manifest_path, entry["index_path"])
            chunks_path = resolve_manifest_path(manifest_path, entry["chunks_path"])
            raw_bm25_path = entry.get("bm25_path")
            bm25_path = resolve_manifest_path(manifest_path, raw_bm25_path) if raw_bm25_path else None
            index = faiss.read_index(str(index_path))
            with open(chunks_path, "rb") as f:
                chunks = pickle.load(f)
            if bm25_path and bm25_path.exists() and bm25_path.is_file():
                with open(bm25_path, "rb") as f:
                    bm25_tokens = pickle.load(f)
            else:
                bm25_tokens = [tokenize_for_bm25(chunk["text"]) for chunk in chunks]
            bm25 = BM25Okapi(bm25_tokens)
            indexes[label] = {"index": index, "chunks": chunks, "bm25": bm25, "bm25_tokens": bm25_tokens}
        if indexes:
            return indexes, model, manifest

    fallback_index = Path("data/vectorstore/guideline_index.faiss")
    fallback_chunks = Path("data/vectorstore/chunks_metadata.pkl")
    if fallback_index.exists() and fallback_chunks.exists():
        index = faiss.read_index(str(fallback_index))
        with open(fallback_chunks, "rb") as f:
            chunks = pickle.load(f)
        bm25_tokens = [tokenize_for_bm25(chunk["text"]) for chunk in chunks]
        bm25 = BM25Okapi(bm25_tokens)
        return {"guidelines": {"index": index, "chunks": chunks, "bm25": bm25, "bm25_tokens": bm25_tokens}}, model, None

    raise RuntimeError("No index manifest or fallback index found. Run ingest.py first.")


def embed_query(model, query: str) -> np.ndarray:
    embedding = model.encode([query], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(embedding)
    return embedding


def collect_dense_results(label: str, bundle: dict, query_embedding: np.ndarray, top_k: int):
    index = bundle["index"]
    chunks = bundle["chunks"]
    distances, indices = index.search(query_embedding, top_k)
    results = []
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        chunk = chunks[idx]
        results.append((chunk, rank, float(dist), "dense", label))
    return results


def collect_bm25_results(label: str, bundle: dict, query_tokens: list[str], top_k: int):
    bm25 = bundle["bm25"]
    scores = bm25.get_scores(query_tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    chunks = bundle["chunks"]
    results = []
    for rank, idx in enumerate(top_indices, start=1):
        results.append((chunks[idx], rank, float(scores[idx]), "bm25", label))
    return results


def matches_condition(chunk: dict, condition_filter: str | None) -> bool:
    if not condition_filter:
        return True
    tag = chunk.get("condition_tag", "general")
    if tag == condition_filter:
        return True
    if condition_filter == "myocarditis" and chunk.get("doc_group") == "cmr_imaging":
        return tag in {"myocarditis", "cmr_mapping", "general"}
    if condition_filter == "heart_failure" and chunk.get("doc_group") == "guidelines":
        return tag in {"heart_failure", "general"}
    return False


def retrieve_guidelines(
    query: str,
    indexes: dict,
    model,
    top_k: int = 5,
    per_index_k: int = 12,
    bm25_k: int = 12,
    condition_filter: str | None = None,
    debug: bool = False,
    relax_condition_filter: bool = True,
    rerank: bool = False,
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rerank_top_k: int = 10,
):
    query_embedding = embed_query(model, query)
    query_tokens = tokenize_for_bm25(query)

    all_results = []
    for label, bundle in indexes.items():
        dense_results = collect_dense_results(label, bundle, query_embedding, max(per_index_k, top_k))
        bm25_results = collect_bm25_results(label, bundle, query_tokens, max(bm25_k, top_k))
        for chunk, rank, score, method, index_label in dense_results + bm25_results:
            if not matches_condition(chunk, condition_filter):
                continue
            all_results.append(
                {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "score": float(score),
                    "index": index_label,
                    "condition_tag": chunk.get("condition_tag", "general"),
                    "doc_group": chunk.get("doc_group", index_label),
                    "chunk_id": chunk.get("chunk_id"),
                    "rank": rank,
                    "method": method,
                }
            )

    if not all_results and condition_filter and relax_condition_filter:
        return retrieve_guidelines(
            query,
            indexes,
            model,
            top_k=top_k,
            per_index_k=per_index_k,
            condition_filter=None,
            debug=debug,
            relax_condition_filter=False,
        )
    if not all_results:
        return []

    deduped = {}
    for result in all_results:
        key = result.get("chunk_id") or result["text"][:120]
        entry = deduped.get(key)
        if entry is None:
            entry = {
                **result,
                "rrf_score": 0.0,
                "methods": set(),
            }
        entry["rrf_score"] += 1.0 / (RRF_K + result["rank"])
        entry["methods"].add(result["method"])
        deduped[key] = entry

    def relevance_boost(q: str, text: str) -> float:
        ql = q.lower()
        tl = text.lower()
        boost = 0.0
        if any(term in ql for term in ["criteria", "diagnosis", "threshold", "sensitivity", "specificity"]):
            if any(term in tl for term in ["criteria", "criterion", "threshold", "sensitivity", "specificity"]):
                boost += 0.02
        if any(term in ql for term in ["t1", "t2", "mapping", "lake louise", "ecv"]):
            if any(term in tl for term in ["t1", "t2", "mapping", "lake louise", "ecv", "extracellular volume"]):
                boost += 0.03
        if any(term in ql for term in ["icd", "ejection fraction", "lvef"]):
            if any(term in tl for term in ["icd", "implantable cardioverter", "ejection fraction", "lvef", "%"]):
                boost += 0.02
        return boost

    fused = list(deduped.values())
    for item in fused:
        item["rrf_score"] += relevance_boost(query, item["text"])
    fused.sort(key=lambda item: item["rrf_score"], reverse=True)

    if rerank and fused:
        reranker = CrossEncoder(rerank_model, device="cpu")
        rerank_candidates = fused[: max(rerank_top_k, top_k)]
        pairs = [(query, item["text"]) for item in rerank_candidates]
        scores = reranker.predict(pairs)
        for item, score in zip(rerank_candidates, scores):
            item["rerank_score"] = float(score)
        rerank_candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
        return rerank_candidates[:top_k]

    return fused[:top_k]


def build_query(ef: int | None, scar_pattern: str | None, lv_mass_index: int | None):
    parts = []
    if ef is not None:
        parts.append(f"Ejection fraction {ef}%")
    if scar_pattern:
        parts.append(f"scar pattern {scar_pattern}")
    if lv_mass_index is not None:
        parts.append(f"LV mass index {lv_mass_index} g/m2")
    return ", ".join(parts)


def query_guideline_rag(query: str, guideline_chunks, gemini_model: str):
    import google.generativeai as genai

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")

    genai.configure(api_key=api_key)

    context = "\n\n".join(
        [f"[Source: {r['source']}, Page {r['page']}]\n{r['text']}" for r in guideline_chunks]
    )

    prompt = f"""You are a cardiac MRI reporting assistant grounded in clinical guidelines.

IMAGING FINDINGS:
{query}

RELEVANT GUIDELINE PASSAGES:
{context}

Based ONLY on the guideline passages above, provide:
1. The matched diagnostic criterion
2. The specific recommendation
3. The exact citation (guideline name, page, section if visible)

Do not add any information not present in the retrieved passages."""

    model = genai.GenerativeModel(gemini_model)
    response = model.generate_content(prompt)

    return response.text


def main():
    parser = argparse.ArgumentParser(description="Retrieve guideline chunks or run RAG.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    retrieve_parser = subparsers.add_parser("retrieve", help="Retrieve guideline chunks")
    retrieve_parser.add_argument("--query", required=True)
    retrieve_parser.add_argument("--top-k", type=int, default=5)
    retrieve_parser.add_argument("--per-index-k", type=int, default=12)
    retrieve_parser.add_argument("--bm25-k", type=int, default=12)
    retrieve_parser.add_argument("--condition-filter", default="")
    retrieve_parser.add_argument("--manifest-path", default=DEFAULT_MANIFEST)
    retrieve_parser.add_argument("--model", default=DEFAULT_MODEL)
    retrieve_parser.add_argument("--rerank", action="store_true")
    retrieve_parser.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    retrieve_parser.add_argument("--rerank-top-k", type=int, default=10)

    rag_parser = subparsers.add_parser("rag", help="Retrieve and generate with Gemini")
    rag_parser.add_argument("--query", default="")
    rag_parser.add_argument("--ef", type=int)
    rag_parser.add_argument("--scar-pattern", default="")
    rag_parser.add_argument("--lv-mass-index", type=int)
    rag_parser.add_argument("--top-k", type=int, default=5)
    rag_parser.add_argument("--per-index-k", type=int, default=12)
    rag_parser.add_argument("--bm25-k", type=int, default=12)
    rag_parser.add_argument("--condition-filter", default="")
    rag_parser.add_argument("--manifest-path", default=DEFAULT_MANIFEST)
    rag_parser.add_argument("--model", default=DEFAULT_MODEL)
    rag_parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    rag_parser.add_argument("--rerank", action="store_true")
    rag_parser.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    rag_parser.add_argument("--rerank-top-k", type=int, default=10)

    args = parser.parse_args()

    indexes, model, _manifest = load_indexes(Path(args.manifest_path), args.model)

    if args.command == "retrieve":
        condition_filter = args.condition_filter.strip() or None
        results = retrieve_guidelines(
            args.query,
            indexes,
            model,
            top_k=args.top_k,
            per_index_k=args.per_index_k,
            bm25_k=args.bm25_k,
            condition_filter=condition_filter,
            rerank=args.rerank,
            rerank_model=args.rerank_model,
            rerank_top_k=args.rerank_top_k,
        )
        for i, result in enumerate(results, start=1):
            print(
                f"[{i}] RRF: {result['rrf_score']:.4f} | {result['source']} p.{result['page']} | {result['index']}"
            )
            print(result["text"][:300])
            print("-")
        return

    if args.command == "rag":
        query = args.query.strip() or build_query(args.ef, args.scar_pattern, args.lv_mass_index)
        if not query:
            raise RuntimeError("Provide --query or structured fields (--ef, --scar-pattern, --lv-mass-index)")

        condition_filter = args.condition_filter.strip() or None
        results = retrieve_guidelines(
            query,
            indexes,
            model,
            top_k=args.top_k,
            per_index_k=args.per_index_k,
            bm25_k=args.bm25_k,
            condition_filter=condition_filter,
            rerank=args.rerank,
            rerank_model=args.rerank_model,
            rerank_top_k=args.rerank_top_k,
        )
        recommendation = query_guideline_rag(query, results, args.gemini_model)
        print(recommendation)


if __name__ == "__main__":
    main()
