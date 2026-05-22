import argparse
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import faiss
import fitz
import numpy as np
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
DEFAULT_GROUP_CONFIG = "data/corpus_groups.json"
DEFAULT_MANIFEST_PATH = "data/vectorstore/index_manifest.json"

GROUP_KEYWORDS = {
    "cmr_imaging": [
        "cmr",
        "cardiac mri",
        "magnetic resonance",
        "mapping",
        "t1",
        "t2",
        "t2*",
        "ecv",
        "extracellular volume",
        "myocarditis",
        "inflammation",
        "lake louise",
        "scmr",
    ],
    "guidelines": [
        "guideline",
        "guidelines",
        "heart failure",
        "cardiomyopathy",
        "esc",
        "aha",
        "acc",
        "hfsa",
    ],
}

CONDITION_ANCHORS = {
    "myocarditis": [
        "myocarditis diagnostic criteria",
        "acute myocardial inflammation",
        "inflammatory cardiomyopathy",
        "myocardial inflammation",
        "inflammatory heart disease",
        "lake louise criteria",
        "myocardial edema",
        "myocardial oedema",
    ],
    "cmr_mapping": [
        "t1 mapping",
        "t2 mapping",
        "extracellular volume",
        "parametric mapping",
        "tissue characterization",
        "tissue characterisation",
    ],
    "HCM": [
        "hypertrophic cardiomyopathy",
        "sarcomeric hypertrophic cardiomyopathy",
        "left ventricular outflow tract obstruction",
    ],
    "DCM": [
        "dilated cardiomyopathy",
        "non-dilated left ventricular cardiomyopathy",
        "lmna cardiomyopathy",
    ],
    "heart_failure": [
        "heart failure",
        "reduced ejection fraction",
        "preserved ejection fraction",
        "hfrEF",
        "hfpef",
    ],
}


def normalize_text(text: str) -> str:
    cleaned = text.replace("-\n", "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_text_from_pdf(pdf_path: Path):
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc):
        text = normalize_text(page.get_text("text"))
        if not text:
            continue
        pages.append(
            {
                "page": page_num + 1,
                "text": text,
                "source": pdf_path.name,
            }
        )
    return pages


def load_group_config(config_path: Path):
    if not config_path.exists():
        return {}, {}
    with open(config_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if "documents" in raw:
        doc_map = {doc["filename"]: doc for doc in raw.get("documents", [])}
        defaults = raw.get("defaults", {})
        return doc_map, defaults
    # Legacy format fallback.
    doc_map = {}
    for filename in raw.get("guidelines", []):
        doc_map[filename] = {"filename": filename, "group": "guidelines"}
    for filename in raw.get("cmr_imaging", []):
        doc_map[filename] = {"filename": filename, "group": "cmr_imaging"}
    return doc_map, {}


def infer_group_from_filename(filename: str, doc_map: dict) -> str:
    doc_meta = doc_map.get(filename)
    if doc_meta and doc_meta.get("group"):
        return doc_meta["group"]
    lowered = filename.lower()
    for label, keywords in GROUP_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return label
    return "guidelines"


def build_doc_context(doc_meta: dict, defaults: dict) -> str:
    group = doc_meta.get("group", "guidelines")
    base = defaults.get(group, {})
    doc_type = doc_meta.get("doc_type", base.get("doc_type", "clinical document"))
    content_type = doc_meta.get("content_type", base.get("content_type", "clinical guidance"))
    intended = doc_meta.get("intended_use", base.get("intended_use", "clinical decision support"))
    conditions = doc_meta.get("conditions", base.get("conditions", []))
    cond_text = ", ".join(conditions) if conditions else "cardiac conditions"
    return (
        f"Document type: {doc_type}. "
        f"Focus: {content_type}. "
        f"Conditions: {cond_text}. "
        f"Intended use: {intended}. "
        "Use this context to interpret the following passage."
    )


def collect_pages(pdf_dir: Path, doc_map: dict, defaults: dict):
    pages_by_group = defaultdict(list)
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        group = infer_group_from_filename(pdf_path.name, doc_map)
        doc_meta = doc_map.get(pdf_path.name, {"filename": pdf_path.name, "group": group})
        context = build_doc_context(doc_meta, defaults)
        pages = extract_text_from_pdf(pdf_path)
        for page in pages:
            page["doc_group"] = group
            page["doc_meta"] = doc_meta
            page["doc_context"] = context
            pages_by_group[group].append(page)
    return pages_by_group


def build_splitter(chunk_size: int, chunk_overlap: int):
    encoding = tiktoken.get_encoding("cl100k_base")

    def token_length(text: str) -> int:
        return len(encoding.encode(text))

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
        length_function=token_length,
    )


def has_clinical_verb(text: str) -> bool:
    verbs = [
        "recommend",
        "indicate",
        "diagnose",
        "suggest",
        "consider",
        "demonstrate",
        "define",
        "classify",
        "treat",
        "administer",
        "measure",
        "report",
        "perform",
        "evaluate",
    ]
    lowered = text.lower()
    return any(verb in lowered for verb in verbs)


def is_noise_chunk(text: str) -> bool:
    lowered = text.lower()
    if len(text) < 80:
        return True
    if re.match(r"^\s*(table|figure|supplementary|appendix)\b", lowered):
        return True
    if any(marker in lowered for marker in ["abbreviations", "abbreviation", "legend", "see table", "see figure"]):
        return True

    # Abbreviation list heuristic: many short uppercase tokens with semicolons/commas.
    tokens = re.findall(r"\b\w+\b", text)
    uppercase_tokens = [t for t in tokens if t.isupper() and 2 <= len(t) <= 6]
    if tokens:
        acronym_ratio = len(uppercase_tokens) / len(tokens)
        if acronym_ratio > 0.18 and text.count(";") >= 2:
            return True
        if acronym_ratio > 0.28 and text.count(",") >= 4:
            return True
        abbrev_pairs = re.findall(r"\b[A-Z]{2,6}\b\s*,\s*[a-zA-Z]", text)
        if len(abbrev_pairs) >= 4:
            return True

    # Bibliography/reference heuristic.
    if re.match(r"^\s*(\[\d+\]|\d{1,3}\.)\s+", text):
        return True
    if "et al." in lowered and re.search(r"\b(19|20)\d{2}\b", text):
        return True
    if re.search(r"\b(19|20)\d{2};\s*\d+\(\d+\)", text):
        return True
    if re.search(r"\b[A-Z]\.\s*[A-Z]\.\b", text) and re.search(r"\b(19|20)\d{2}\b", text):
        return True
    if "references" in lowered and len(text.split()) < 200:
        return True

    letters = [c for c in text if c.isalpha()]
    if letters:
        upper_ratio = sum(c.isupper() for c in letters) / len(letters)
        if upper_ratio > 0.45 and len(text.split()) < 140:
            return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        avg_len = sum(len(line) for line in lines) / len(lines)
        short_lines = sum(1 for line in lines if len(line) < 40)
        if avg_len < 45 and short_lines / len(lines) > 0.6:
            return True
    punct_ratio = sum(1 for c in text if c in ";:,") / max(1, len(text))
    if punct_ratio > 0.03 and len(text.split()) < 140:
        return True
    if not has_clinical_verb(text) and punct_ratio > 0.02 and len(text.split()) < 160:
        return True
    return False


def chunk_pages(pages, splitter):
    chunks = []
    dropped = 0
    for page in pages:
        split_texts = splitter.split_text(page["text"])
        for i, chunk_text in enumerate(split_texts):
            chunk_text = chunk_text.strip()
            if is_noise_chunk(chunk_text):
                dropped += 1
                continue
            doc_context = page.get("doc_context", "")
            embed_text = f"{doc_context}\n\n{chunk_text}" if doc_context else chunk_text
            chunks.append(
                {
                    "text": chunk_text,
                    "source": page["source"],
                    "page": page["page"],
                    "doc_group": page["doc_group"],
                    "doc_meta": page.get("doc_meta", {}),
                    "doc_context": doc_context,
                    "embed_text": embed_text,
                    "chunk_id": f"{page['source']}_p{page['page']}_c{i}",
                }
            )
    return chunks, dropped


def embed_chunks(texts, model_name: str, batch_size: int):
    model = SentenceTransformer(model_name, device="cpu")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(embeddings)
    return embeddings, model


def build_faiss_index(embeddings: np.ndarray):
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def assign_condition_tags(chunks, embeddings, model):
    anchor_texts = []
    anchor_labels = []
    for label, phrases in CONDITION_ANCHORS.items():
        for phrase in phrases:
            anchor_texts.append(phrase)
            anchor_labels.append(label)

    anchor_vectors = model.encode(anchor_texts, convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(anchor_vectors)

    centroids = {}
    for label in CONDITION_ANCHORS:
        label_vectors = anchor_vectors[[i for i, lab in enumerate(anchor_labels) if lab == label]]
        centroid = np.mean(label_vectors, axis=0, dtype=np.float32)
        faiss.normalize_L2(centroid.reshape(1, -1))
        centroids[label] = centroid

    for chunk, embedding in zip(chunks, embeddings):
        scores = {label: float(np.dot(embedding, centroid)) for label, centroid in centroids.items()}
        best_label, best_score = max(scores.items(), key=lambda item: item[1])
        tag = best_label if best_score >= 0.3 else "general"
        if tag == "general":
            conditions = chunk.get("doc_meta", {}).get("conditions", [])
            if chunk.get("doc_group") == "cmr_imaging":
                if "myocarditis" in conditions:
                    tag = "myocarditis"
                elif "cmr_mapping" in conditions:
                    tag = "cmr_mapping"
            elif chunk.get("doc_group") == "guidelines":
                if "heart_failure" in conditions:
                    tag = "heart_failure"
                elif "DCM" in conditions:
                    tag = "DCM"
        chunk["condition_tag"] = tag
    return chunks


def tokenize_for_bm25(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_index_for_group(label, pages, splitter, model_name: str, batch_size: int):
    chunks, dropped = chunk_pages(pages, splitter)
    if not chunks:
        return None, None, 0, dropped
    texts = [chunk["embed_text"] for chunk in chunks]
    embeddings, model = embed_chunks(texts, model_name, batch_size)
    tag_embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    faiss.normalize_L2(tag_embeddings)
    chunks = assign_condition_tags(chunks, tag_embeddings, model)
    index = build_faiss_index(embeddings)
    bm25_tokens = [tokenize_for_bm25(chunk["text"]) for chunk in chunks]
    return index, chunks, bm25_tokens, len(chunks), dropped


def main():
    parser = argparse.ArgumentParser(description="Parse, chunk, embed, and store guideline PDFs.")
    parser.add_argument("--pdf-dir", default="data/raw_pdfs", help="PDF input folder")
    parser.add_argument("--out-dir", default="data/vectorstore", help="Output folder for FAISS indexes")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="SentenceTransformer model name")
    parser.add_argument("--chunk-size", type=int, default=512, help="Chunk size in tokens")
    parser.add_argument("--chunk-overlap", type=int, default=100, help="Chunk overlap in tokens")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument("--group-config", default=DEFAULT_GROUP_CONFIG, help="Path to corpus group config JSON")
    parser.add_argument("--manifest-path", default=DEFAULT_MANIFEST_PATH, help="Path to write index manifest JSON")
    args = parser.parse_args()

    pdf_dir = Path(args.pdf_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    doc_map, defaults = load_group_config(Path(args.group_config))
    pages_by_group = collect_pages(pdf_dir, doc_map, defaults)
    total_pages = sum(len(pages) for pages in pages_by_group.values())
    print(f"Loaded {total_pages} pages from {pdf_dir}")

    if total_pages == 0:
        raise RuntimeError(f"No pages found. Check PDFs in {pdf_dir}")

    splitter = build_splitter(args.chunk_size, args.chunk_overlap)
    manifest = {"indexes": {}, "source_pdf_dir": str(pdf_dir)}
    drop_counts = {}

    for label, pages in pages_by_group.items():
        if not pages:
            continue
        index, chunks, bm25_tokens, chunk_count, dropped = build_index_for_group(
            label,
            pages,
            splitter,
            args.model,
            args.batch_size,
        )
        if index is None:
            print(f"No chunks produced for {label} (dropped {dropped}).")
            continue

        index_path = out_dir / f"{label}_index.faiss"
        metadata_path = out_dir / f"{label}_chunks.pkl"
        bm25_path = out_dir / f"{label}_bm25.pkl"
        faiss.write_index(index, str(index_path))
        with open(metadata_path, "wb") as f:
            pickle.dump(chunks, f)
        with open(bm25_path, "wb") as f:
            pickle.dump(bm25_tokens, f)

        manifest["indexes"][label] = {
            "index_path": str(index_path),
            "chunks_path": str(metadata_path),
            "bm25_path": str(bm25_path),
            "chunk_count": chunk_count,
            "dropped_chunks": dropped,
        }
        drop_counts[label] = dropped
        print(f"Saved {label} index with {chunk_count} chunks (dropped {dropped}).")

    if not manifest["indexes"]:
        raise RuntimeError("No indexes were created. Check group config and PDF content.")

    manifest_path = Path(args.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
