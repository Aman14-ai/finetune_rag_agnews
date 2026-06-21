
import json
import time
from pathlib import Path

import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer

from benchmark_utils import (
    set_seed,
    ensure_dirs,
    save_json,
    load_agnews_splits,
    FAISS_DIR,
    FAISS_INDEX_PATH,
    FAISS_LABELS_PATH,
    FAISS_TEXTS_PATH,
    FAISS_META_PATH,
)


# ===============================================================
# CONFIG
# ===============================================================

SEED = 42

# Fast and suitable for RTX 3060.
# Embedding dimension = 384.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Increase if GPU memory is fine.
# 256 should be okay on RTX 3060 for MiniLM.
ENCODE_BATCH_SIZE = 256

NORMALIZE_EMBEDDINGS = True


# ===============================================================
# MAIN
# ===============================================================

def main():
    set_seed(SEED)
    ensure_dirs()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 70)
    print("Building AG News FAISS Index")
    print("=" * 70)
    print("Device:", device)
    print("Embedding model:", EMBEDDING_MODEL)
    print("Encode batch size:", ENCODE_BATCH_SIZE)
    print("Normalize embeddings:", NORMALIZE_EMBEDDINGS)

    # -----------------------------------------------------------
    # 1. Load AG News
    # -----------------------------------------------------------

    print("\nLoading AG News dataset...")

    train_texts, train_labels, test_texts, test_labels = load_agnews_splits()

    print("Train samples:", len(train_texts))
    print("Test samples :", len(test_texts))
    print("Train label distribution:", np.bincount(train_labels, minlength=4))
    print("Test label distribution :", np.bincount(test_labels, minlength=4))

    # -----------------------------------------------------------
    # 2. Save train texts and labels
    # -----------------------------------------------------------

    print("\nSaving train texts and labels...")

    FAISS_DIR.mkdir(parents=True, exist_ok=True)

    np.save(FAISS_LABELS_PATH, train_labels)

    with open(FAISS_TEXTS_PATH, "w", encoding="utf-8") as f:
        for i, (text, label) in enumerate(zip(train_texts, train_labels)):
            row = {
                "id": i,
                "text": text,
                "label": int(label),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("Saved labels:", FAISS_LABELS_PATH)
    print("Saved train texts:", FAISS_TEXTS_PATH)

    # -----------------------------------------------------------
    # 3. Load embedding model
    # -----------------------------------------------------------

    print("\nLoading SentenceTransformer...")

    embed_model = SentenceTransformer(EMBEDDING_MODEL, device=device)

    # -----------------------------------------------------------
    # 4. Encode training texts
    # -----------------------------------------------------------

    print("\nEncoding training texts...")
    start = time.perf_counter()

    train_embeddings = embed_model.encode(
        train_texts,
        batch_size=ENCODE_BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
        show_progress_bar=True,
    )

    encode_sec = time.perf_counter() - start

    train_embeddings = np.ascontiguousarray(train_embeddings.astype("float32"))

    print("\nEmbedding shape:", train_embeddings.shape)
    print("Embedding dtype :", train_embeddings.dtype)
    print("Encoding time   :", round(encode_sec, 2), "sec")

    # -----------------------------------------------------------
    # 5. Build FAISS index
    # -----------------------------------------------------------

    dimension = train_embeddings.shape[1]

    print("\nBuilding FAISS IndexFlatL2...")
    index = faiss.IndexFlatL2(dimension)
    index.add(train_embeddings)

    print("FAISS index size:", index.ntotal)

    # -----------------------------------------------------------
    # 6. Save FAISS index
    # -----------------------------------------------------------

    faiss.write_index(index, str(FAISS_INDEX_PATH))

    print("Saved FAISS index:", FAISS_INDEX_PATH)

    # -----------------------------------------------------------
    # 7. Save metadata
    # -----------------------------------------------------------

    metadata = {
        "dataset": "AG News",
        "train_samples": len(train_texts),
        "test_samples": len(test_texts),
        "num_labels": 4,
        "label_names": {
            "0": "World",
            "1": "Sports",
            "2": "Business",
            "3": "Sci/Tech",
        },
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": int(dimension),
        "normalize_embeddings": NORMALIZE_EMBEDDINGS,
        "faiss_index_type": "IndexFlatL2",
        "encode_batch_size": ENCODE_BATCH_SIZE,
        "encode_time_sec": encode_sec,
        "index_path": str(FAISS_INDEX_PATH),
        "labels_path": str(FAISS_LABELS_PATH),
        "texts_path": str(FAISS_TEXTS_PATH),
    }

    save_json(metadata, FAISS_META_PATH)

    print("\nDone.")
    print("=" * 70)


if __name__ == "__main__":
    main()
