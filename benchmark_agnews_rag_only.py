# ===============================================================
# AG NEWS RAG ONLY BENCHMARK
# Retrieval-only classifier:
#   no DistilBERT logits
#   no GPT2 logits
#   no fine-tuning
#
# This fills the "RAG Only" row for both:
#   - DistilBERT on AG News
#   - GPT2 on AG News
# ===============================================================

import time
import numpy as np
import torch
import faiss
from sentence_transformers import SentenceTransformer

from benchmark_utils import (
    set_seed,
    ensure_dirs,
    save_json,
    load_json,
    load_agnews_splits,
    compute_classification_metrics,
    compute_speed_metrics,
    reset_cuda_memory_stats,
    get_torch_gpu_memory_gb,
    NvmlPowerMonitor,
    distance_weighted_retrieval_prob,
    build_result_dict,
    print_result_summary,
    RESULTS_DIR,
    FAISS_INDEX_PATH,
    FAISS_LABELS_PATH,
    FAISS_META_PATH,
)


# ===============================================================
# CONFIG
# ===============================================================

SEED = 42
DATASET_NAME = "AG News"

METHOD = "RAG Only"

# Same embedding model used while building FAISS index.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 256
K = 10
NUM_LABELS = 4

# Warmup avoids measuring first-call CUDA/model setup overhead.
WARMUP_SAMPLES = 512


# ===============================================================
# MAIN
# ===============================================================

def main():
    set_seed(SEED)
    ensure_dirs()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 70)
    print("AG News RAG Only Benchmark")
    print("=" * 70)
    print("Device:", device)
    print("Embedding model:", EMBEDDING_MODEL)
    print("Batch size:", BATCH_SIZE)
    print("K:", K)

    # -----------------------------------------------------------
    # 1. Load AG News test split
    # -----------------------------------------------------------

    print("\nLoading AG News dataset...")

    _, _, test_texts, test_labels = load_agnews_splits()

    print("Test samples:", len(test_texts))
    print("Test label distribution:", np.bincount(test_labels, minlength=NUM_LABELS))

    # -----------------------------------------------------------
    # 2. Load FAISS index and labels
    # -----------------------------------------------------------

    print("\nLoading FAISS index...")

    index = faiss.read_index(str(FAISS_INDEX_PATH))
    train_labels = np.load(FAISS_LABELS_PATH)

    metadata = load_json(FAISS_META_PATH)
    normalize_embeddings = bool(metadata.get("normalize_embeddings", True))

    print("FAISS index size:", index.ntotal)
    print("Train labels:", train_labels.shape)
    print("Normalize embeddings:", normalize_embeddings)

    # -----------------------------------------------------------
    # 3. Load embedding model
    # -----------------------------------------------------------

    print("\nLoading SentenceTransformer...")

    embed_model = SentenceTransformer(EMBEDDING_MODEL, device=device)

    # -----------------------------------------------------------
    # 4. Warmup
    # -----------------------------------------------------------

    print("\nWarming up...")

    warmup_texts = test_texts[:WARMUP_SAMPLES]

    warmup_embeddings = embed_model.encode(
        warmup_texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=False,
    )

    warmup_embeddings = np.ascontiguousarray(warmup_embeddings.astype("float32"))
    index.search(warmup_embeddings, K)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    print("Warmup done.")

    # -----------------------------------------------------------
    # 5. Timed benchmark with NVML energy monitor
    # -----------------------------------------------------------

    print("\nRunning RAG-only inference benchmark...")

    reset_cuda_memory_stats()

    monitor = NvmlPowerMonitor(gpu_index=0, interval_sec=0.05)
    monitor.start()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    all_preds = []
    all_probs = []

    for start in range(0, len(test_texts), BATCH_SIZE):
        batch_texts = test_texts[start:start + BATCH_SIZE]

        batch_embeddings = embed_model.encode(
            batch_texts,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=False,
        )

        batch_embeddings = np.ascontiguousarray(batch_embeddings.astype("float32"))

        distances, indices = index.search(batch_embeddings, K)

        for row_distances, row_indices in zip(distances, indices):
            retrieved_labels = train_labels[row_indices]

            retrieval_prob = distance_weighted_retrieval_prob(
                row_distances,
                retrieved_labels,
                num_labels=NUM_LABELS,
            )

            pred = int(np.argmax(retrieval_prob))

            all_preds.append(pred)
            all_probs.append(retrieval_prob)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed_sec = time.perf_counter() - start_time

    monitor.stop()

    all_preds = np.array(all_preds, dtype=np.int64)
    all_probs = np.array(all_probs, dtype=np.float64)

    # -----------------------------------------------------------
    # 6. Metrics
    # -----------------------------------------------------------

    metrics = compute_classification_metrics(test_labels, all_preds)
    speed = compute_speed_metrics(len(test_texts), elapsed_sec)
    energy = monitor.summarize()
    gpu_memory = get_torch_gpu_memory_gb()

    # -----------------------------------------------------------
    # 7. Save result
    # -----------------------------------------------------------

    common_extra = {
        "num_labels": NUM_LABELS,
        "retrieval_type": "distance_weighted",
        "faiss_index_path": str(FAISS_INDEX_PATH),
        "faiss_index_size": int(index.ntotal),
    }

    # Same RAG-only result can be used in both sections of your table.
    distilbert_result = build_result_dict(
        method=METHOD,
        model_family="DistilBERT",
        dataset=DATASET_NAME,
        num_eval_samples=len(test_texts),
        metrics=metrics,
        speed=speed,
        energy=energy,
        gpu_memory=gpu_memory,
        batch_size=BATCH_SIZE,
        model_path_or_name=None,
        embedding_model=EMBEDDING_MODEL,
        k=K,
        alpha=None,
        beta=None,
        max_length=None,
        extra=common_extra,
    )

    gpt2_result = build_result_dict(
        method=METHOD,
        model_family="GPT2",
        dataset=DATASET_NAME,
        num_eval_samples=len(test_texts),
        metrics=metrics,
        speed=speed,
        energy=energy,
        gpu_memory=gpu_memory,
        batch_size=BATCH_SIZE,
        model_path_or_name=None,
        embedding_model=EMBEDDING_MODEL,
        k=K,
        alpha=None,
        beta=None,
        max_length=None,
        extra=common_extra,
    )

    distilbert_path = RESULTS_DIR / "distilbert_rag_only_benchmark.json"
    gpt2_path = RESULTS_DIR / "gpt2_rag_only_benchmark.json"

    save_json(distilbert_result, distilbert_path)
    save_json(gpt2_result, gpt2_path)

    print_result_summary(distilbert_result)

    print("\nRAG-only benchmark complete.")
    print("Saved both:")
    print(" -", distilbert_path)
    print(" -", gpt2_path)
    print("=" * 70)


if __name__ == "__main__":
    main()
