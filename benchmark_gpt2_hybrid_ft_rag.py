# ===============================================================
# GPT2 HYBRID FT + RAG BENCHMARK ON AG NEWS
#
# This fills:
#   GPT2 on AG News -> Hybrid (FT + RAG)
#
# This benchmark uses:
#   fine-tuned GPT2 classifier probability
#   +
#   FAISS distance-weighted retrieval probability
#
# Final:
#   final_prob = alpha * transformer_prob + beta * retrieval_prob
#
# GPT2 has no native pad token, so we set:
#   tokenizer.pad_token = tokenizer.eos_token
#   model.config.pad_token_id = tokenizer.pad_token_id
# ===============================================================

import time
import numpy as np
import torch
import faiss

from transformers import AutoTokenizer, AutoModelForSequenceClassification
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

METHOD = "Hybrid (FT + RAG)"
MODEL_FAMILY = "GPT2"

MODEL_PATH = "models_updated/gpt2_agnews_bs8_ep3_wd001_warmup500"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

NUM_LABELS = 4
MAX_LENGTH = 128

BATCH_SIZE = 16
EMBED_BATCH_SIZE = 256

K = 10
ALPHA = 0.65
BETA = 0.35

WARMUP_SAMPLES = 256


# ===============================================================
# MAIN
# ===============================================================

def main():
    set_seed(SEED)
    ensure_dirs()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 70)
    print("GPT2 Hybrid FT + RAG Benchmark")
    print("=" * 70)
    print("Device:", device)
    print("Model path:", MODEL_PATH)
    print("Embedding model:", EMBEDDING_MODEL)
    print("Batch size:", BATCH_SIZE)
    print("K:", K)
    print("Alpha:", ALPHA)
    print("Beta:", BETA)

    # -----------------------------------------------------------
    # 1. Load AG News test split
    # -----------------------------------------------------------

    print("\nLoading AG News dataset...")

    _, _, test_texts, test_labels = load_agnews_splits()

    print("Test samples:", len(test_texts))
    print("Test label distribution:", np.bincount(test_labels, minlength=NUM_LABELS))

    # -----------------------------------------------------------
    # 2. Load FAISS index and train labels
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
    # 3. Load fine-tuned GPT2
    # -----------------------------------------------------------

    print("\nLoading fine-tuned GPT2...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH,
        num_labels=NUM_LABELS,
    ).to(device)

    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    # -----------------------------------------------------------
    # 4. Load embedding model
    # -----------------------------------------------------------

    print("\nLoading SentenceTransformer...")

    embed_model = SentenceTransformer(EMBEDDING_MODEL, device=device)

    # -----------------------------------------------------------
    # 5. Warmup
    # -----------------------------------------------------------

    print("\nWarming up...")

    warmup_texts = test_texts[:WARMUP_SAMPLES]

    with torch.no_grad():
        for start in range(0, len(warmup_texts), BATCH_SIZE):
            batch_texts = warmup_texts[start:start + BATCH_SIZE]

            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=MAX_LENGTH,
            ).to(device)

            _ = model(**inputs).logits

    warmup_embeddings = embed_model.encode(
        warmup_texts,
        batch_size=EMBED_BATCH_SIZE,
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
    # 6. Timed benchmark
    # -----------------------------------------------------------

    print("\nRunning GPT2 Hybrid FT + RAG inference benchmark...")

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

        # -----------------------------
        # A. Fine-tuned GPT2 probabilities
        # -----------------------------
        with torch.no_grad():
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=MAX_LENGTH,
            ).to(device)

            logits = model(**inputs).logits
            transformer_probs = torch.softmax(logits, dim=1).detach().cpu().numpy()

        # -----------------------------
        # B. Retrieval probabilities
        # -----------------------------
        batch_embeddings = embed_model.encode(
            batch_texts,
            batch_size=EMBED_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=False,
        )

        batch_embeddings = np.ascontiguousarray(batch_embeddings.astype("float32"))

        distances, indices = index.search(batch_embeddings, K)

        # -----------------------------
        # C. Fusion
        # -----------------------------
        for i in range(len(batch_texts)):
            retrieved_labels = train_labels[indices[i]]

            retrieval_prob = distance_weighted_retrieval_prob(
                distances[i],
                retrieved_labels,
                num_labels=NUM_LABELS,
            )

            final_prob = ALPHA * transformer_probs[i] + BETA * retrieval_prob
            final_prob = final_prob / final_prob.sum()

            pred = int(np.argmax(final_prob))

            all_preds.append(pred)
            all_probs.append(final_prob)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed_sec = time.perf_counter() - start_time

    monitor.stop()

    all_preds = np.array(all_preds, dtype=np.int64)
    all_probs = np.array(all_probs, dtype=np.float64)

    # -----------------------------------------------------------
    # 7. Metrics
    # -----------------------------------------------------------

    metrics = compute_classification_metrics(test_labels, all_preds)
    speed = compute_speed_metrics(len(test_texts), elapsed_sec)
    energy = monitor.summarize()
    gpu_memory = get_torch_gpu_memory_gb()

    # -----------------------------------------------------------
    # 8. Save result
    # -----------------------------------------------------------

    result = build_result_dict(
        method=METHOD,
        model_family=MODEL_FAMILY,
        dataset=DATASET_NAME,
        num_eval_samples=len(test_texts),
        metrics=metrics,
        speed=speed,
        energy=energy,
        gpu_memory=gpu_memory,
        batch_size=BATCH_SIZE,
        model_path_or_name=MODEL_PATH,
        embedding_model=EMBEDDING_MODEL,
        k=K,
        alpha=ALPHA,
        beta=BETA,
        max_length=MAX_LENGTH,
        extra={
            "num_labels": NUM_LABELS,
            "retrieval_type": "distance_weighted",
            "faiss_index_path": str(FAISS_INDEX_PATH),
            "faiss_index_size": int(index.ntotal),
            "pad_token": str(tokenizer.pad_token),
            "pad_token_id": int(model.config.pad_token_id),
            "note": "Fine-tuned GPT2 probability fused with FAISS distance-weighted retrieval probability.",
        },
    )

    output_path = RESULTS_DIR / "gpt2_hybrid_ft_rag_benchmark.json"

    save_json(result, output_path)
    print_result_summary(result)

    print("\nGPT2 Hybrid FT + RAG benchmark complete.")
    print("Saved:", output_path)
    print("=" * 70)


if __name__ == "__main__":
    main()
