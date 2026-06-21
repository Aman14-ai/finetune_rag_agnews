
import time
import numpy as np
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification

from benchmark_utils import (
    set_seed,
    ensure_dirs,
    save_json,
    load_agnews_splits,
    compute_classification_metrics,
    compute_speed_metrics,
    reset_cuda_memory_stats,
    get_torch_gpu_memory_gb,
    NvmlPowerMonitor,
    build_result_dict,
    print_result_summary,
    RESULTS_DIR,
)


# ===============================================================
# CONFIG
# ===============================================================

SEED = 42
DATASET_NAME = "AG News"

METHOD = "Fine Tuned"
MODEL_FAMILY = "GPT2"

MODEL_PATH = "models_updated/gpt2_agnews_bs8_ep3_wd001_warmup500"

NUM_LABELS = 4
MAX_LENGTH = 128

BATCH_SIZE = 16
WARMUP_SAMPLES = 256


# ===============================================================
# MAIN
# ===============================================================

def main():
    set_seed(SEED)
    ensure_dirs()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 70)
    print("GPT2 Fine-tuned Benchmark")
    print("=" * 70)
    print("Device:", device)
    print("Model path:", MODEL_PATH)
    print("Batch size:", BATCH_SIZE)
    print("Max length:", MAX_LENGTH)

    # -----------------------------------------------------------
    # 1. Load AG News test split
    # -----------------------------------------------------------

    print("\nLoading AG News dataset...")

    _, _, test_texts, test_labels = load_agnews_splits()

    print("Test samples:", len(test_texts))
    print("Test label distribution:", np.bincount(test_labels, minlength=NUM_LABELS))

    # -----------------------------------------------------------
    # 2. Load fine-tuned GPT2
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
    # 3. Warmup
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

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    print("Warmup done.")

    # -----------------------------------------------------------
    # 4. Timed benchmark
    # -----------------------------------------------------------

    print("\nRunning fine-tuned GPT2 inference benchmark...")

    reset_cuda_memory_stats()

    monitor = NvmlPowerMonitor(gpu_index=0, interval_sec=0.05)
    monitor.start()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    all_preds = []
    all_probs = []

    with torch.no_grad():
        for start in range(0, len(test_texts), BATCH_SIZE):
            batch_texts = test_texts[start:start + BATCH_SIZE]

            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=MAX_LENGTH,
            ).to(device)

            logits = model(**inputs).logits

            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_probs.extend(probs)
            all_preds.extend(preds.tolist())

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed_sec = time.perf_counter() - start_time

    monitor.stop()

    all_preds = np.array(all_preds, dtype=np.int64)
    all_probs = np.array(all_probs, dtype=np.float64)

    # -----------------------------------------------------------
    # 5. Metrics
    # -----------------------------------------------------------

    metrics = compute_classification_metrics(test_labels, all_preds)
    speed = compute_speed_metrics(len(test_texts), elapsed_sec)
    energy = monitor.summarize()
    gpu_memory = get_torch_gpu_memory_gb()

    # -----------------------------------------------------------
    # 6. Save result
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
        embedding_model=None,
        k=None,
        alpha=None,
        beta=None,
        max_length=MAX_LENGTH,
        extra={
            "num_labels": NUM_LABELS,
            "retrieval_type": None,
            "pad_token": str(tokenizer.pad_token),
            "pad_token_id": int(model.config.pad_token_id),
            "note": "Fine-tuned GPT2 classifier only; no retrieval.",
        },
    )

    output_path = RESULTS_DIR / "gpt2_finetuned_benchmark.json"

    save_json(result, output_path)
    print_result_summary(result)

    print("\nGPT2 fine-tuned benchmark complete.")
    print("Saved:", output_path)
    print("=" * 70)


if __name__ == "__main__":
    main()
