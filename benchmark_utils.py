import json
import time
import math
import random
import threading
import statistics
from pathlib import Path

import numpy as np
import torch

from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ===============================================================
# GLOBAL PATHS
# ===============================================================

RESULTS_DIR = Path("results")
DATA_DIR = Path("data")

FAISS_DIR = DATA_DIR / "faiss_agnews_index"
FAISS_INDEX_PATH = FAISS_DIR / "index.faiss"
FAISS_LABELS_PATH = FAISS_DIR / "train_labels.npy"
FAISS_TEXTS_PATH = FAISS_DIR / "train_texts.jsonl"
FAISS_META_PATH = FAISS_DIR / "metadata.json"


# ===============================================================
# REPRODUCIBILITY
# ===============================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ===============================================================
# DIRECTORY / JSON HELPERS
# ===============================================================

def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FAISS_DIR.mkdir(parents=True, exist_ok=True)


def save_json(data: dict, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Saved: {path}")


def load_json(path):
    path = Path(path)

    with open(path, "r") as f:
        return json.load(f)


# ===============================================================
# DEVICE HELPERS
# ===============================================================

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def reset_cuda_memory_stats():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_torch_gpu_memory_gb():
    """
    Returns peak allocated and peak reserved memory from PyTorch.
    These are PyTorch-level memory stats, not total GPU memory.
    """
    if not torch.cuda.is_available():
        return {
            "gpu_memory_allocated_gb": None,
            "gpu_memory_reserved_gb": None,
        }

    allocated = torch.cuda.max_memory_allocated() / 1024**3
    reserved = torch.cuda.max_memory_reserved() / 1024**3

    return {
        "gpu_memory_allocated_gb": allocated,
        "gpu_memory_reserved_gb": reserved,
    }


# ===============================================================
# NVML POWER / ENERGY MONITOR
# ===============================================================

class NvmlPowerMonitor:
    def __init__(self, gpu_index=0, interval_sec=0.05):
        self.gpu_index = gpu_index
        self.interval_sec = interval_sec
        self.samples = []
        self._stop_event = threading.Event()
        self._thread = None
        self._handle = None
        self.available = False
        self.error = None
        self.pynvml = None

    def start(self):
        try:
            import pynvml
            self.pynvml = pynvml

            self.pynvml.nvmlInit()
            self._handle = self.pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self.available = True

        except Exception as exc:
            self.error = repr(exc)
            self.available = False
            return

        self.samples = []
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def _sample_loop(self):
        while not self._stop_event.is_set():
            try:
                now = time.perf_counter()

                power_w = self.pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0

                mem = self.pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                used_mem_gb = mem.used / 1024**3

                self.samples.append((now, power_w, used_mem_gb))

            except Exception as exc:
                self.error = repr(exc)
                break

            time.sleep(self.interval_sec)

    def stop(self):
        if self.available:
            self._stop_event.set()

            if self._thread is not None:
                self._thread.join(timeout=2.0)

            try:
                self.pynvml.nvmlShutdown()
            except Exception:
                pass

    def summarize(self):
        if not self.samples:
            return {
                "nvml_available": self.available,
                "nvml_error": self.error,
                "energy_joules": None,
                "avg_power_watts": None,
                "min_power_watts": None,
                "max_power_watts": None,
                "peak_nvml_memory_used_gb": None,
                "num_power_samples": 0,
            }

        energy_joules = 0.0

        for i in range(1, len(self.samples)):
            t0, p0, _ = self.samples[i - 1]
            t1, p1, _ = self.samples[i]

            dt = t1 - t0
            avg_p = (p0 + p1) / 2.0

            energy_joules += avg_p * dt

        powers = [p for _, p, _ in self.samples]
        memories = [m for _, _, m in self.samples]

        return {
            "nvml_available": self.available,
            "nvml_error": self.error,
            "energy_joules": energy_joules,
            "avg_power_watts": statistics.mean(powers),
            "min_power_watts": min(powers),
            "max_power_watts": max(powers),
            "peak_nvml_memory_used_gb": max(memories),
            "num_power_samples": len(self.samples),
        }


# ===============================================================
# AG NEWS DATA HELPERS
# ===============================================================

def get_agnews_text_and_label(example):
    """
    Hugging Face AG News usually has:
        text
        label

    This helper keeps the rest of the code clean.
    """
    return example["text"], int(example["label"])


def load_agnews_splits():
    """
    Loads AG News from Hugging Face.

    Returns:
        train_texts, train_labels, test_texts, test_labels
    """
    dataset = load_dataset("fancyzhx/ag_news")

    train_texts = []
    train_labels = []

    test_texts = []
    test_labels = []

    for ex in dataset["train"]:
        text, label = get_agnews_text_and_label(ex)
        train_texts.append(text)
        train_labels.append(label)

    for ex in dataset["test"]:
        text, label = get_agnews_text_and_label(ex)
        test_texts.append(text)
        test_labels.append(label)

    return (
        train_texts,
        np.array(train_labels, dtype=np.int64),
        test_texts,
        np.array(test_labels, dtype=np.int64),
    )


# ===============================================================
# METRIC HELPERS
# ===============================================================

def compute_classification_metrics(y_true, y_pred):
    """
    AG News is a 4-class classification task.
    We use weighted precision/recall/F1.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


def compute_speed_metrics(num_samples, elapsed_sec):
    latency_ms = (elapsed_sec / num_samples) * 1000.0
    throughput = num_samples / elapsed_sec

    return {
        "latency_ms_per_sample": float(latency_ms),
        "throughput_samples_per_sec": float(throughput),
        "elapsed_sec": float(elapsed_sec),
    }


# ===============================================================
# RETRIEVAL PROBABILITY HELPERS
# ===============================================================

def distance_weighted_retrieval_prob(distances, retrieved_labels, num_labels=4):
    """
    Converts FAISS distances + retrieved labels into class probabilities.

    distances:
        shape: (K,)

    retrieved_labels:
        shape: (K,)

    Returns:
        retrieval_prob:
            shape: (num_labels,)
    """
    distances = np.asarray(distances, dtype=np.float64)
    retrieved_labels = np.asarray(retrieved_labels, dtype=np.int64)

    weights = np.exp(-distances)

    retrieval_prob = np.zeros(num_labels, dtype=np.float64)

    for w, label in zip(weights, retrieved_labels):
        retrieval_prob[label] += w

    total = retrieval_prob.sum()

    if total <= 0 or not np.isfinite(total):
        retrieval_prob = np.ones(num_labels, dtype=np.float64) / num_labels
    else:
        retrieval_prob = retrieval_prob / total

    return retrieval_prob


def topk_vote_retrieval_prob(retrieved_labels, num_labels=4):
    """
    Simple top-K voting probability.
    Each retrieved neighbor gets equal vote.
    """
    retrieved_labels = np.asarray(retrieved_labels, dtype=np.int64)

    votes = np.bincount(retrieved_labels, minlength=num_labels).astype(np.float64)

    total = votes.sum()

    if total <= 0:
        return np.ones(num_labels, dtype=np.float64) / num_labels

    return votes / total


# ===============================================================
# BATCHING HELPERS
# ===============================================================

def batched(iterable, batch_size):
    """
    Simple batching generator.
    """
    for start in range(0, len(iterable), batch_size):
        yield start, iterable[start:start + batch_size]


# ===============================================================
# RESULT FORMATTER
# ===============================================================

def build_result_dict(
    *,
    method,
    model_family,
    dataset,
    num_eval_samples,
    metrics,
    speed,
    energy,
    gpu_memory,
    batch_size,
    model_path_or_name=None,
    embedding_model=None,
    k=None,
    alpha=None,
    beta=None,
    max_length=None,
    extra=None,
):
    result = {
        "method": method,
        "model_family": model_family,
        "dataset": dataset,
        "num_eval_samples": int(num_eval_samples),

        "accuracy": metrics.get("accuracy"),
        "precision_weighted": metrics.get("precision_weighted"),
        "recall_weighted": metrics.get("recall_weighted"),
        "f1_weighted": metrics.get("f1_weighted"),

        "latency_ms_per_sample": speed.get("latency_ms_per_sample"),
        "throughput_samples_per_sec": speed.get("throughput_samples_per_sec"),
        "elapsed_sec": speed.get("elapsed_sec"),

        "energy_joules": energy.get("energy_joules"),
        "avg_power_watts": energy.get("avg_power_watts"),
        "min_power_watts": energy.get("min_power_watts"),
        "max_power_watts": energy.get("max_power_watts"),
        "peak_nvml_memory_used_gb": energy.get("peak_nvml_memory_used_gb"),
        "num_power_samples": energy.get("num_power_samples"),
        "nvml_available": energy.get("nvml_available"),
        "nvml_error": energy.get("nvml_error"),

        "gpu_memory_allocated_gb": gpu_memory.get("gpu_memory_allocated_gb"),
        "gpu_memory_reserved_gb": gpu_memory.get("gpu_memory_reserved_gb"),

        "batch_size": batch_size,
        "model_path_or_name": model_path_or_name,
        "embedding_model": embedding_model,
        "k": k,
        "alpha": alpha,
        "beta": beta,
        "max_length": max_length,
    }

    if extra:
        result.update(extra)

    return result


# ===============================================================
# PRINT SUMMARY
# ===============================================================

def print_result_summary(result):
    print("\n" + "=" * 70)
    print(f"{result['model_family']} | {result['method']}")
    print("=" * 70)

    print(f"Accuracy      : {result['accuracy']}")
    print(f"Precision     : {result['precision_weighted']}")
    print(f"Recall        : {result['recall_weighted']}")
    print(f"F1 Score      : {result['f1_weighted']}")
    print(f"Latency       : {result['latency_ms_per_sample']} ms/sample")
    print(f"Throughput    : {result['throughput_samples_per_sec']} samples/sec")
    print(f"Energy        : {result['energy_joules']} joules")
    print(f"GPU Allocated : {result['gpu_memory_allocated_gb']} GB")
    print(f"GPU Reserved  : {result['gpu_memory_reserved_gb']} GB")
    print(f"NVML Peak Mem : {result['peak_nvml_memory_used_gb']} GB")
    print("=" * 70)


if __name__ == "__main__":
    print(get_device());