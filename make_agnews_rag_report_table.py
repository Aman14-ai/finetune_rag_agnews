# ===============================================================
# MAKE FINAL AG NEWS RAG REPORT TABLE
#
# Reads all benchmark JSON files from results/
# and creates:
#   results/agnews_rag_report_table.csv
#   results/agnews_rag_report_table.xlsx
#
# Table format:
#   DistilBERT on AG News
#   GPT2 on AG News
# ===============================================================

import json
from pathlib import Path

import pandas as pd


RESULTS_DIR = Path("results")

FILES = {
    "DistilBERT": {
        "Pre-trained + RAG": RESULTS_DIR / "distilbert_pretrained_rag_benchmark.json",
        "RAG Only": RESULTS_DIR / "distilbert_rag_only_benchmark.json",
        "Fine Tuned": RESULTS_DIR / "distilbert_finetuned_benchmark.json",
        "Hybrid (FT + RAG)": RESULTS_DIR / "distilbert_hybrid_ft_rag_benchmark.json",
    },
    "GPT2": {
        "Pre-trained + RAG": RESULTS_DIR / "gpt2_pretrained_rag_benchmark.json",
        "RAG Only": RESULTS_DIR / "gpt2_rag_only_benchmark.json",
        "Fine Tuned": RESULTS_DIR / "gpt2_finetuned_benchmark.json",
        "Hybrid (FT + RAG)": RESULTS_DIR / "gpt2_hybrid_ft_rag_benchmark.json",
    },
}


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")

    with open(path, "r") as f:
        return json.load(f)


def percent(x):
    if x is None:
        return None
    return x * 100.0


def rounded(x, digits=4):
    if x is None:
        return None
    return round(float(x), digits)


def row_from_result(method_name, result):
    """
    We use peak_nvml_memory_used_gb as GPU Memory because it reflects
    overall GPU memory used more realistically than only PyTorch allocation.
    """
    gpu_memory = result.get("peak_nvml_memory_used_gb")

    if gpu_memory is None:
        gpu_memory = result.get("gpu_memory_allocated_gb")

    return {
        "Methods": method_name,
        "Accuracy": rounded(percent(result.get("accuracy"))),
        "GPU Memory": rounded(gpu_memory),
        "Latency": rounded(result.get("latency_ms_per_sample")),
        "Precision": rounded(percent(result.get("precision_weighted"))),
        "Recall": rounded(percent(result.get("recall_weighted"))),
        "F1 Score": rounded(percent(result.get("f1_weighted"))),
        "Throughput": rounded(result.get("throughput_samples_per_sec")),
        "Energy": rounded(result.get("energy_joules")),
    }


def build_section(model_family):
    rows = []

    for method_name, file_path in FILES[model_family].items():
        result = load_json(file_path)
        rows.append(row_from_result(method_name, result))

    return pd.DataFrame(rows)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    distilbert_df = build_section("DistilBERT")
    gpt2_df = build_section("GPT2")

    print("\nDistilBERT on AG News")
    print(distilbert_df.to_string(index=False))

    print("\nGPT2 on AG News")
    print(gpt2_df.to_string(index=False))

    # -----------------------------------------------------------
    # Save combined CSV
    # -----------------------------------------------------------

    distilbert_csv = distilbert_df.copy()
    distilbert_csv.insert(0, "Model", "DistilBERT on AG News")

    gpt2_csv = gpt2_df.copy()
    gpt2_csv.insert(0, "Model", "GPT2 on AG News")

    combined_df = pd.concat([distilbert_csv, gpt2_csv], ignore_index=True)

    csv_path = RESULTS_DIR / "agnews_rag_report_table.csv"
    combined_df.to_csv(csv_path, index=False)

    # -----------------------------------------------------------
    # Save Excel with two sheets
    # -----------------------------------------------------------

    xlsx_path = RESULTS_DIR / "agnews_rag_report_table.xlsx"

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        distilbert_df.to_excel(writer, sheet_name="DistilBERT on AG News", index=False)
        gpt2_df.to_excel(writer, sheet_name="GPT2 on AG News", index=False)

    print("\nSaved:")
    print("CSV :", csv_path)
    print("XLSX:", xlsx_path)


if __name__ == "__main__":
    main()
