import argparse
import csv
import glob
import json
import os
import yaml
import torch

from src.train import build_dataloaders, build_model, evaluate
from src.integrity import ComputationalIntegrityChecker

MODEL_LABELS = {
    "mmt": "Multi-Modal Transformer (MMT)",
    "asym_lgmm": "Unidirectional LGMM (Asymmetric)",
    "bi_lgmm": "Bidirectional LGMM (Ours)",
}

def load_from_receipts(experiments_dir: str) -> dict:
    latest = {}
    for fp in glob.glob(os.path.join(experiments_dir, "*.json")):
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        meta = data.get("receipt_metadata", {})
        m_type = meta.get("model_type")
        ts = meta.get("timestamp_utc", "")
        if m_type in MODEL_LABELS:
            if m_type not in latest or ts > latest[m_type]["receipt_metadata"]["timestamp_utc"]:
                latest[m_type] = data
    return latest


def main():
    parser = argparse.ArgumentParser(
        description="Export A2T and T2A retrieval results for MMT, Unidirectional, and Bidirectional models to CSV."
    )
    parser.add_argument("--config", type=str, default="configs/cpu_train.yaml", help="Config file used for checkpoints/data.")
    parser.add_argument("--experiments_dir", type=str, default="experiments", help="Directory containing JSON receipts.")
    parser.add_argument("--output_csv", type=str, default="analysis/model_comparison.csv", help="Output CSV path.")
    parser.add_argument(
        "--recompute_checkpoints",
        action="store_true",
        help="Re-evaluate saved best_model.pt checkpoints directly instead of reading JSON receipts.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["device"])
    checker = ComputationalIntegrityChecker(norm_tol=cfg["integrity"]["norm_tol"], strict=True)
    receipts = load_from_receipts(args.experiments_dir) if os.path.exists(args.experiments_dir) else {}

    _, _, test_loader = build_dataloaders(cfg) if args.recompute_checkpoints else (None, None, None)

    rows = []
    for m_key in ["mmt", "asym_lgmm", "bi_lgmm"]:
        metrics = None
        wall_min = None
        peak_rss_mb = None

        if args.recompute_checkpoints:
            ckpt_path = os.path.join(cfg["training"]["save_dir"], m_key, "best_model.pt")
            if os.path.exists(ckpt_path):
                cfg["model"]["type"] = m_key
                model = build_model(cfg, checker).to(device)
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
                metrics = evaluate(model, test_loader, device)

        if metrics is None and m_key in receipts:
            r = receipts[m_key]
            metrics = r["test_retrieval_metrics"]
            wall_min = r["wall_time"]["total_wall_time_min"]
            peak_rss_mb = r["memory_consumption"]["peak_rss_mb"]

        if metrics is None:
            print(f"[WARNING] No receipt or checkpoint found for '{m_key}'. Skipping.")
            continue

        mean_r1 = 0.5 * (metrics["T2A_R@1"] + metrics["A2T_R@1"])
        rows.append({
            "Model_Key": m_key,
            "Model_Name": MODEL_LABELS[m_key],
            "T2A_R@1": round(metrics["T2A_R@1"], 2),
            "T2A_R@5": round(metrics["T2A_R@5"], 2),
            "T2A_R@10": round(metrics["T2A_R@10"], 2),
            "A2T_R@1": round(metrics["A2T_R@1"], 2),
            "A2T_R@5": round(metrics["A2T_R@5"], 2),
            "A2T_R@10": round(metrics["A2T_R@10"], 2),
            "Mean_R@1": round(mean_r1, 2),
            "Wall_Time_Min": round(wall_min, 2) if wall_min is not None else "N/A",
            "Peak_RSS_MB": round(peak_rss_mb, 2) if peak_rss_mb is not None else "N/A",
        })

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    fieldnames = [
        "Model_Key", "Model_Name",
        "T2A_R@1", "T2A_R@5", "T2A_R@10",
        "A2T_R@1", "A2T_R@5", "A2T_R@10",
        "Mean_R@1", "Wall_Time_Min", "Peak_RSS_MB",
    ]
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved model comparison results to {args.output_csv}")


if __name__ == "__main__":
    main()