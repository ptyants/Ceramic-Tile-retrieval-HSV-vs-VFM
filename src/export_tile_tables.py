"""Export reproducible CSV tables (Train HSV calibration, Test compareHist, Normal vs Hard 50Q) matching ResearchTieuLuanGachMen.docx."""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.datasets import load_and_prepare_dataset
from src.features import build_base_extractors, extract_records_multi
from src.metrics import evaluate_ranking_matrix
from src.retrieval import FusionModel, ScoreNormParams, compute_similarity_matrix, evaluate_methods_on_queries


def export_tile_tables(config_path: Path = ROOT / "configs/experiment_config.yaml") -> None:
    cfg = load_config(config_path)
    out_dir = Path(cfg.raw["paths"]["output_dir"]) / cfg.run_mode
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "experiment_report.json"
    rob_csv = out_dir / "robustness_results.csv"

    with report_path.open("r", encoding="utf-8") as f:
        rep = json.load(f)
    rob_df = pd.read_csv(rob_csv)

    # 1. Table 8: Train HSV Calibration CSV
    cal_rows: list[dict[str, Any]] = []
    for tc in rep["train_calibrations"]:
        bmap = {tuple(b["bins"]): b for b in tc["bin_sensitivity"]}
        mmap = {m["metric"]: m for m in tc["metric_sensitivity"]}
        cal_rows.append({
            "dataset": tc["dataset"],
            "bins_8x4x4_mAP": bmap[(8, 4, 4)]["mAP"],
            "bins_12x6x6_mAP": bmap[(12, 6, 6)]["mAP"],
            "bins_18x8x8_mAP": bmap[(18, 8, 8)]["mAP"],
            "bhattacharyya_mAP": mmap["bhattacharyya"]["mAP"],
            "chi_square_mAP": mmap["chi_square"]["mAP"],
            "intersection_mAP": mmap["intersection"]["mAP"],
            "correlation_mAP": mmap["correlation"]["mAP"],
            "cosine_mAP": mmap["cosine"]["mAP"],
            "best_train_metric": tc["best_train_metric"],
        })
    pd.DataFrame(cal_rows).to_csv(out_dir / "hsv_calibration.csv", index=False)

    # 2. Table 9 & Table 11: DTD & KTH-TIPS2-b compareHist Test + Clean 50Q Normal vs Hard CSV
    exts_all = build_base_extractors(cfg, include_deep_models=True)
    exts = {
        k: v
        for k, v in exts_all.items()
        if k in ("M1_HSV_Global", "M2_HSV_Spatial", "M3_LBP", "M4_CLIP_ViTB32", "M5_DINOv2_ViTB14", "M5b_DINOv2_MeanPatch")
    }
    cmp_rows: list[dict[str, Any]] = []
    cond_rows: list[dict[str, Any]] = []
    cv2_flags = {
        "bhattacharyya": cv2.HISTCMP_BHATTACHARYYA,
        "correlation": cv2.HISTCMP_CORREL,
        "intersection": cv2.HISTCMP_INTERSECT,
        "chi_square": cv2.HISTCMP_CHISQR,
    }

    for dk in ("dtd", "kth_tips2b"):
        ds = load_and_prepare_dataset(dk, cfg)
        q_all, g_all = ds.test.query, ds.test.gallery
        q_ids = [r.identity for r in q_all]
        g_ids = [r.identity for r in g_all]
        q_feats = extract_records_multi(exts, q_all, batch_size=cfg.batch_size)
        g_feats = extract_records_multi(exts, g_all, batch_size=cfg.batch_size)

        qh, gh = q_feats["M1_HSV_Global"], g_feats["M1_HSV_Global"]
        for metric_name in ("bhattacharyya", "correlation", "intersection", "chi_square", "cosine"):
            s_mat = compute_similarity_matrix(qh, gh, metric_name)
            m_res, _ = evaluate_ranking_matrix(s_mat, q_ids, g_ids, [1, 5, 10], higher_is_better=True)
            max_diff = 0.0
            if metric_name in cv2_flags:
                flag = cv2_flags[metric_name]
                for qi in range(5):
                    hv_q = qh[qi].astype(np.float32)
                    for gi in range(min(50, len(gh))):
                        cv_v = float(cv2.compareHist(hv_q, gh[gi].astype(np.float32), flag))
                        exp = (1.0 - cv_v) if metric_name == "bhattacharyya" else (-cv_v if metric_name == "chi_square" else cv_v)
                        max_diff = max(max_diff, abs(float(s_mat[qi, gi]) - exp))
            cmp_rows.append({
                "dataset": dk,
                "metric": metric_name,
                "Top-1": m_res["Top-1"],
                "Top-5": m_res["Top-5"],
                "mAP": m_res["mAP"],
                "cv2_max_diff": max_diff if metric_name != "cosine" else None,
            })

        # Clean 50Q baseline matching seed=42
        rng = random.Random(cfg.seed)
        indices = sorted(rng.sample(range(len(q_all)), 50))
        q_sub = [q_all[i] for i in indices]
        sims_sub = {
            mid: compute_similarity_matrix(q_feats[mid][indices], g_feats[mid], ext.default_metric)
            for mid, ext in exts.items()
        }
        ft = rep["fusion_tuning"][dk]
        fmods = {
            k: FusionModel(
                method_id=v["method_id"],
                base_method=v["base_method"],
                deep_method=v["deep_method"],
                alpha=float(v["alpha"]),
                base_norm=ScoreNormParams(**v["base_norm"]),
                deep_norm=ScoreNormParams(**v["deep_norm"]),
                val_score=float(v["val_score"]),
                alpha_curve=v.get("alpha_curve", []),
            )
            for k, v in ft.items()
        }
        c50_rows, _ = evaluate_methods_on_queries(sims_sub, exts, fmods, [r.identity for r in q_sub], g_ids, [1, 5, 10])
        c50_map = {r["method"]: r for r in c50_rows}
        for mid in ("M1_HSV_Global", "M4_CLIP_ViTB32", "M5_DINOv2_ViTB14", "M7_HSV_DINOv2"):
            rc = c50_map[mid]
            cond_rows.append({
                "dataset": dk,
                "condition": "clean",
                "method": mid,
                "Top-1": rc["Top-1"],
                "Top-5": rc["Top-5"],
                "mAP": rc["mAP"],
                "retention_pct": 100.0,
            })
        for tr in ("brightness_up", "brightness_down", "rotate_15", "rotate_45"):
            for mid in ("M1_HSV_Global", "M4_CLIP_ViTB32", "M5_DINOv2_ViTB14", "M7_HSV_DINOv2"):
                rr = rob_df[(rob_df["dataset"] == dk) & (rob_df["transform"] == tr) & (rob_df["method"] == mid)].iloc[0]
                cond_rows.append({
                    "dataset": dk,
                    "condition": tr,
                    "method": mid,
                    "Top-1": float(rr["Top-1"]),
                    "Top-5": float(rr["Top-5"]),
                    "mAP": float(rr["mAP"]),
                    "retention_pct": float(rr["retention_pct"]),
                })

    pd.DataFrame(cmp_rows).to_csv(out_dir / "hsv_comparehist_test.csv", index=False)
    pd.DataFrame(cond_rows).to_csv(out_dir / "tile_proxy_normal_vs_hard.csv", index=False)
    print(f"Exported hsv_calibration.csv, hsv_comparehist_test.csv, tile_proxy_normal_vs_hard.csv to {out_dir}")


if __name__ == "__main__":
    export_tile_tables()
