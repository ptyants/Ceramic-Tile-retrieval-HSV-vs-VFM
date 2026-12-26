"""End-to-end CBIR experiment orchestration, plotting, and structured reporting."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import RuntimeConfig
from src.datasets import PreparedDataset, load_and_prepare_dataset
from src.efficiency import benchmark_efficiency
from src.features import FeatureExtractor, build_base_extractors
from src.retrieval import evaluate_on_test, run_train_calibration, tune_fusion_on_val
from src.robustness import evaluate_robustness


def _short_method_label(method_id: str) -> str:
    parts = method_id.split("_")
    return f"{parts[0]}:{parts[1]}" if len(parts) >= 2 else method_id


def save_qualitative_grid(
    dataset: PreparedDataset,
    test_sims: dict[str, np.ndarray],
    out_path: Path,
    methods: tuple[str, ...] | list[str] | None = None,
    num_queries: int = 3,
    top_k: int = 5,
) -> Path:
    """Plot side-by-side Top-K qualitative retrieval examples for selected methods."""
    q_records = dataset.test.query
    g_records = dataset.test.gallery

    if methods is None:
        avail_methods = list(test_sims.keys())[:3]
    else:
        avail_methods = [m for m in methods if m in test_sims]
    if not avail_methods:
        raise ValueError("No valid methods available in test_sims for qualitative grid.")

    picked_idx: list[int] = []
    seen_ids: set[str] = set()
    for i, r in enumerate(q_records):
        if r.identity not in seen_ids:
            picked_idx.append(i)
            seen_ids.add(r.identity)
        if len(picked_idx) >= num_queries:
            break
    if len(picked_idx) < num_queries:
        picked_idx = list(range(min(num_queries, len(q_records))))

    n_rows = len(picked_idx) * len(avail_methods)
    n_cols = top_k + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.2 * n_cols, 2.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for q_pos, q_idx in enumerate(picked_idx):
        q_rec = q_records[q_idx]
        q_img = q_rec.load_rgb()

        for m_pos, mid in enumerate(avail_methods):
            row_idx = q_pos * len(avail_methods) + m_pos
            ax_q = axes[row_idx, 0]
            ax_q.imshow(q_img)
            ax_q.set_title(f"Query ({q_rec.identity[:12]})", fontsize=8)
            ax_q.set_ylabel(_short_method_label(mid), fontsize=8)
            ax_q.set_xticks([])
            ax_q.set_yticks([])

            scores = test_sims[mid][q_idx]
            order = np.argsort(-scores, kind="mergesort")[:top_k]
            for rank_idx, g_idx in enumerate(order):
                g_rec = g_records[int(g_idx)]
                is_rel = g_rec.identity == q_rec.identity
                ax_g = axes[row_idx, rank_idx + 1]
                ax_g.imshow(g_rec.load_rgb())
                ax_g.set_title(
                    f"#{rank_idx + 1} {'OK' if is_rel else 'X'} ({scores[g_idx]:.2f})",
                    fontsize=8,
                    color="green" if is_rel else "red",
                )
                for spine in ax_g.spines.values():
                    spine.set_edgecolor("green" if is_rel else "red")
                    spine.set_linewidth(2.0)
                ax_g.set_xticks([])
                ax_g.set_yticks([])

    fig.suptitle(f"Qualitative Top-{top_k} Retrieval: {dataset.display_name}", fontsize=11, y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_summary_charts(
    test_df: pd.DataFrame,
    rob_df: pd.DataFrame,
    out_dir: Path,
    chart_methods: list[str] | None = None,
) -> dict[str, str]:
    """Generate publication-quality comparison charts for mAP and robustness."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chart_paths: dict[str, str] = {}

    fig, ax = plt.subplots(figsize=(10, 4.8))
    sub_test = test_df[test_df["method"].isin(chart_methods)] if chart_methods else test_df
    pivot = sub_test.pivot(index="dataset", columns="method", values="mAP")
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("mAP")
    ax.set_xlabel("Dataset")
    ax.set_title("Test mAP Comparison across Methods and Domains")
    ax.set_ylim(0.0, 1.05)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p1 = out_dir / "fig_test_map_comparison.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)
    chart_paths["test_map_comparison"] = str(p1)

    if not rob_df.empty:
        sub_rob = rob_df[rob_df["method"].isin(chart_methods)] if chart_methods else rob_df
        fig2, ax2 = plt.subplots(figsize=(10.5, 4.8))
        piv2 = sub_rob.pivot_table(
            index="transform_label", columns="method", values="retention_pct", aggfunc="mean"
        )
        piv2.plot(kind="bar", ax=ax2)
        ax2.axhline(100.0, color="black", linestyle=":", linewidth=1.0)
        ax2.set_ylabel("mAP Retention vs Clean (%)")
        ax2.set_xlabel("Query Perturbation")
        ax2.set_title("Query-Side Robustness (Mean mAP Retention % across Datasets)")
        ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        fig2.tight_layout()
        p2 = out_dir / "fig_robustness_retention.png"
        fig2.savefig(p2, dpi=160, bbox_inches="tight")
        plt.close(fig2)
        chart_paths["robustness_retention"] = str(p2)

    return chart_paths


def export_experiment_outputs(
    cfg: RuntimeConfig,
    prepared_datasets: dict[str, PreparedDataset],
    train_calibrations: list[dict[str, Any]],
    fusion_models_by_ds: dict[str, dict[str, Any]],
    val_rows_all: list[dict[str, Any]],
    test_rows_all: list[dict[str, Any]],
    rob_rows_all: list[dict[str, Any]],
    eff_rows_all: list[dict[str, Any]],
    test_sims_by_ds: dict[str, dict[str, np.ndarray]],
) -> dict[str, Any]:
    """Export CSVs, plots, and structured JSON report cleanly (shared by CLI & Notebook)."""
    run_out_dir = cfg.output_dir / cfg.run_mode
    figures_dir = run_out_dir / "figures"
    run_out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = cfg.raw["evaluation"]
    qual_methods = eval_cfg.get("qualitative_methods")
    chart_methods = eval_cfg.get("chart_methods")

    test_df = pd.DataFrame(test_rows_all)
    val_df = pd.DataFrame(val_rows_all)
    rob_df = pd.DataFrame(rob_rows_all)
    eff_df = pd.DataFrame(eff_rows_all)

    test_df.to_csv(run_out_dir / "test_results.csv", index=False)
    val_df.to_csv(run_out_dir / "val_results.csv", index=False)
    if not rob_df.empty:
        rob_df.to_csv(run_out_dir / "robustness_results.csv", index=False)
    eff_df.to_csv(run_out_dir / "efficiency_results.csv", index=False)

    chart_paths = save_summary_charts(test_df, rob_df, figures_dir, chart_methods=chart_methods)
    qual_figures: dict[str, str] = {}
    for ds_key, ds in prepared_datasets.items():
        q_fig_path = save_qualitative_grid(
            ds,
            test_sims_by_ds[ds_key],
            out_path=figures_dir / f"qualitative_{ds_key}.png",
            methods=qual_methods,
            num_queries=int(eval_cfg["qualitative_num_queries"]),
            top_k=int(eval_cfg["qualitative_top_k"]),
        )
        qual_figures[ds_key] = str(q_fig_path)

    report = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": cfg.device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "run_mode": cfg.run_mode,
            "seed": cfg.seed,
            "hf_home": str(cfg.hf_home),
            "external_data_dir": str(cfg.external_data_dir),
            "out_model_dir": str(cfg.out_model_dir),
        },
        "datasets": [ds.metadata_dict() for ds in prepared_datasets.values()],
        "train_calibrations": train_calibrations,
        "fusion_tuning": {
            k: {fk: fv.to_dict() for fk, fv in v.items()} for k, v in fusion_models_by_ds.items()
        },
        "val_results": val_rows_all,
        "test_results": test_rows_all,
        "robustness_results": rob_rows_all,
        "efficiency_results": eff_rows_all,
        "figures": {"summary": chart_paths, "qualitative": qual_figures},
    }
    with (run_out_dir / "experiment_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def run_experiment_pipeline(
    cfg: RuntimeConfig,
    dataset_keys: list[str] | None = None,
    extractors: dict[str, FeatureExtractor] | None = None,
) -> dict[str, Any]:
    """Run complete Train -> Val -> Test -> Robustness -> Efficiency pipeline across datasets."""
    active_keys = dataset_keys or [
        k for k, spec in cfg.raw["datasets"].items() if spec.get("enabled", True)
    ]
    if extractors is None:
        extractors = build_base_extractors(cfg, include_deep_models=True, include_dinov2_ablation=True)

    prepared_datasets: dict[str, PreparedDataset] = {}
    train_calibrations: list[dict[str, Any]] = []
    fusion_models_by_ds: dict[str, dict[str, Any]] = {}
    val_rows_all: list[dict[str, Any]] = []
    test_rows_all: list[dict[str, Any]] = []
    rob_rows_all: list[dict[str, Any]] = []
    eff_rows_all: list[dict[str, Any]] = []
    test_sims_by_ds: dict[str, dict[str, np.ndarray]] = {}

    for ds_key in active_keys:
        ds = load_and_prepare_dataset(ds_key, cfg)
        prepared_datasets[ds_key] = ds

        train_calibrations.append(run_train_calibration(ds, cfg))

        fusion_models, val_rows = tune_fusion_on_val(ds, extractors, cfg)
        fusion_models_by_ds[ds_key] = fusion_models
        val_rows_all.extend(val_rows)

        test_rows, test_sims, _, test_g_feats = evaluate_on_test(ds, extractors, fusion_models, cfg)
        test_rows_all.extend(test_rows)
        test_sims_by_ds[ds_key] = test_sims

        rob_rows_all.extend(
            evaluate_robustness(ds, extractors, fusion_models, test_g_feats, test_sims, cfg)
        )

        eff_rows = benchmark_efficiency(
            ds.test.query + ds.test.gallery, extractors, fusion_models, test_g_feats, cfg
        )
        for er in eff_rows:
            er["dataset"] = ds_key
        eff_rows_all.extend(eff_rows)

    return export_experiment_outputs(
        cfg=cfg,
        prepared_datasets=prepared_datasets,
        train_calibrations=train_calibrations,
        fusion_models_by_ds=fusion_models_by_ds,
        val_rows_all=val_rows_all,
        test_rows_all=test_rows_all,
        rob_rows_all=rob_rows_all,
        eff_rows_all=eff_rows_all,
        test_sims_by_ds=test_sims_by_ds,
    )
