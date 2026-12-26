"""Standalone single-image CBIR query demo returning Top-K matches with distances (HSV cv2.compareHist, CLIP, DINOv2)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import RuntimeConfig, load_config
from src.datasets import ImageRecord, load_and_prepare_dataset, to_clean_rgb
from src.features import HSVHistogramExtractor, build_base_extractors, extract_records_multi
from src.retrieval import compute_similarity_matrix


def rank_single_query(
    query_img: Image.Image,
    gallery_records: Sequence[ImageRecord],
    extractors: dict[str, Any],
    top_k: int = 5,
    gallery_feats: dict[str, np.ndarray] | None = None,
    batch_size: int = 32,
) -> dict[str, list[dict[str, Any]]]:
    """Rank gallery images for one query image across HSV (cv2.compareHist) and deep cosine models."""
    q_clean = to_clean_rgb(query_img)
    if gallery_feats is None:
        gallery_feats = extract_records_multi(extractors, gallery_records, batch_size=batch_size)

    results: dict[str, list[dict[str, Any]]] = {}
    for mid, ext in extractors.items():
        q_vec = ext.extract([q_clean], batch_size=1)[0]
        g_mat = gallery_feats[mid]

        if isinstance(ext, HSVHistogramExtractor):
            for m_name, flag in [
                ("bhattacharyya", cv2.HISTCMP_BHATTACHARYYA),
                ("correlation", cv2.HISTCMP_CORREL),
            ]:
                scores = np.empty(len(gallery_records), dtype=np.float64)
                q32 = q_vec.astype(np.float32)
                for gi in range(len(gallery_records)):
                    raw_val = float(cv2.compareHist(q32, g_mat[gi].astype(np.float32), flag))
                    scores[gi] = (1.0 - raw_val) if m_name == "bhattacharyya" else raw_val
                order = np.argsort(-scores, kind="mergesort")[:top_k]
                results[f"{mid}_{m_name}"] = [
                    {
                        "rank": rk + 1,
                        "gallery_index": int(gi),
                        "uid": gallery_records[gi].uid,
                        "identity": gallery_records[gi].identity,
                        "similarity": float(scores[gi]),
                        "distance": float(1.0 - scores[gi]),
                    }
                    for rk, gi in enumerate(order)
                ]
        else:
            sim_row = compute_similarity_matrix(q_vec[None, :], g_mat, ext.default_metric)[0]
            order = np.argsort(-sim_row, kind="mergesort")[:top_k]
            results[mid] = [
                {
                    "rank": rk + 1,
                    "gallery_index": int(gi),
                    "uid": gallery_records[gi].uid,
                    "identity": gallery_records[gi].identity,
                    "similarity": float(sim_row[gi]),
                    "distance": float(1.0 - sim_row[gi]),
                }
                for rk, gi in enumerate(order)
            ]
    return results


def save_query_demo_grid(
    query_img: Image.Image,
    query_label: str,
    gallery_records: Sequence[ImageRecord],
    rankings: dict[str, list[dict[str, Any]]],
    out_path: Path,
    top_k: int = 5,
) -> Path:
    """Save visual Query -> Top-K comparison strip across evaluated retrieval methods."""
    keys = list(rankings.keys())
    fig, axes = plt.subplots(len(keys), top_k + 1, figsize=(2.2 * (top_k + 1), 2.3 * len(keys)))
    if len(keys) == 1:
        axes = np.asarray([axes])
    q_rgb = to_clean_rgb(query_img)

    for r_idx, key in enumerate(keys):
        ax0 = axes[r_idx, 0]
        ax0.imshow(q_rgb)
        ax0.set_title(f"Query\n({query_label})", fontsize=8.5, fontweight="bold")
        ax0.set_ylabel(key, fontsize=8, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])
        for c_idx, hit in enumerate(rankings[key][:top_k]):
            gr = gallery_records[hit["gallery_index"]]
            ok = gr.identity == query_label
            ax = axes[r_idx, c_idx + 1]
            ax.imshow(gr.load_rgb())
            col = "#0B6E22" if ok else "#B81D13"
            ax.set_title(
                f"#{hit['rank']} {'OK' if ok else 'X'} {gr.identity[:12]}\n(sim={hit['similarity']:.3f}, d={hit['distance']:.3f})",
                fontsize=7.5,
                color=col,
            )
            for sp in ax.spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(1.8)
            ax.set_xticks([])
            ax.set_yticks([])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-image Top-K CBIR retrieval demo.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment_config.yaml"))
    parser.add_argument("--dataset", choices=["dtd", "kth_tips2b"], default="dtd")
    parser.add_argument("--query-index", type=int, default=39, help="Test query index in prepared dataset")
    parser.add_argument("--image", type=Path, default=None, help="Optional external image path to query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--save-grid", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg: RuntimeConfig = load_config(args.config)
    ds = load_and_prepare_dataset(args.dataset, cfg)
    exts_all = build_base_extractors(cfg, include_deep_models=True)
    extractors = {
        k: v
        for k, v in exts_all.items()
        if k in ("M1_HSV_Global", "M4_CLIP_ViTB32", "M5_DINOv2_ViTB14")
    }

    if args.image is not None:
        q_img = Image.open(args.image).convert("RGB")
        q_lbl = args.image.stem
    else:
        qr = ds.test.query[args.query_index]
        q_img = qr.load_rgb()
        q_lbl = qr.identity

    rankings = rank_single_query(q_img, ds.test.gallery, extractors, top_k=args.top_k, batch_size=cfg.batch_size)
    print(f"Query: dataset={args.dataset} | label={q_lbl}")
    for key, hits in rankings.items():
        print(f"\n[{key}] Top-{args.top_k}:")
        for h in hits:
            print(f"  #{h['rank']} uid={h['uid']} id={h['identity']} sim={h['similarity']:.4f} dist={h['distance']:.4f}")

    if args.save_grid is not None:
        out_p = save_query_demo_grid(q_img, q_lbl, ds.test.gallery, rankings, args.save_grid, top_k=args.top_k)
        print(f"\nSaved visual grid: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
