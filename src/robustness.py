"""Query-side perturbation suite for CBIR robustness evaluation."""

from __future__ import annotations

import random
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from src.config import RuntimeConfig
from src.datasets import ImageRecord, PreparedDataset, to_clean_rgb
from src.features import FeatureExtractor, extract_records_multi
from src.retrieval import FusionModel, compute_similarity_matrix, evaluate_methods_on_queries


def apply_perturbation(img: Image.Image, transform_spec: dict[str, Any]) -> Image.Image:
    """Apply a deterministic single-image query perturbation matching Table 3 protocol."""
    rgb = to_clean_rgb(img)
    t_type = transform_spec["type"]
    param = float(transform_spec["param"])

    if t_type == "brightness":
        return ImageEnhance.Brightness(rgb).enhance(param)

    if t_type == "rotation":
        arr = np.asarray(rgb)
        h, w = arr.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), param, 1.0)
        rotated = cv2.warpAffine(
            arr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        return Image.fromarray(rotated)

    if t_type == "center_crop":
        w, h = rgb.size
        nw, nh = max(16, int(round(w * param))), max(16, int(round(h * param)))
        left = (w - nw) // 2
        top = (h - nh) // 2
        return rgb.crop((left, top, left + nw, top + nh))

    if t_type == "scale":
        w, h = rgb.size
        nw, nh = max(16, int(round(w * param))), max(16, int(round(h * param)))
        down = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
        return down.resize((w, h), Image.Resampling.BILINEAR)

    if t_type == "gaussian_blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=param))

    raise ValueError(f"Unknown robustness transform type: {t_type}")


def _extract_perturbed_multi(
    extractors: dict[str, Any],
    records: list[ImageRecord],
    transform_spec: dict[str, Any],
    batch_size: int,
) -> dict[str, np.ndarray]:
    """Decode, perturb once per batch, and share extractors cleanly."""
    return extract_records_multi(
        extractors,
        records,
        batch_size=batch_size,
        image_transform=lambda im, spec=transform_spec: apply_perturbation(im, spec),
    )


def evaluate_robustness(
    dataset: PreparedDataset,
    extractors: dict[str, FeatureExtractor],
    fusion_models: dict[str, FusionModel],
    clean_gallery_feats: dict[str, np.ndarray],
    clean_test_sims: dict[str, np.ndarray],
    cfg: RuntimeConfig,
) -> list[dict[str, Any]]:
    """Perturb Test queries only (gallery untouched) and compare against exact same clean queries."""
    rob_cfg = cfg.raw["robustness"]
    if not rob_cfg.get("enabled", True):
        return []

    test_split = dataset.test
    all_queries = test_split.query
    max_q = rob_cfg.get("max_queries_eval")
    if max_q is not None and len(all_queries) > int(max_q):
        rng = random.Random(cfg.seed)
        indices = sorted(rng.sample(range(len(all_queries)), int(max_q)))
    else:
        indices = list(range(len(all_queries)))

    queries = [all_queries[i] for i in indices]
    q_lbls = [r.identity for r in queries]
    g_lbls = [r.identity for r in test_split.gallery]
    k_vals = cfg.raw["evaluation"]["k_values"]

    # Compute clean reference metrics on the EXACT same selected query indices (apples-to-apples)
    clean_sliced = {mid: sim[indices] for mid, sim in clean_test_sims.items() if mid in extractors}
    clean_ref_rows, _ = evaluate_methods_on_queries(
        clean_sliced, extractors, fusion_models, q_lbls, g_lbls, k_vals
    )
    clean_map_lookup = {r["method"]: float(r["mAP"]) for r in clean_ref_rows}

    rows: list[dict[str, Any]] = []
    for t_spec in rob_cfg["transforms"]:
        q_feats_pert = _extract_perturbed_multi(extractors, queries, t_spec, batch_size=cfg.batch_size)
        base_sims = {
            mid: compute_similarity_matrix(
                q_feats_pert[mid], clean_gallery_feats[mid], metric=ext.default_metric
            )
            for mid, ext in extractors.items()
        }

        pert_rows, _ = evaluate_methods_on_queries(
            base_sims,
            extractors,
            fusion_models,
            q_lbls,
            g_lbls,
            k_vals,
            extra_fields={
                "dataset": dataset.key,
                "transform": t_spec["name"],
                "transform_label": t_spec["label"],
            },
        )
        for row in pert_rows:
            base_map = clean_map_lookup.get(row["method"], row["mAP"])
            row["clean_mAP"] = base_map
            row["delta_mAP"] = row["mAP"] - base_map
            row["retention_pct"] = (100.0 * row["mAP"] / base_map) if base_map > 1e-8 else 0.0
            rows.append(row)

    return rows
