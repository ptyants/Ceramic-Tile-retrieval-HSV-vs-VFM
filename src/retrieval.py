"""Similarity computation, streamed exact evaluation, Train calibration, Val fusion tuning, and Test evaluation."""

from __future__ import annotations

import gc
import json
import math
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from src.config import RuntimeConfig
from src.datasets import PreparedDataset, RetrievalSplit, to_clean_rgb
from src.features import (
    FeatureExtractor,
    HSVHistogramExtractor,
    extract_records_multi,
)
from src.metrics import (
    compute_chunk_metrics_torch,
    evaluate_ranking_matrix,
    summarize_per_query_metrics,
)

# Above 20M elements (~80 MB per matrix), use chunked streaming & LazySimilarityView to keep RAM bounded
_STREAM_THRESHOLD_ELEMS = 20_000_000
_EVAL_CHUNK_SIZE = 256


@dataclass
class ScoreNormParams:
    """Parameters fitted strictly on validation scores to standardize similarity scales."""

    mode: str
    center: float
    scale: float

    def transform(self, scores: np.ndarray) -> np.ndarray:
        return (scores - self.center) / max(self.scale, 1e-8)

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "center": float(self.center), "scale": float(self.scale)}


@dataclass
class FusionModel:
    """Calibrated late-fusion parameters tuned on Val and frozen for Test."""

    method_id: str
    base_method: str
    deep_method: str
    alpha: float
    base_norm: ScoreNormParams
    deep_norm: ScoreNormParams
    val_score: float
    alpha_curve: list[dict[str, float]]

    def score(self, base_sim: np.ndarray, deep_sim: np.ndarray) -> np.ndarray:
        return self.alpha * self.base_norm.transform(base_sim) + (
            1.0 - self.alpha
        ) * self.deep_norm.transform(deep_sim)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method_id": self.method_id,
            "base_method": self.base_method,
            "deep_method": self.deep_method,
            "alpha": float(self.alpha),
            "val_score": float(self.val_score),
            "base_norm": self.base_norm.to_dict(),
            "deep_norm": self.deep_norm.to_dict(),
            "alpha_curve": self.alpha_curve,
        }


class LazySimilarityView:
    """Memory-safe sliceable view over (N_q, N_g) similarity scores computed on demand for small subsets."""

    def __init__(
        self,
        shape: tuple[int, int],
        q_feats: np.ndarray | None = None,
        g_feats: np.ndarray | None = None,
        metric: str | None = None,
        fusion_spec: tuple[LazySimilarityView, LazySimilarityView, FusionModel] | None = None,
    ) -> None:
        self.shape = shape
        self.dtype = np.float32
        self._q_feats = q_feats
        self._g_feats = g_feats
        self._metric = metric
        self._fusion_spec = fusion_spec

    def __getitem__(self, idx: int | slice | Sequence[int] | np.ndarray) -> np.ndarray:
        single = isinstance(idx, (int, np.integer))
        row_idx: Any = [int(idx)] if single else idx
        if self._fusion_spec is not None:
            b_view, d_view, f_model = self._fusion_spec
            b_sub = b_view[row_idx]
            d_sub = d_view[row_idx]
            res = f_model.score(b_sub, d_sub).astype(np.float32)
        else:
            assert self._q_feats is not None and self._g_feats is not None and self._metric is not None
            q_sub = np.atleast_2d(self._q_feats[row_idx])
            res = compute_similarity_matrix(q_sub, self._g_feats, metric=self._metric)
        return res[0] if single else res


def _resolve_compute_device(device_hint: str = "auto") -> torch.device:
    if device_hint.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_hint)
    if device_hint == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _similarity_tensor_chunk(q_t: torch.Tensor, g_t: torch.Tensor, metric: str) -> torch.Tensor:
    """Compute exact (B_q, N_g) float32 similarity tensor on CPU or CUDA."""
    if metric in {"cosine", "dot"}:
        return q_t @ g_t.T

    if metric == "bhattacharyya":
        bc = torch.sqrt(torch.clamp(q_t, min=0.0)) @ torch.sqrt(torch.clamp(g_t, min=0.0)).T
        dist = torch.sqrt(torch.clamp(1.0 - bc, min=0.0, max=1.0))
        return 1.0 - dist

    if metric == "chi_square":
        mask_q = (q_t > 0.0).to(q_t.dtype)
        inv_q = torch.where(q_t > 0.0, 1.0 / torch.clamp(q_t, min=1e-30), torch.zeros_like(q_t))
        return -q_t.sum(dim=1, keepdim=True) + 2.0 * (mask_q @ g_t.T) - (inv_q @ (g_t * g_t).T)

    if metric == "intersection":
        n_q, dim = q_t.shape
        n_g = g_t.shape[0]
        out = torch.empty((n_q, n_g), device=q_t.device, dtype=torch.float32)
        # Keep 3D temporary block <= ~250 MB
        max_elems = 62_500_000
        g_step = max(64, min(n_g, max_elems // max(1, dim * min(n_q, 64))))
        q_step = max(1, min(n_q, max_elems // max(1, dim * g_step)))
        for qs in range(0, n_q, q_step):
            qe = min(n_q, qs + q_step)
            for gs in range(0, n_g, g_step):
                ge = min(n_g, gs + g_step)
                out[qs:qe, gs:ge] = torch.minimum(q_t[qs:qe, None, :], g_t[None, gs:ge, :]).sum(dim=-1)
        return out

    if metric == "correlation":
        qc = q_t - q_t.mean(dim=1, keepdim=True)
        gc = g_t - g_t.mean(dim=1, keepdim=True)
        denom = qc.norm(dim=1, keepdim=True) @ gc.norm(dim=1, keepdim=True).T
        numer = qc @ gc.T
        return torch.where(denom > 1e-12, numer / torch.clamp(denom, min=1e-12), torch.zeros_like(numer))

    raise ValueError(f"Unsupported similarity metric: {metric}")


def compute_similarity_matrix(
    query_feats: np.ndarray,
    gallery_feats: np.ndarray,
    metric: str,
) -> np.ndarray:
    """Compute vectorized (N_q, N_g) similarity matrix where HIGHER means MORE similar."""
    q = np.asarray(query_feats, dtype=np.float32)
    g = np.asarray(gallery_feats, dtype=np.float32)

    if metric in {"cosine", "dot"}:
        return q @ g.T

    if metric == "bhattacharyya":
        bc = np.sqrt(np.clip(q, 0.0, None)) @ np.sqrt(np.clip(g, 0.0, None)).T
        dist = np.sqrt(np.clip(1.0 - bc, 0.0, 1.0))
        return 1.0 - dist

    if metric == "intersection":
        out = np.empty((q.shape[0], g.shape[0]), dtype=np.float32)
        for i in range(q.shape[0]):
            out[i] = np.minimum(q[i : i + 1], g).sum(axis=1)
        return out

    if metric == "chi_square":
        # Algebraic identity matching OpenCV HISTCMP_CHISQR (negated for higher-is-better)
        mask_q = (q > 0.0).astype(np.float32)
        inv_q = np.where(q > 0.0, 1.0 / np.maximum(q, 1e-30), 0.0).astype(np.float32)
        return (-q.sum(axis=1, keepdims=True) + 2.0 * (mask_q @ g.T) - (inv_q @ (g * g).T)).astype(np.float32)

    if metric == "correlation":
        qc = q - q.mean(axis=1, keepdims=True)
        gc = g - g.mean(axis=1, keepdims=True)
        q_norm = np.linalg.norm(qc, axis=1, keepdims=True)
        g_norm = np.linalg.norm(gc, axis=1, keepdims=True)
        denom = q_norm @ g_norm.T
        numer = qc @ gc.T
        out = np.where(denom > 1e-12, numer / np.maximum(denom, 1e-12), 0.0)
        return out.astype(np.float32)

    raise ValueError(f"Unsupported similarity metric: {metric}")


def fit_score_normalizer(scores: np.ndarray, mode: str = "zscore") -> ScoreNormParams:
    """Fit score normalization statistics strictly on validation similarity matrix."""
    if mode == "zscore":
        return ScoreNormParams(mode="zscore", center=float(scores.mean()), scale=float(scores.std()))
    if mode == "minmax":
        s_min = float(scores.min())
        s_max = float(scores.max())
        return ScoreNormParams(mode="minmax", center=s_min, scale=max(s_max - s_min, 1e-8))
    raise ValueError(f"Unsupported score normalization mode: {mode}")


def _encode_label_tensors(
    query_labels: Sequence[str],
    gallery_labels: Sequence[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    vocab: dict[str, int] = {}
    g_ids = [vocab.setdefault(lbl, len(vocab)) for lbl in gallery_labels]
    q_ids = [vocab.setdefault(lbl, len(vocab)) for lbl in query_labels]
    return (
        torch.tensor(q_ids, dtype=torch.int64, device=device),
        torch.tensor(g_ids, dtype=torch.int64, device=device),
    )


def _new_metric_accum(k_values: Sequence[int]) -> dict[str, list[np.ndarray]]:
    max_k = max(k_values) if k_values else 10
    acc: dict[str, list[np.ndarray]] = {"AP": [], f"AP@{max_k}": []}
    for k in k_values:
        acc[f"Top-{k}"] = []
        acc[f"Precision@{k}"] = []
        acc[f"Recall@{k}"] = []
    return acc


def _stream_evaluate_similarity(
    q_feats: np.ndarray,
    g_feats: np.ndarray,
    metric: str,
    q_ids_t: torch.Tensor,
    g_ids_t: torch.Tensor,
    k_values: Sequence[int],
    device: torch.device,
    chunk_size: int = _EVAL_CHUNK_SIZE,
    bootstrap_samples: int = 0,
    seed: int = 42,
    fit_norm_mode: str | None = None,
) -> tuple[dict[str, float], ScoreNormParams | None]:
    """Compute exact aggregate ranking metrics (and optional normalization stats) in bounded RAM chunks."""
    n_q = q_feats.shape[0]
    g_t = torch.from_numpy(np.ascontiguousarray(g_feats, dtype=np.float32)).to(device)
    acc = _new_metric_accum(k_values)

    total_sum = 0.0
    total_sq = 0.0
    total_count = 0
    s_min = float("inf")
    s_max = float("-inf")

    for start in range(0, n_q, chunk_size):
        end = min(n_q, start + chunk_size)
        q_chunk = torch.from_numpy(np.ascontiguousarray(q_feats[start:end], dtype=np.float32)).to(device)
        sim_chunk = _similarity_tensor_chunk(q_chunk, g_t, metric=metric)

        if fit_norm_mode == "zscore":
            s64 = sim_chunk.to(torch.float64)
            total_sum += float(s64.sum().item())
            total_sq += float((s64 * s64).sum().item())
            total_count += sim_chunk.numel()
        elif fit_norm_mode == "minmax":
            s_min = min(s_min, float(sim_chunk.min().item()))
            s_max = max(s_max, float(sim_chunk.max().item()))

        pq, _ = compute_chunk_metrics_torch(sim_chunk, q_ids_t[start:end], g_ids_t, k_values=k_values, higher_is_better=True)
        for key, arr in pq.items():
            acc[key].append(arr)

    summary, _ = summarize_per_query_metrics(acc, k_values=k_values, bootstrap_samples=bootstrap_samples, seed=seed)

    norm_params: ScoreNormParams | None = None
    if fit_norm_mode == "zscore":
        mean = total_sum / max(1, total_count)
        var = max(0.0, (total_sq / max(1, total_count)) - mean * mean)
        norm_params = ScoreNormParams(mode="zscore", center=mean, scale=math.sqrt(var))
    elif fit_norm_mode == "minmax":
        norm_params = ScoreNormParams(mode="minmax", center=s_min, scale=max(s_max - s_min, 1e-8))

    del g_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, norm_params


def evaluate_methods_on_queries(
    sims_by_method: dict[str, Any],
    extractors: dict[str, FeatureExtractor],
    fusion_models: dict[str, FusionModel],
    query_labels: list[str],
    gallery_labels: list[str],
    k_values: list[int],
    bootstrap_samples: int = 0,
    seed: int = 42,
    extra_fields: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Shared helper to score and evaluate base + fusion methods consistently (dense path)."""
    all_sims = dict(sims_by_method)
    rows: list[dict[str, Any]] = []
    prefix = extra_fields or {}

    for mid, ext in extractors.items():
        sim = all_sims[mid]
        metrics, _ = evaluate_ranking_matrix(
            sim,
            query_labels,
            gallery_labels,
            k_values=k_values,
            higher_is_better=True,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        rows.append({**prefix, "method": mid, "dim": ext.dim, **metrics})

    for f_id, f_model in fusion_models.items():
        sim = f_model.score(all_sims[f_model.base_method], all_sims[f_model.deep_method])
        all_sims[f_id] = sim
        metrics, _ = evaluate_ranking_matrix(
            sim,
            query_labels,
            gallery_labels,
            k_values=k_values,
            higher_is_better=True,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        dim_sum = extractors[f_model.base_method].dim + extractors[f_model.deep_method].dim
        rows.append({**prefix, "method": f_id, "dim": dim_sum, "alpha": f_model.alpha, **metrics})

    return rows, all_sims


def _extract_multi_hsv_bins(
    records: Sequence[Any],
    bins_list: list[tuple[int, int, int]],
    image_size: tuple[int, int],
) -> dict[tuple[int, int, int], np.ndarray]:
    """Decode each image once and compute 3D HSV histograms across multiple bin sizes simultaneously."""
    from concurrent.futures import ThreadPoolExecutor
    import os
    from PIL import Image

    n = len(records)
    out = {
        bins: np.empty((n, bins[0] * bins[1] * bins[2]), dtype=np.float32)
        for bins in bins_list
    }
    ranges = [0, 180, 0, 256, 0, 256]

    def _compute_one(rec: Any) -> list[np.ndarray]:
        resized = to_clean_rgb(rec.load_rgb()).resize(image_size, Image.Resampling.BILINEAR)
        hsv = cv2.cvtColor(np.asarray(resized), cv2.COLOR_RGB2HSV)
        res: list[np.ndarray] = []
        for bins in bins_list:
            vec = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), ranges).reshape(-1).astype(np.float32)
            total = float(vec.sum())
            if total > 0.0:
                vec /= total
            res.append(vec)
        return res

    if n >= 64:
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
            for idx, row_vecs in enumerate(pool.map(_compute_one, records, chunksize=32)):
                for b_idx, bins in enumerate(bins_list):
                    out[bins][idx] = row_vecs[b_idx]
    else:
        for idx, rec in enumerate(records):
            row_vecs = _compute_one(rec)
            for b_idx, bins in enumerate(bins_list):
                out[bins][idx] = row_vecs[b_idx]
    return out


def run_train_calibration(
    dataset: PreparedDataset,
    cfg: RuntimeConfig,
) -> dict[str, Any]:
    """Run HSV bin-size and histogram-metric sensitivity checks strictly on the Train split."""
    train_split = dataset.train
    q_lbls = [r.identity for r in train_split.query]
    g_lbls = [r.identity for r in train_split.gallery]

    hsv_cfg = cfg.raw["features"]["hsv"]
    k_vals = cfg.raw["evaluation"]["k_values"]
    primary_metric = str(cfg.raw["evaluation"]["primary_metric"])
    img_size = (int(hsv_cfg["image_size"][0]), int(hsv_cfg["image_size"][1]))

    primary_bins = tuple(int(b) for b in hsv_cfg["global_bins"])
    cand_bins = [tuple(int(b) for b in b_item) for b_item in hsv_cfg["train_bin_candidates"]]
    all_bins = list(dict.fromkeys([*cand_bins, primary_bins]))

    q_by_bins = _extract_multi_hsv_bins(train_split.query, all_bins, img_size)
    g_by_bins = _extract_multi_hsv_bins(train_split.gallery, all_bins, img_size)

    device = _resolve_compute_device(cfg.device)
    q_ids_t, g_ids_t = _encode_label_tensors(q_lbls, g_lbls, device=device)

    bin_results: list[dict[str, Any]] = []
    for bins in cand_bins:
        metrics, _ = _stream_evaluate_similarity(
            q_by_bins[bins],
            g_by_bins[bins],
            metric=hsv_cfg["default_metric"],
            q_ids_t=q_ids_t,
            g_ids_t=g_ids_t,
            k_values=k_vals,
            device=device,
        )
        bin_results.append({"bins": list(bins), "dim": int(bins[0] * bins[1] * bins[2]), **metrics})

    qf_p = q_by_bins[primary_bins]
    gf_p = g_by_bins[primary_bins]
    metric_results: list[dict[str, Any]] = []
    for metric_name in hsv_cfg["train_metric_candidates"]:
        metrics, _ = _stream_evaluate_similarity(
            qf_p,
            gf_p,
            metric=metric_name,
            q_ids_t=q_ids_t,
            g_ids_t=g_ids_t,
            k_values=k_vals,
            device=device,
        )
        metric_results.append({"metric": metric_name, **metrics})

    best_metric_row = max(metric_results, key=lambda r: r[primary_metric])
    del q_by_bins, g_by_bins, qf_p, gf_p, q_ids_t, g_ids_t
    gc.collect()
    return {
        "dataset": dataset.key,
        "split": "train",
        "bin_sensitivity": bin_results,
        "metric_sensitivity": metric_results,
        "best_train_metric": best_metric_row["metric"],
        "best_train_score": best_metric_row[primary_metric],
    }


def extract_split_features(
    split: RetrievalSplit,
    extractors: dict[str, FeatureExtractor],
    batch_size: int = 32,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Extract query and gallery feature matrices decoding each image once across extractors."""
    q_feats = extract_records_multi(extractors, split.query, batch_size=batch_size)
    g_feats = extract_records_multi(extractors, split.gallery, batch_size=batch_size)
    return q_feats, g_feats


def _stream_fusion_sweep(
    q_base: np.ndarray,
    g_base: np.ndarray,
    base_metric: str,
    b_norm: ScoreNormParams,
    q_deep: np.ndarray,
    g_deep: np.ndarray,
    deep_metric: str,
    d_norm: ScoreNormParams,
    alphas: np.ndarray,
    q_ids_t: torch.Tensor,
    g_ids_t: torch.Tensor,
    k_values: Sequence[int],
    primary_metric: str,
    device: torch.device,
    chunk_size: int = _EVAL_CHUNK_SIZE,
    bootstrap_samples: int = 0,
    seed: int = 42,
) -> tuple[float, float, list[dict[str, float]], dict[str, float]]:
    """Sweep fusion weights alpha via chunked exact evaluation without full-matrix RAM bloat."""
    n_q = q_base.shape[0]
    gb_t = torch.from_numpy(np.ascontiguousarray(g_base, dtype=np.float32)).to(device)
    gd_t = torch.from_numpy(np.ascontiguousarray(g_deep, dtype=np.float32)).to(device)

    per_alpha_acc = [_new_metric_accum(k_values) for _ in range(len(alphas))]
    b_scale = max(b_norm.scale, 1e-8)
    d_scale = max(d_norm.scale, 1e-8)

    for start in range(0, n_q, chunk_size):
        end = min(n_q, start + chunk_size)
        qb_c = torch.from_numpy(np.ascontiguousarray(q_base[start:end], dtype=np.float32)).to(device)
        qd_c = torch.from_numpy(np.ascontiguousarray(q_deep[start:end], dtype=np.float32)).to(device)

        b_z = (_similarity_tensor_chunk(qb_c, gb_t, base_metric) - b_norm.center) / b_scale
        d_z = (_similarity_tensor_chunk(qd_c, gd_t, deep_metric) - d_norm.center) / d_scale

        q_chunk_ids = q_ids_t[start:end]
        for a_idx, alpha in enumerate(alphas):
            a = float(alpha)
            fused_t = a * b_z + (1.0 - a) * d_z
            pq, _ = compute_chunk_metrics_torch(
                fused_t, q_chunk_ids, g_ids_t, k_values=k_values, higher_is_better=True
            )
            for key, arr in pq.items():
                per_alpha_acc[a_idx][key].append(arr)

    best_alpha = 0.0
    best_score = -1.0
    best_summary: dict[str, float] = {}
    curve: list[dict[str, float]] = []

    for a_idx, alpha in enumerate(alphas):
        a = float(round(float(alpha), 4))
        m, _ = summarize_per_query_metrics(
            per_alpha_acc[a_idx], k_values=k_values, bootstrap_samples=bootstrap_samples, seed=seed
        )
        curve.append({"alpha": a, "val_mAP": m["mAP"], "val_Top-1": m["Top-1"]})
        if m[primary_metric] > best_score:
            best_score = m[primary_metric]
            best_alpha = a
            best_summary = m

    del gb_t, gd_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_alpha, best_score, curve, best_summary


def tune_fusion_on_val(
    dataset: PreparedDataset,
    extractors: dict[str, FeatureExtractor],
    cfg: RuntimeConfig,
) -> tuple[dict[str, FusionModel], list[dict[str, Any]]]:
    """Evaluate base methods on Val split and tune M6/M7 fusion weights alpha strictly on Val."""
    val_split = dataset.val
    q_feats, g_feats = extract_split_features(val_split, extractors, batch_size=cfg.batch_size)
    q_lbls = [r.identity for r in val_split.query]
    g_lbls = [r.identity for r in val_split.gallery]
    eval_cfg = cfg.raw["evaluation"]
    k_vals = eval_cfg["k_values"]
    primary_metric = str(eval_cfg["primary_metric"])

    fusion_cfg = cfg.raw["fusion"]
    alphas = np.linspace(0.0, 1.0, int(fusion_cfg["alpha_steps"]))
    norm_mode = str(fusion_cfg["score_norm"])

    device = _resolve_compute_device(cfg.device)
    q_ids_t, g_ids_t = _encode_label_tensors(q_lbls, g_lbls, device=device)

    needed_norms = {spec["base_method"] for spec in fusion_cfg["pairs"].values()} | {
        spec["deep_method"] for spec in fusion_cfg["pairs"].values()
    }

    val_rows: list[dict[str, Any]] = []
    val_norms: dict[str, ScoreNormParams] = {}

    for mid, ext in extractors.items():
        fit_mode = norm_mode if mid in needed_norms else None
        metrics, norm_obj = _stream_evaluate_similarity(
            q_feats[mid],
            g_feats[mid],
            metric=ext.default_metric,
            q_ids_t=q_ids_t,
            g_ids_t=g_ids_t,
            k_values=k_vals,
            device=device,
            fit_norm_mode=fit_mode,
        )
        if norm_obj is not None:
            val_norms[mid] = norm_obj
        val_rows.append({"dataset": dataset.key, "split": "val", "method": mid, "dim": ext.dim, **metrics})

    fusion_models: dict[str, FusionModel] = {}
    for f_id, f_spec in fusion_cfg["pairs"].items():
        b_id = f_spec["base_method"]
        d_id = f_spec["deep_method"]
        best_alpha, best_score, curve, best_metrics = _stream_fusion_sweep(
            q_base=q_feats[b_id],
            g_base=g_feats[b_id],
            base_metric=extractors[b_id].default_metric,
            b_norm=val_norms[b_id],
            q_deep=q_feats[d_id],
            g_deep=g_feats[d_id],
            deep_metric=extractors[d_id].default_metric,
            d_norm=val_norms[d_id],
            alphas=alphas,
            q_ids_t=q_ids_t,
            g_ids_t=g_ids_t,
            k_values=k_vals,
            primary_metric=primary_metric,
            device=device,
        )
        fm = FusionModel(
            method_id=f_id,
            base_method=b_id,
            deep_method=d_id,
            alpha=best_alpha,
            base_norm=val_norms[b_id],
            deep_norm=val_norms[d_id],
            val_score=best_score,
            alpha_curve=curve,
        )
        fusion_models[f_id] = fm
        dim_sum = extractors[b_id].dim + extractors[d_id].dim
        val_rows.append({"dataset": dataset.key, "split": "val", "method": f_id, "dim": dim_sum, "alpha": best_alpha, **best_metrics})

    artifact_dir = cfg.out_model_dir / cfg.raw["paths"]["artifact_subdir"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"{dataset.key}_{cfg.run_mode}_fusion_calibration.json"
    with artifact_path.open("w", encoding="utf-8") as f:
        json.dump({k: v.to_dict() for k, v in fusion_models.items()}, f, indent=2)

    del q_feats, g_feats, q_ids_t, g_ids_t
    gc.collect()
    return fusion_models, val_rows


def evaluate_on_test(
    dataset: PreparedDataset,
    extractors: dict[str, FeatureExtractor],
    fusion_models: dict[str, FusionModel],
    cfg: RuntimeConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Evaluate all frozen base and fusion methods strictly on the held-out Test split."""
    test_split = dataset.test
    q_feats, g_feats = extract_split_features(test_split, extractors, batch_size=cfg.batch_size)
    q_lbls = [r.identity for r in test_split.query]
    g_lbls = [r.identity for r in test_split.gallery]
    eval_cfg = cfg.raw["evaluation"]
    k_vals = eval_cfg["k_values"]
    n_boot = int(eval_cfg["bootstrap_samples"])

    n_q = len(q_lbls)
    n_g = len(g_lbls)
    if n_q * n_g <= _STREAM_THRESHOLD_ELEMS:
        base_sims = {
            mid: compute_similarity_matrix(q_feats[mid], g_feats[mid], metric=ext.default_metric)
            for mid, ext in extractors.items()
        }
        test_rows, all_sims = evaluate_methods_on_queries(
            base_sims,
            extractors,
            fusion_models,
            q_lbls,
            g_lbls,
            k_vals,
            bootstrap_samples=n_boot,
            seed=cfg.seed,
            extra_fields={"dataset": dataset.key, "split": "test"},
        )
        return test_rows, all_sims, q_feats, g_feats

    device = _resolve_compute_device(cfg.device)
    q_ids_t, g_ids_t = _encode_label_tensors(q_lbls, g_lbls, device=device)

    test_rows: list[dict[str, Any]] = []
    lazy_sims: dict[str, LazySimilarityView] = {}

    for mid, ext in extractors.items():
        metrics, _ = _stream_evaluate_similarity(
            q_feats[mid],
            g_feats[mid],
            metric=ext.default_metric,
            q_ids_t=q_ids_t,
            g_ids_t=g_ids_t,
            k_values=k_vals,
            device=device,
            bootstrap_samples=n_boot,
            seed=cfg.seed,
        )
        test_rows.append({"dataset": dataset.key, "split": "test", "method": mid, "dim": ext.dim, **metrics})
        lazy_sims[mid] = LazySimilarityView(
            shape=(n_q, n_g), q_feats=q_feats[mid], g_feats=g_feats[mid], metric=ext.default_metric
        )

    for f_id, f_model in fusion_models.items():
        b_id = f_model.base_method
        d_id = f_model.deep_method
        _, _, _, fused_summary = _stream_fusion_sweep(
            q_base=q_feats[b_id],
            g_base=g_feats[b_id],
            base_metric=extractors[b_id].default_metric,
            b_norm=f_model.base_norm,
            q_deep=q_feats[d_id],
            g_deep=g_feats[d_id],
            deep_metric=extractors[d_id].default_metric,
            d_norm=f_model.deep_norm,
            alphas=np.array([f_model.alpha], dtype=np.float64),
            q_ids_t=q_ids_t,
            g_ids_t=g_ids_t,
            k_values=k_vals,
            primary_metric=str(eval_cfg["primary_metric"]),
            device=device,
            bootstrap_samples=n_boot,
            seed=cfg.seed,
        )

        dim_sum = extractors[b_id].dim + extractors[d_id].dim
        test_rows.append(
            {
                "dataset": dataset.key,
                "split": "test",
                "method": f_id,
                "dim": dim_sum,
                "alpha": f_model.alpha,
                **fused_summary,
            }
        )
        lazy_sims[f_id] = LazySimilarityView(
            shape=(n_q, n_g),
            fusion_spec=(lazy_sims[b_id], lazy_sims[d_id], f_model),
        )

    del q_ids_t, g_ids_t
    return test_rows, lazy_sims, q_feats, g_feats
