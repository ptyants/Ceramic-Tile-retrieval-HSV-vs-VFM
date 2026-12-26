"""Retrieval ranking metrics, vectorized chunked evaluators, and bootstrap confidence intervals."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def compute_query_metrics(
    ranked_labels: Sequence[str],
    query_label: str,
    k_values: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Compute Top-K Hit Rate, Precision@K, Recall@K, AP, and AP@max(k_values) for one query."""
    rel = np.asarray([1.0 if lbl == query_label else 0.0 for lbl in ranked_labels], dtype=np.float64)
    total_rel = int(rel.sum())
    if total_rel == 0:
        raise ValueError(f"Query label '{query_label}' has 0 relevant items in gallery.")

    out: dict[str, float] = {}
    for k in k_values:
        top_k = rel[:k]
        hits = float(top_k.sum())
        out[f"Top-{k}"] = 1.0 if hits > 0 else 0.0
        out[f"Precision@{k}"] = hits / float(k)
        out[f"Recall@{k}"] = hits / float(total_rel)

    cum_hits = np.cumsum(rel)
    ranks = np.arange(1, len(rel) + 1, dtype=np.float64)
    precisions_at_ranks = cum_hits / ranks
    out["AP"] = float((precisions_at_ranks * rel).sum() / float(total_rel))

    max_k = max(k_values) if k_values else 10
    k_trunc = min(max_k, len(rel))
    denom_k = float(min(total_rel, k_trunc))
    out[f"AP@{max_k}"] = float((precisions_at_ranks[:k_trunc] * rel[:k_trunc]).sum() / denom_k)
    return out


def compute_chunk_metrics_torch(
    score_chunk: torch.Tensor,
    q_ids_tensor: torch.Tensor,
    g_ids_tensor: torch.Tensor,
    k_values: Sequence[int] = (1, 5, 10),
    higher_is_better: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Vectorized exact per-query ranking metrics on CPU/CUDA tensor chunk (B, N_g)."""
    sort_target = -score_chunk if higher_is_better else score_chunk
    order = torch.argsort(sort_target, dim=1, descending=False, stable=True)
    rel = (g_ids_tensor[order] == q_ids_tensor[:, None]).to(torch.float64)

    total_rel = rel.sum(dim=1)
    if not torch.all(total_rel > 0):
        raise ValueError("One or more queries have 0 relevant items in gallery.")

    cum_hits = torch.cumsum(rel, dim=1)
    n_g = rel.shape[1]
    ranks = torch.arange(1, n_g + 1, device=rel.device, dtype=torch.float64)
    precisions_at_ranks = cum_hits / ranks[None, :]

    per_query: dict[str, np.ndarray] = {}
    for k in k_values:
        k_eff = min(int(k), n_g)
        hits_k = rel[:, :k_eff].sum(dim=1)
        per_query[f"Top-{k}"] = (hits_k > 0).to(torch.float64).cpu().numpy()
        per_query[f"Precision@{k}"] = (hits_k / float(k)).cpu().numpy()
        per_query[f"Recall@{k}"] = (hits_k / total_rel).cpu().numpy()

    ap_t = (precisions_at_ranks * rel).sum(dim=1) / total_rel
    max_k = max(k_values) if k_values else 10
    k_trunc = min(int(max_k), n_g)
    denom_k = torch.clamp(total_rel, max=float(k_trunc))
    ap_k_t = (precisions_at_ranks[:, :k_trunc] * rel[:, :k_trunc]).sum(dim=1) / denom_k

    ap_np = ap_t.cpu().numpy()
    per_query["AP"] = ap_np
    per_query[f"AP@{max_k}"] = ap_k_t.cpu().numpy()
    return per_query, ap_np


def summarize_per_query_metrics(
    per_query: dict[str, list[np.ndarray]],
    k_values: Sequence[int],
    bootstrap_samples: int = 500,
    seed: int = 42,
) -> tuple[dict[str, float], np.ndarray]:
    """Aggregate accumulated chunk metric arrays and compute 95% bootstrap CI."""
    summary: dict[str, float] = {}
    for k in k_values:
        summary[f"Top-{k}"] = float(np.concatenate(per_query[f"Top-{k}"]).mean())
        summary[f"Precision@{k}"] = float(np.concatenate(per_query[f"Precision@{k}"]).mean())
        summary[f"Recall@{k}"] = float(np.concatenate(per_query[f"Recall@{k}"]).mean())

    max_k = max(k_values) if k_values else 10
    ap_arr = np.concatenate(per_query["AP"]).astype(np.float64)
    ap_k_arr = np.concatenate(per_query[f"AP@{max_k}"]).astype(np.float64)
    summary["mAP"] = float(ap_arr.mean())
    summary[f"mAP@{max_k}"] = float(ap_k_arr.mean())

    ci_low, ci_high = bootstrap_ci(ap_arr, n_boot=bootstrap_samples, seed=seed)
    summary["mAP_CI95_low"] = ci_low
    summary["mAP_CI95_high"] = ci_high
    return summary, ap_arr


def evaluate_ranking_matrix(
    score_matrix: np.ndarray,
    query_labels: Sequence[str],
    gallery_labels: Sequence[str],
    k_values: Sequence[int] = (1, 5, 10),
    higher_is_better: bool = True,
    bootstrap_samples: int = 500,
    seed: int = 42,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate aggregate retrieval metrics across all queries given (N_q, N_g) score matrix."""
    n_q = len(query_labels)
    if score_matrix.shape != (n_q, len(gallery_labels)):
        raise ValueError(
            f"Score matrix shape {score_matrix.shape} does not match ({n_q}, {len(gallery_labels)})."
        )

    per_query_rows: list[dict[str, float]] = []
    gallery_arr = np.asarray(gallery_labels)
    max_k = max(k_values) if k_values else 10

    for i in range(n_q):
        row_scores = score_matrix[i]
        order = np.argsort(-row_scores if higher_is_better else row_scores, kind="mergesort")
        ranked = gallery_arr[order]
        per_query_rows.append(compute_query_metrics(ranked, query_labels[i], k_values=k_values))

    summary: dict[str, float] = {}
    for k in k_values:
        summary[f"Top-{k}"] = float(np.mean([r[f"Top-{k}"] for r in per_query_rows]))
        summary[f"Precision@{k}"] = float(np.mean([r[f"Precision@{k}"] for r in per_query_rows]))
        summary[f"Recall@{k}"] = float(np.mean([r[f"Recall@{k}"] for r in per_query_rows]))

    ap_arr = np.asarray([r["AP"] for r in per_query_rows], dtype=np.float64)
    ap_k_arr = np.asarray([r[f"AP@{max_k}"] for r in per_query_rows], dtype=np.float64)
    summary["mAP"] = float(ap_arr.mean())
    summary[f"mAP@{max_k}"] = float(ap_k_arr.mean())

    ci_low, ci_high = bootstrap_ci(ap_arr, n_boot=bootstrap_samples, seed=seed)
    summary["mAP_CI95_low"] = ci_low
    summary["mAP_CI95_high"] = ci_high
    return summary, ap_arr


def bootstrap_ci(values: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval for the mean."""
    if len(values) <= 1 or n_boot <= 0:
        m = float(values.mean()) if len(values) > 0 else 0.0
        return m, m
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[indices].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
