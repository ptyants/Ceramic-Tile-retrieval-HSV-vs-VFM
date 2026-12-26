"""Computational efficiency and memory profiling for CBIR feature extractors."""

from __future__ import annotations

import time
import tracemalloc
from typing import Any, Sequence

import numpy as np
import torch

from src.config import RuntimeConfig
from src.datasets import ImageRecord
from src.features import FeatureExtractor
from src.retrieval import FusionModel, compute_similarity_matrix


def _sync_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_efficiency(
    sample_records: Sequence[ImageRecord],
    extractors: dict[str, FeatureExtractor],
    fusion_models: dict[str, FusionModel],
    gallery_feats: dict[str, np.ndarray],
    cfg: RuntimeConfig,
) -> list[dict[str, Any]]:
    """Measure extraction time, indexing time, query latency, storage, and RAM/VRAM per method."""
    eff_cfg = cfg.raw["efficiency"]
    warmup_n = min(int(eff_cfg["warmup_images"]), len(sample_records))
    bench_n = min(int(eff_cfg["max_benchmark_images"]), len(sample_records))
    q_sample_n = int(eff_cfg.get("query_sample_size", 16))
    repeats = int(eff_cfg["latency_repeats"])

    needed = max(warmup_n, bench_n)
    loaded_imgs = [r.load_rgb() for r in sample_records[:needed]]
    warmup_imgs = loaded_imgs[:warmup_n]
    bench_imgs = loaded_imgs[:bench_n]

    rows: list[dict[str, Any]] = []
    ext_times_ms: dict[str, float] = {}
    q_latencies_ms: dict[str, float] = {}
    idx_times_ms: dict[str, float] = {}
    q_feats_cache: dict[str, np.ndarray] = {}

    use_cuda = cfg.device.startswith("cuda") and torch.cuda.is_available()

    for mid, ext in extractors.items():
        if warmup_imgs:
            _ = ext.extract(warmup_imgs, batch_size=cfg.batch_size)

        baseline_vram = 0
        if use_cuda:
            _sync_cuda(cfg.device)
            torch.cuda.reset_peak_memory_stats()
            baseline_vram = torch.cuda.memory_allocated()

        tracemalloc.start()
        _sync_cuda(cfg.device)
        t0 = time.perf_counter()
        q_feats = ext.extract(bench_imgs, batch_size=cfg.batch_size)
        _sync_cuda(cfg.device)
        extract_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_ram_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        q_feats_cache[mid] = q_feats
        peak_infer_delta_mb = (
            max(0.0, float((torch.cuda.max_memory_allocated() - baseline_vram) / (1024**2)))
            if use_cuda
            else 0.0
        )
        model_vram_mb = ext.param_memory_mb() if use_cuda else 0.0
        peak_vram_mb = model_vram_mb + peak_infer_delta_mb

        ms_per_img = extract_elapsed_ms / max(1, len(bench_imgs))
        ext_times_ms[mid] = ms_per_img

        g_mat = np.ascontiguousarray(gallery_feats[mid], dtype=np.float32)
        t_idx0 = time.perf_counter()
        index_backend = "NumPy"
        faiss_index = None
        if ext.default_metric == "cosine":
            try:
                import faiss

                faiss_index = faiss.IndexFlatIP(g_mat.shape[1])
                faiss_index.add(g_mat)
                index_backend = "FAISS IndexFlatIP"
            except ImportError:
                _ = np.copy(g_mat)
        else:
            _ = np.copy(g_mat)
        index_ms = (time.perf_counter() - t_idx0) * 1000.0
        idx_times_ms[mid] = index_ms

        single_queries = q_feats[: min(q_sample_n, len(q_feats))]
        t_q0 = time.perf_counter()
        for _ in range(repeats):
            for qi in range(len(single_queries)):
                q_row = single_queries[qi : qi + 1]
                if faiss_index is not None:
                    faiss_index.search(q_row, k=g_mat.shape[0])
                else:
                    s = compute_similarity_matrix(q_row, g_mat, metric=ext.default_metric)
                    np.argsort(-s[0])
        q_lat_ms = ((time.perf_counter() - t_q0) * 1000.0) / max(1, repeats * len(single_queries))
        q_latencies_ms[mid] = q_lat_ms

        bytes_per_vec = ext.dim * 4
        storage_1k_mb = (bytes_per_vec * 1000.0) / (1024**2)
        gallery_kb = (g_mat.shape[0] * bytes_per_vec) / 1024.0

        rows.append(
            {
                "method": mid,
                "dim": ext.dim,
                "extract_ms_per_img": round(ms_per_img, 3),
                "query_latency_ms": round(q_lat_ms, 3),
                "indexing_ms": round(index_ms, 3),
                "index_backend": index_backend,
                "storage_per_1k_MB": round(storage_1k_mb, 3),
                "gallery_storage_KB": round(gallery_kb, 2),
                "peak_ram_MB": round(peak_ram_bytes / (1024**2), 2),
                "model_vram_MB": round(model_vram_mb, 2),
                "peak_vram_MB": round(peak_vram_mb, 2),
            }
        )

    for f_id, f_model in fusion_models.items():
        b_id = f_model.base_method
        d_id = f_model.deep_method
        dim_sum = extractors[b_id].dim + extractors[d_id].dim
        storage_1k_mb = (dim_sum * 4 * 1000.0) / (1024**2)
        gallery_kb = (gallery_feats[b_id].shape[0] * dim_sum * 4) / 1024.0

        # Actually time score fusion + ranking for single queries
        qb = q_feats_cache[b_id][: min(q_sample_n, len(q_feats_cache[b_id]))]
        qd = q_feats_cache[d_id][: min(q_sample_n, len(q_feats_cache[d_id]))]
        gb = np.ascontiguousarray(gallery_feats[b_id], dtype=np.float32)
        gd = np.ascontiguousarray(gallery_feats[d_id], dtype=np.float32)
        t_f0 = time.perf_counter()
        for _ in range(repeats):
            for qi in range(len(qb)):
                sb = compute_similarity_matrix(qb[qi : qi + 1], gb, metric=extractors[b_id].default_metric)
                sd = compute_similarity_matrix(qd[qi : qi + 1], gd, metric=extractors[d_id].default_metric)
                sf = f_model.score(sb, sd)
                np.argsort(-sf[0])
        fusion_lat_ms = ((time.perf_counter() - t_f0) * 1000.0) / max(1, repeats * len(qb))

        rows.append(
            {
                "method": f_id,
                "dim": dim_sum,
                "extract_ms_per_img": round(ext_times_ms[b_id] + ext_times_ms[d_id], 3),
                "query_latency_ms": round(fusion_lat_ms, 3),
                "indexing_ms": round(idx_times_ms[b_id] + idx_times_ms[d_id], 3),
                "index_backend": "Score Fusion",
                "storage_per_1k_MB": round(storage_1k_mb, 3),
                "gallery_storage_KB": round(gallery_kb, 2),
                "peak_ram_MB": None,
                "model_vram_MB": None,
                "peak_vram_MB": None,
            }
        )

    return rows
