"""Unit tests for CBIR dataset splitting, deduplication, extractors, fusion, robustness, and metrics."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import average_precision_score

from src.config import load_config
from src.datasets import ImageRecord, PreparedDataset, build_splits_from_records
from src.efficiency import benchmark_efficiency
from src.features import FeatureExtractor, HSVHistogramExtractor, LBPExtractor
from src.metrics import compute_query_metrics, evaluate_ranking_matrix
from src.retrieval import (
    compute_similarity_matrix,
    evaluate_on_test,
    fit_score_normalizer,
    tune_fusion_on_val,
)
from src.robustness import apply_perturbation, evaluate_robustness


def _make_synthetic_image(color: tuple[int, int, int], seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.clip(
        np.full((64, 64, 3), color, dtype=np.int16) + rng.integers(-15, 16, size=(64, 64, 3)),
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _build_synthetic_prepared_dataset(tmp_path) -> tuple:
    cfg = load_config(
        overrides={
            "paths": {
                "hf_home": str(tmp_path / "hf"),
                "external_data_dir": str(tmp_path / "ext"),
                "out_model_dir": str(tmp_path / "out_model"),
                "output_dir": str(tmp_path / "outputs"),
            },
            "experiment": {
                "run_mode": "pilot",
                "pilot_max_identities": 12,
                "pilot_max_images_per_id": 6,
            },
            "robustness": {"max_queries_eval": 2},
            "efficiency": {"warmup_images": 2, "max_benchmark_images": 4, "query_sample_size": 2, "latency_repeats": 1},
        }
    )

    records: list[ImageRecord] = []
    for idx in range(12):
        group = f"grp_{idx % 3}"
        ident = f"id_{idx:02d}"
        base_color = ((idx * 37) % 255, (idx * 73) % 255, (idx * 113) % 255)
        for j in range(6):
            seed = idx * 100 + (0 if j == 5 else j)
            img = _make_synthetic_image(base_color, seed=seed)
            records.append(
                ImageRecord(uid=f"{ident}_{j}", identity=ident, group=group, loader=lambda im=img: im)
            )

    ds_cfg = {"display_name": "Synthetic", "domain": "test_domain"}
    prepared = build_splits_from_records(
        ds_key="synth",
        ds_cfg=ds_cfg,
        records=records,
        raw_total_images=len(records),
        source_desc="unit_test",
        cfg=cfg,
    )
    return cfg, prepared


class _DummyDeepExtractor(FeatureExtractor):
    """Lightweight deterministic deep-feature mock for unit testing fusion & robustness."""

    def __init__(self, method_id: str, dim_val: int = 16) -> None:
        self.method_id = method_id
        self.display_name = method_id
        self.default_metric = "cosine"
        self._dim = dim_val

    @property
    def dim(self) -> int:
        return self._dim

    def extract(self, images, batch_size: int = 32) -> np.ndarray:
        out = []
        for im in images:
            arr = np.asarray(im.resize((4, 4)), dtype=np.float32).reshape(-1)[: self._dim]
            norm = float(np.linalg.norm(arr))
            out.append(arr / max(norm, 1e-8))
        return np.vstack(out).astype(np.float32)


def test_disjoint_train_val_test_and_deduplication(tmp_path):
    _, prepared = _build_synthetic_prepared_dataset(tmp_path)

    assert prepared.dedup_removed == 12
    train_ids = {r.identity for r in prepared.train.query + prepared.train.gallery}
    val_ids = {r.identity for r in prepared.val.query + prepared.val.gallery}
    test_ids = {r.identity for r in prepared.test.query + prepared.test.gallery}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    for sp in (prepared.train, prepared.val, prepared.test):
        q_uids = {r.uid for r in sp.query}
        g_uids = {r.uid for r in sp.gallery}
        assert q_uids.isdisjoint(g_uids)
        g_ids = {r.identity for r in sp.gallery}
        for q in sp.query:
            assert q.identity in g_ids


def test_metrics_match_sklearn_ap():
    scores = np.array([[0.95, 0.80, 0.70, 0.40, 0.10]], dtype=np.float32)
    q_labels = ["A"]
    g_labels = ["A", "B", "A", "B", "B"]

    summary, ap_arr = evaluate_ranking_matrix(
        scores, q_labels, g_labels, k_values=(1, 5), higher_is_better=True, bootstrap_samples=0
    )
    y_true = np.array([1, 0, 1, 0, 0])
    sklearn_ap = average_precision_score(y_true, scores[0])

    assert np.isclose(ap_arr[0], sklearn_ap, atol=1e-6)
    assert summary["Top-1"] == 1.0
    assert summary["Top-5"] == 1.0
    assert np.isclose(summary["Precision@5"], 0.4)
    assert np.isclose(summary["Recall@5"], 1.0)


def test_topk_accuracy_vs_recall_distinction():
    ranked = ["A", "B", "A", "A", "A"]
    m = compute_query_metrics(ranked, "A", k_values=(1, 2, 5))
    assert m["Top-2"] == 1.0
    assert np.isclose(m["Recall@2"], 0.25)
    assert np.isclose(m["Precision@2"], 0.5)


def test_similarity_metrics_match_opencv():
    import cv2

    imgs = [_make_synthetic_image((200, 30, 30), i) for i in range(4)]
    ext_g = HSVHistogramExtractor("M1", "HSV Global", bins=(18, 8, 8), grid=(1, 1))
    ext_s = HSVHistogramExtractor("M2", "HSV Spatial", bins=(18, 8, 8), grid=(2, 2))
    fg = ext_g.extract(imgs)
    fs = ext_s.extract(imgs)

    assert fg.shape == (4, 1152)
    assert fs.shape == (4, 4608)
    assert np.allclose(fg.sum(axis=1), 1.0, atol=1e-5)

    for metric_name, cv_flag, sign in (
        ("bhattacharyya", cv2.HISTCMP_BHATTACHARYYA, "bhatt"),
        ("intersection", cv2.HISTCMP_INTERSECT, "pos"),
        ("chi_square", cv2.HISTCMP_CHISQR, "neg"),
        ("correlation", cv2.HISTCMP_CORREL, "pos"),
    ):
        sim_vec = compute_similarity_matrix(fg[:2], fg[2:], metric=metric_name)
        for i in range(2):
            for j in range(2):
                ref = cv2.compareHist(fg[i], fg[2 + j], cv_flag)
                expected = (1.0 - ref) if sign == "bhatt" else (-ref if sign == "neg" else ref)
                assert np.isclose(sim_vec[i, j], expected, atol=1e-4)


def test_lbp_and_score_normalizer():
    imgs = [_make_synthetic_image((100, 120, 140), i) for i in range(3)]
    lbp = LBPExtractor(radius=2, n_points=16)
    fl = lbp.extract(imgs)
    assert fl.shape == (3, 18)
    assert np.allclose(fl.sum(axis=1), 1.0, atol=1e-5)

    mat = np.array([[0.2, 0.8], [0.4, 0.6]], dtype=np.float32)
    norm = fit_score_normalizer(mat, mode="zscore")
    z = norm.transform(mat)
    assert np.isclose(z.mean(), 0.0, atol=1e-5)
    assert np.isclose(z.std(), 1.0, atol=1e-5)


def test_open_disk_rgb_detaches_file_handle(tmp_path):
    from src.datasets import _open_disk_rgb

    img_path = tmp_path / "sample.png"
    _make_synthetic_image((50, 100, 150), seed=1).save(img_path)
    loaded = _open_disk_rgb(img_path)
    assert loaded.mode == "RGB"
    assert len(loaded.tobytes()) == 64 * 64 * 3


def test_fusion_robustness_and_efficiency_end_to_end(tmp_path):
    cfg, prepared = _build_synthetic_prepared_dataset(tmp_path)
    cfg.raw["fusion"]["pairs"] = {
        "M6_HSV_CLIP": {"base_method": "M1_HSV_Global", "deep_method": "M4_CLIP_ViTB32"},
        "M7_HSV_DINOv2": {"base_method": "M1_HSV_Global", "deep_method": "M5_DINOv2_ViTB14"},
    }
    extractors = {
        "M1_HSV_Global": HSVHistogramExtractor("M1_HSV_Global", "HSV", bins=(8, 4, 4), grid=(1, 1)),
        "M4_CLIP_ViTB32": _DummyDeepExtractor("M4_CLIP_ViTB32", dim_val=16),
        "M5_DINOv2_ViTB14": _DummyDeepExtractor("M5_DINOv2_ViTB14", dim_val=16),
    }

    fusion_models, val_rows = tune_fusion_on_val(prepared, extractors, cfg)
    assert set(fusion_models.keys()) == {"M6_HSV_CLIP", "M7_HSV_DINOv2"}
    assert len(val_rows) == 5

    artifact_file = cfg.out_model_dir / cfg.raw["paths"]["artifact_subdir"] / "synth_pilot_fusion_calibration.json"
    assert artifact_file.exists()

    test_rows, test_sims, _, test_g_feats = evaluate_on_test(prepared, extractors, fusion_models, cfg)
    assert len(test_rows) == 5
    assert all(0.0 <= r["mAP"] <= 1.0 for r in test_rows)

    # Verify all perturbation types + apples-to-apples clean_mAP when max_queries_eval=2
    sample_img = _make_synthetic_image((120, 150, 90), seed=7)
    for t_spec in cfg.raw["robustness"]["transforms"]:
        p_img = apply_perturbation(sample_img, t_spec)
        assert p_img.mode == "RGB"

    rob_rows = evaluate_robustness(prepared, extractors, fusion_models, test_g_feats, test_sims, cfg)
    assert len(rob_rows) == len(cfg.raw["robustness"]["transforms"]) * 5
    for r in rob_rows:
        assert np.isclose(r["delta_mAP"], r["mAP"] - r["clean_mAP"], atol=1e-6)

    eff_rows = benchmark_efficiency(
        prepared.test.query + prepared.test.gallery, extractors, fusion_models, test_g_feats, cfg
    )
    assert len(eff_rows) == 5
    assert all(r["query_latency_ms"] >= 0.0 and r["storage_per_1k_MB"] > 0.0 for r in eff_rows)


def test_streamed_evaluation_matches_dense(monkeypatch, tmp_path):
    """Ensure streamed GPU/CPU chunk evaluation & LazySimilarityView match dense evaluation exactly."""
    import src.retrieval as ret

    cfg, prepared = _build_synthetic_prepared_dataset(tmp_path)
    cfg.raw["fusion"]["pairs"] = {
        "M6_HSV_CLIP": {"base_method": "M1_HSV_Global", "deep_method": "M4_CLIP_ViTB32"},
    }
    extractors = {
        "M1_HSV_Global": HSVHistogramExtractor("M1_HSV_Global", "HSV", bins=(8, 4, 4), grid=(1, 1)),
        "M4_CLIP_ViTB32": _DummyDeepExtractor("M4_CLIP_ViTB32", dim_val=16),
    }

    fusion_dense, val_dense = tune_fusion_on_val(prepared, extractors, cfg)
    test_dense, sims_dense, _, _ = evaluate_on_test(prepared, extractors, fusion_dense, cfg)

    # Force streaming LazySimilarityView path with tiny threshold and chunk size=2
    monkeypatch.setattr(ret, "_STREAM_THRESHOLD_ELEMS", 1)
    monkeypatch.setattr(ret, "_EVAL_CHUNK_SIZE", 2)
    test_stream, sims_stream, _, _ = evaluate_on_test(prepared, extractors, fusion_dense, cfg)

    dense_by_m = {r["method"]: r for r in test_dense}
    stream_by_m = {r["method"]: r for r in test_stream}
    assert set(dense_by_m.keys()) == set(stream_by_m.keys())
    for mid in dense_by_m:
        for metric in ("Top-1", "Top-5", "Precision@5", "Recall@5", "mAP", "mAP@10"):
            assert np.isclose(dense_by_m[mid][metric], stream_by_m[mid][metric], atol=1e-5)
        assert np.allclose(sims_dense[mid][0], sims_stream[mid][0], rtol=1e-4, atol=1e-4)
        assert np.allclose(sims_dense[mid][[0, 1]], sims_stream[mid][[0, 1]], rtol=1e-4, atol=1e-4)


def test_query_demo_top5_and_distances(tmp_path):
    """Ensure single-image Top-5 demo returns cv2.compareHist & cosine rankings with consistent distances."""
    from src.query_demo import rank_single_query

    _, prepared = _build_synthetic_prepared_dataset(tmp_path)
    extractors = {
        "M1_HSV_Global": HSVHistogramExtractor("M1_HSV_Global", "HSV", bins=(8, 4, 4), grid=(1, 1)),
        "M4_CLIP_ViTB32": _DummyDeepExtractor("M4_CLIP_ViTB32", dim_val=16),
    }
    q_rec = prepared.test.query[0]
    rankings = rank_single_query(q_rec.load_rgb(), prepared.test.gallery, extractors, top_k=5)
    assert "M1_HSV_Global_bhattacharyya" in rankings
    assert "M1_HSV_Global_correlation" in rankings
    assert "M4_CLIP_ViTB32" in rankings
    for key, hits in rankings.items():
        assert len(hits) == min(5, len(prepared.test.gallery))
        for rk, h in enumerate(hits, start=1):
            assert h["rank"] == rk
            assert np.isclose(h["distance"], 1.0 - h["similarity"], atol=1e-6)


