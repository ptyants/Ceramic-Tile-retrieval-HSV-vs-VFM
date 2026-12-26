"""Feature extractors for handcrafted (HSV, LBP) and foundation models (CLIP, DINOv2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import os
from typing import Any, Callable, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.feature import local_binary_pattern

from src.config import RuntimeConfig
from src.datasets import ImageRecord, to_clean_rgb


class FeatureExtractor(ABC):
    """Unified interface for image feature extractors."""

    method_id: str
    display_name: str
    default_metric: str

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimensionality of extracted feature vectors."""

    @abstractmethod
    def extract(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Extract (N, D) float32 feature matrix from RGB PIL images."""

    def param_memory_mb(self) -> float:
        """Return GPU/model parameter memory footprint in MB (0.0 for handcrafted methods)."""
        return 0.0


def extract_records_batched(
    extractor: FeatureExtractor,
    records: Sequence[ImageRecord],
    batch_size: int = 32,
) -> np.ndarray:
    """Stream ImageRecord objects in batches to keep RAM bounded even on large datasets."""
    if not records:
        return np.empty((0, extractor.dim), dtype=np.float32)

    chunks: list[np.ndarray] = []
    for start in range(0, len(records), batch_size):
        batch_imgs = [r.load_rgb() for r in records[start : start + batch_size]]
        chunks.append(extractor.extract(batch_imgs, batch_size=batch_size))
    return np.vstack(chunks)


def extract_records_multi(
    extractors: dict[str, FeatureExtractor],
    records: Sequence[ImageRecord],
    batch_size: int = 32,
    image_transform: Callable[[Image.Image], Image.Image] | None = None,
) -> dict[str, np.ndarray]:
    """Decode each image once per batch and share DINOv2 forward passes across poolings."""
    n = len(records)
    out: dict[str, np.ndarray] = {
        mid: np.empty((n, ext.dim), dtype=np.float32) for mid, ext in extractors.items()
    }
    if n == 0:
        return out

    dino_groups: dict[int, list[tuple[str, DINOv2ImageExtractor]]] = {}
    other_exts: list[tuple[str, FeatureExtractor]] = []
    for mid, ext in extractors.items():
        if isinstance(ext, DINOv2ImageExtractor):
            dino_groups.setdefault(id(ext.model), []).append((mid, ext))
        else:
            other_exts.append((mid, ext))

    def _load_one(rec: ImageRecord) -> Image.Image:
        im = rec.load_rgb()
        return image_transform(im) if image_transform is not None else im

    def _run_batch(batch_imgs: list[Image.Image], start: int, end: int) -> None:
        for mid, ext in other_exts:
            out[mid][start:end] = ext.extract(batch_imgs, batch_size=batch_size)

        for group in dino_groups.values():
            if len(group) == 1:
                mid, ext = group[0]
                out[mid][start:end] = ext.extract(batch_imgs, batch_size=batch_size)
            else:
                # Run shared ViT-B/14 backbone once and extract all requested poolings simultaneously
                rep_ext = group[0][1]
                patch_start = 1 + rep_ext._num_registers
                with torch.inference_mode():
                    inputs = rep_ext.processor(images=batch_imgs, return_tensors="pt").to(rep_ext.device)
                    outputs = rep_ext.model(**inputs)
                    tokens = outputs.last_hidden_state
                    for mid, ext in group:
                        emb = tokens[:, 0] if ext.pooling == "cls" else tokens[:, patch_start:].mean(dim=1)
                        if ext.l2_normalize:
                            emb = F.normalize(emb, p=2, dim=-1)
                        out[mid][start:end] = emb.detach().cpu().numpy().astype(np.float32)

    if n >= 64:
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as decode_pool:
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                batch_imgs = list(decode_pool.map(_load_one, records[start:end]))
                _run_batch(batch_imgs, start, end)
    else:
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_imgs = [_load_one(r) for r in records[start:end]]
            _run_batch(batch_imgs, start, end)

    return out


class HSVHistogramExtractor(FeatureExtractor):
    """3D HSV color histogram extractor (global or spatial grid)."""

    def __init__(
        self,
        method_id: str,
        display_name: str,
        bins: tuple[int, int, int] = (18, 8, 8),
        grid: tuple[int, int] = (1, 1),
        image_size: tuple[int, int] = (256, 256),
        default_metric: str = "bhattacharyya",
    ) -> None:
        self.method_id = method_id
        self.display_name = display_name
        self.bins = tuple(int(b) for b in bins)
        self.grid = tuple(int(g) for g in grid)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.default_metric = default_metric

    @property
    def dim(self) -> int:
        return int(self.bins[0] * self.bins[1] * self.bins[2] * self.grid[0] * self.grid[1])

    def extract(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)

        gx, gy = self.grid
        feats = np.empty((len(images), self.dim), dtype=np.float32)
        bins_list = list(self.bins)
        ranges = [0, 180, 0, 256, 0, 256]

        for idx, img in enumerate(images):
            resized = to_clean_rgb(img).resize(self.image_size, Image.Resampling.BILINEAR)
            hsv = cv2.cvtColor(np.asarray(resized), cv2.COLOR_RGB2HSV)
            h, w, _ = hsv.shape
            cell_h = h // gy
            cell_w = w // gx

            parts: list[np.ndarray] = []
            for r in range(gy):
                y0 = r * cell_h
                y1 = h if r == gy - 1 else (r + 1) * cell_h
                for c in range(gx):
                    x0 = c * cell_w
                    x1 = w if c == gx - 1 else (c + 1) * cell_w
                    hist = cv2.calcHist([hsv[y0:y1, x0:x1]], [0, 1, 2], None, bins_list, ranges)
                    parts.append(hist.reshape(-1))

            vec = np.concatenate(parts).astype(np.float32)
            total = float(vec.sum())
            if total > 0.0:
                vec /= total
            feats[idx] = vec
        return feats


class LBPExtractor(FeatureExtractor):
    """Uniform Local Binary Patterns (LBP) texture histogram descriptor."""

    def __init__(
        self,
        method_id: str = "M3_LBP",
        display_name: str = "LBP (Uniform)",
        radius: int = 2,
        n_points: int = 16,
        method: str = "uniform",
        image_size: tuple[int, int] = (256, 256),
        default_metric: str = "chi_square",
    ) -> None:
        self.method_id = method_id
        self.display_name = display_name
        self.radius = int(radius)
        self.n_points = int(n_points)
        self.method = method
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.default_metric = default_metric
        self._n_bins = self.n_points + 2 if self.method == "uniform" else 2**self.n_points

    @property
    def dim(self) -> int:
        return self._n_bins

    def _compute_single_lbp(self, img: Image.Image) -> np.ndarray:
        gray = np.asarray(
            to_clean_rgb(img).convert("L").resize(self.image_size, Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        lbp = local_binary_pattern(gray, P=self.n_points, R=self.radius, method=self.method)
        hist, _ = np.histogram(lbp.ravel(), bins=self._n_bins, range=(0, self._n_bins))
        vec = hist.astype(np.float32)
        total = float(vec.sum())
        if total > 0.0:
            vec /= total
        return vec

    def extract(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)

        if len(images) >= 8:
            workers = min(8, os.cpu_count() or 4, len(images))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(self._compute_single_lbp, images))
            return np.vstack(rows).astype(np.float32)

        feats = np.empty((len(images), self.dim), dtype=np.float32)
        for idx, img in enumerate(images):
            feats[idx] = self._compute_single_lbp(img)
        return feats


def _unwrap_tensor_output(out: object, preferred_attrs: tuple[str, ...]) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    for attr in preferred_attrs:
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    raise TypeError(f"Unable to extract tensor from model output of type {type(out)}")


def _torch_param_mb(model: torch.nn.Module) -> float:
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return float(total_bytes / (1024**2))


class CLIPImageExtractor(FeatureExtractor):
    """Frozen CLIP Vision Transformer image encoder (vision branch only)."""

    def __init__(
        self,
        model_id: str,
        device: str = "cpu",
        hf_token: str | None = None,
        l2_normalize: bool = True,
        method_id: str = "M4_CLIP_ViTB32",
        display_name: str = "CLIP ViT-B/32",
        default_metric: str = "cosine",
    ) -> None:
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.method_id = method_id
        self.display_name = display_name
        self.default_metric = default_metric
        self.device = device
        self.l2_normalize = l2_normalize

        self.processor = CLIPImageProcessor.from_pretrained(model_id, token=hf_token)
        self.model = CLIPVisionModelWithProjection.from_pretrained(model_id, token=hf_token).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._dim = int(self.model.config.projection_dim)

    @property
    def dim(self) -> int:
        return self._dim

    def param_memory_mb(self) -> float:
        return _torch_param_mb(self.model)

    def extract(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)

        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch_imgs = [to_clean_rgb(im) for im in images[start : start + batch_size]]
                inputs = self.processor(images=batch_imgs, return_tensors="pt").to(self.device)
                out = self.model(**inputs)
                emb = _unwrap_tensor_output(out, ("image_embeds", "pooler_output"))
                if self.l2_normalize:
                    emb = F.normalize(emb, p=2, dim=-1)
                chunks.append(emb.detach().cpu().numpy().astype(np.float32))
        return np.vstack(chunks)


class DINOv2ImageExtractor(FeatureExtractor):
    """Frozen DINOv2 Vision Transformer image encoder (CLS or mean patch pooling)."""

    def __init__(
        self,
        model_id: str,
        pooling: str = "cls",
        device: str = "cpu",
        hf_token: str | None = None,
        l2_normalize: bool = True,
        method_id: str = "M5_DINOv2_ViTB14",
        display_name: str = "DINOv2 ViT-B/14 (CLS)",
        default_metric: str = "cosine",
        shared_backbone: tuple[Any, Any] | None = None,
    ) -> None:
        from transformers import AutoImageProcessor, AutoModel

        if pooling not in {"cls", "mean_patch"}:
            raise ValueError(f"Unsupported DINOv2 pooling: {pooling}")
        self.method_id = method_id
        self.display_name = display_name
        self.default_metric = default_metric
        self.pooling = pooling
        self.device = device
        self.l2_normalize = l2_normalize

        if shared_backbone is not None:
            self.processor, self.model = shared_backbone
        else:
            self.processor = AutoImageProcessor.from_pretrained(model_id, token=hf_token)
            self.model = AutoModel.from_pretrained(model_id, token=hf_token).to(device)
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
        self._dim = int(self.model.config.hidden_size)
        self._num_registers = int(getattr(self.model.config, "num_register_tokens", 0) or 0)

    @property
    def dim(self) -> int:
        return self._dim

    def param_memory_mb(self) -> float:
        return _torch_param_mb(self.model)

    def extract(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        if not images:
            return np.empty((0, self.dim), dtype=np.float32)

        chunks: list[np.ndarray] = []
        patch_start = 1 + self._num_registers
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch_imgs = [to_clean_rgb(im) for im in images[start : start + batch_size]]
                inputs = self.processor(images=batch_imgs, return_tensors="pt").to(self.device)
                outputs = self.model(**inputs)
                tokens = outputs.last_hidden_state
                if self.pooling == "cls":
                    emb = tokens[:, 0]
                else:
                    emb = tokens[:, patch_start:].mean(dim=1)
                if self.l2_normalize:
                    emb = F.normalize(emb, p=2, dim=-1)
                chunks.append(emb.detach().cpu().numpy().astype(np.float32))
        return np.vstack(chunks)


def build_base_extractors(
    cfg: RuntimeConfig,
    include_deep_models: bool = True,
    include_dinov2_ablation: bool = True,
) -> dict[str, FeatureExtractor]:
    """Instantiate M1..M5 (+ optional DINOv2 mean-patch ablation) from configuration."""
    f_cfg = cfg.raw["features"]
    hsv_cfg = f_cfg["hsv"]
    lbp_cfg = f_cfg["lbp"]
    bins = tuple(hsv_cfg["global_bins"])
    grid = tuple(hsv_cfg["spatial_grid"])
    bins_label = "x".join(str(b) for b in bins)
    grid_label = "x".join(str(g) for g in grid)

    extractors: dict[str, FeatureExtractor] = {
        "M1_HSV_Global": HSVHistogramExtractor(
            method_id="M1_HSV_Global",
            display_name=f"M1: HSV Global ({bins_label})",
            bins=bins,
            grid=(1, 1),
            image_size=tuple(hsv_cfg["image_size"]),
            default_metric=hsv_cfg["default_metric"],
        ),
        "M2_HSV_Spatial": HSVHistogramExtractor(
            method_id="M2_HSV_Spatial",
            display_name=f"M2: HSV Spatial ({grid_label})",
            bins=bins,
            grid=grid,
            image_size=tuple(hsv_cfg["image_size"]),
            default_metric=hsv_cfg["default_metric"],
        ),
        "M3_LBP": LBPExtractor(
            method_id="M3_LBP",
            display_name=f"M3: LBP ({lbp_cfg['method']}, P={lbp_cfg['n_points']}, R={lbp_cfg['radius']})",
            radius=lbp_cfg["radius"],
            n_points=lbp_cfg["n_points"],
            method=lbp_cfg["method"],
            image_size=tuple(lbp_cfg["image_size"]),
            default_metric=lbp_cfg["metric"],
        ),
    }

    if include_deep_models:
        clip_cfg = f_cfg["clip"]
        dino_cfg = f_cfg["dinov2"]
        extractors["M4_CLIP_ViTB32"] = CLIPImageExtractor(
            model_id=clip_cfg["model_id"],
            device=cfg.device,
            hf_token=cfg.hf_token,
            l2_normalize=clip_cfg["l2_normalize"],
            default_metric=clip_cfg["metric"],
        )
        dino_primary = DINOv2ImageExtractor(
            model_id=dino_cfg["model_id"],
            pooling=dino_cfg["pooling"],
            device=cfg.device,
            hf_token=cfg.hf_token,
            l2_normalize=dino_cfg["l2_normalize"],
            display_name=f"M5: DINOv2 ({dino_cfg['pooling'].upper()})",
            default_metric=dino_cfg["metric"],
        )
        extractors["M5_DINOv2_ViTB14"] = dino_primary
        if include_dinov2_ablation and dino_cfg.get("ablation_pooling"):
            ab_pool = dino_cfg["ablation_pooling"]
            extractors["M5b_DINOv2_MeanPatch"] = DINOv2ImageExtractor(
                model_id=dino_cfg["model_id"],
                pooling=ab_pool,
                device=cfg.device,
                hf_token=cfg.hf_token,
                l2_normalize=dino_cfg["l2_normalize"],
                method_id="M5b_DINOv2_MeanPatch",
                display_name=f"M5b: DINOv2 ({ab_pool})",
                default_metric=dino_cfg["metric"],
                shared_backbone=(dino_primary.processor, dino_primary.model),
            )

    return extractors
