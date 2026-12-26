"""Dataset ingestion, deduplication, and leakage-free Train/Val/Test query-gallery splits."""

from __future__ import annotations

import hashlib
import random
import re
import shutil
import tarfile
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from src.config import RuntimeConfig


def to_clean_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL image safely to RGB, compositing transparent alpha onto white."""
    if img.mode == "RGB":
        return img.copy() if getattr(img, "fp", None) is not None else img
    if img.mode in {"RGBA", "LA"} or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")


@dataclass
class ImageRecord:
    """Single image entry with lazy loader and identity metadata."""

    uid: str
    identity: str
    group: str | None
    loader: Callable[[], Image.Image]

    def load_rgb(self) -> Image.Image:
        img = self.loader()
        return to_clean_rgb(img)


@dataclass
class RetrievalSplit:
    """Query and gallery sets for one evaluation split (train, val, or test)."""

    name: str
    query: list[ImageRecord]
    gallery: list[ImageRecord]

    def summary(self) -> dict[str, Any]:
        q_counts = Counter(r.identity for r in self.query)
        g_counts = Counter(r.identity for r in self.gallery)
        rel_per_q = [g_counts[r.identity] for r in self.query]
        return {
            "split": self.name,
            "num_identities": len(set(q_counts.keys()) | set(g_counts.keys())),
            "num_query": len(self.query),
            "num_gallery": len(self.gallery),
            "avg_relevant_per_query": round(sum(rel_per_q) / max(1, len(rel_per_q)), 2),
        }


@dataclass
class PreparedDataset:
    """Complete dataset bundle with full metadata and disjoint Train/Val/Test splits."""

    key: str
    display_name: str
    domain: str
    source_desc: str
    raw_total_images: int
    raw_total_identities: int
    qualifying_identities: int
    selected_identities: int
    dedup_removed: int
    train: RetrievalSplit
    val: RetrievalSplit
    test: RetrievalSplit

    def get_split(self, name: str) -> RetrievalSplit:
        return getattr(self, name)

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "dataset_key": self.key,
            "display_name": self.display_name,
            "domain": self.domain,
            "source": self.source_desc,
            "raw_total_images": self.raw_total_images,
            "raw_total_identities": self.raw_total_identities,
            "qualifying_identities": self.qualifying_identities,
            "selected_identities": self.selected_identities,
            "dedup_removed": self.dedup_removed,
            "splits": {
                "train": self.train.summary(),
                "val": self.val.summary(),
                "test": self.test.summary(),
            },
        }


def load_and_prepare_dataset(ds_key: str, cfg: RuntimeConfig) -> PreparedDataset:
    """Load dataset from HuggingFace or external archive and build Train/Val/Test splits."""
    ds_cfg = cfg.raw["datasets"][ds_key]
    source = ds_cfg["source"]

    if source == "huggingface":
        records, raw_total, source_desc = _load_hf_records(ds_key, ds_cfg, cfg)
    elif source == "url_tar":
        records, raw_total, source_desc = _load_kth_tar_records(ds_key, ds_cfg, cfg)
    else:
        raise ValueError(f"Unsupported dataset source: {source}")

    return build_splits_from_records(
        ds_key=ds_key,
        ds_cfg=ds_cfg,
        records=records,
        raw_total_images=raw_total,
        source_desc=source_desc,
        cfg=cfg,
    )


def _build_single_split(
    split_name: str,
    split_ids: list[str],
    by_id: dict[str, list[ImageRecord]],
    seen_hashes: set[str],
    max_per_id: int | None,
    query_ratio: float,
    min_imgs: int,
    dedup: bool,
    rng: random.Random,
) -> tuple[RetrievalSplit, int]:
    """Deduplicate per identity and split into non-overlapping query and gallery pools."""
    queries: list[ImageRecord] = []
    gallery: list[ImageRecord] = []
    removed = 0

    def _commit_clean_pool(pool_clean: list[ImageRecord]) -> None:
        # Skip identity if deduplication reduced available unique images below minimum threshold
        if len(pool_clean) < max(3, min_imgs - 1):
            return
        n = len(pool_clean)
        n_query = max(1, min(n - 2, round(n * query_ratio)))
        queries.extend(pool_clean[:n_query])
        gallery.extend(pool_clean[n_query:])

    shuffled_pools: list[tuple[str, list[ImageRecord]]] = []
    for ident in split_ids:
        pool = list(by_id[ident])
        rng.shuffle(pool)
        shuffled_pools.append((ident, pool))

    if dedup and max_per_id is None and len(shuffled_pools) >= 16:
        with ThreadPoolExecutor(max_workers=8) as executor:
            idx = 0
            while idx < len(shuffled_pools):
                chunk_pools: list[list[ImageRecord]] = []
                flat_recs: list[ImageRecord] = []
                while idx < len(shuffled_pools) and len(flat_recs) < 256:
                    _, pool = shuffled_pools[idx]
                    chunk_pools.append(pool)
                    flat_recs.extend(pool)
                    idx += 1
                hashes = list(executor.map(_hash_image_record, flat_recs))
                pos = 0
                for pool in chunk_pools:
                    clean_pool: list[ImageRecord] = []
                    for rec in pool:
                        h = hashes[pos]
                        pos += 1
                        if h in seen_hashes:
                            removed += 1
                            continue
                        seen_hashes.add(h)
                        clean_pool.append(rec)
                    _commit_clean_pool(clean_pool)
        return RetrievalSplit(name=split_name, query=queries, gallery=gallery), removed

    for _, pool in shuffled_pools:
        clean_pool = []
        for rec in pool:
            if max_per_id is not None and len(clean_pool) >= int(max_per_id):
                break
            if dedup:
                h = _hash_image_record(rec)
                if h in seen_hashes:
                    removed += 1
                    continue
                seen_hashes.add(h)
            clean_pool.append(rec)
        _commit_clean_pool(clean_pool)

    return RetrievalSplit(name=split_name, query=queries, gallery=gallery), removed


def build_splits_from_records(
    ds_key: str,
    ds_cfg: dict[str, Any],
    records: list[ImageRecord],
    raw_total_images: int,
    source_desc: str,
    cfg: RuntimeConfig,
) -> PreparedDataset:
    """Group by identity, sample for pilot/full mode, deduplicate, and split Train/Val/Test."""
    splits_cfg = cfg.raw["splits"]
    exp_cfg = cfg.raw["experiment"]
    rng = random.Random(cfg.seed)

    min_imgs = int(splits_cfg["min_images_per_id"])
    query_ratio = float(splits_cfg["query_ratio"])
    dedup = bool(splits_cfg["deduplicate_exact"])

    is_pilot = cfg.run_mode == "pilot"
    max_ids = exp_cfg["pilot_max_identities"] if is_pilot else exp_cfg["full_max_identities"]
    max_per_id = exp_cfg["pilot_max_images_per_id"] if is_pilot else exp_cfg["full_max_images_per_id"]

    by_id: dict[str, list[ImageRecord]] = defaultdict(list)
    id_to_group: dict[str, str | None] = {}
    for rec in records:
        by_id[rec.identity].append(rec)
        id_to_group[rec.identity] = rec.group

    raw_total_ids = len(by_id)
    qualifying = sorted([k for k, v in by_id.items() if len(v) >= min_imgs])
    if len(qualifying) < 3:
        raise RuntimeError(
            f"Dataset {ds_key} has only {len(qualifying)} qualifying identities (need >= 3 for train/val/test)."
        )

    selected_ids = _select_identities(qualifying, id_to_group, max_ids, rng)
    train_ids, val_ids, test_ids = _partition_identities(
        selected_ids=selected_ids,
        id_to_group=id_to_group,
        train_ratio=float(splits_cfg["train_ratio"]),
        val_ratio=float(splits_cfg["val_ratio"]),
        rng=rng,
    )

    seen_hashes: set[str] = set()
    dedup_removed = 0

    built: dict[str, RetrievalSplit] = {}
    for s_name, s_ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        sp, rm = _build_single_split(
            s_name, s_ids, by_id, seen_hashes, max_per_id, query_ratio, min_imgs, dedup, rng
        )
        dedup_removed += rm
        if not sp.query or not sp.gallery:
            raise RuntimeError(f"Dataset {ds_key} produced empty {sp.name} query/gallery split.")
        built[s_name] = sp

    actual_ids_count = sum(sp.summary()["num_identities"] for sp in built.values())
    return PreparedDataset(
        key=ds_key,
        display_name=ds_cfg["display_name"],
        domain=ds_cfg["domain"],
        source_desc=source_desc,
        raw_total_images=raw_total_images,
        raw_total_identities=raw_total_ids,
        qualifying_identities=len(qualifying),
        selected_identities=actual_ids_count,
        dedup_removed=dedup_removed,
        train=built["train"],
        val=built["val"],
        test=built["test"],
    )


def _select_identities(
    qualifying: list[str],
    id_to_group: dict[str, str | None],
    max_ids: int | None,
    rng: random.Random,
) -> list[str]:
    if max_ids is None or len(qualifying) <= int(max_ids):
        return list(qualifying)

    target = int(max_ids)
    groups = defaultdict(list)
    for ident in qualifying:
        groups[id_to_group.get(ident)].append(ident)

    if len(groups) <= 1:
        pool = list(qualifying)
        rng.shuffle(pool)
        return sorted(pool[:target])

    for g_list in groups.values():
        rng.shuffle(g_list)
    selected: list[str] = []
    group_keys = sorted(groups.keys(), key=lambda x: str(x))
    idx = 0
    while len(selected) < target:
        added = False
        for gk in group_keys:
            if idx < len(groups[gk]) and len(selected) < target:
                selected.append(groups[gk][idx])
                added = True
        if not added:
            break
        idx += 1
    return sorted(selected)


def _partition_identities(
    selected_ids: list[str],
    id_to_group: dict[str, str | None],
    train_ratio: float,
    val_ratio: float,
    rng: random.Random,
) -> tuple[list[str], list[str], list[str]]:
    """Partition identities disjointly into Train/Val/Test, stratified when group sizes >= 3."""
    groups = defaultdict(list)
    for ident in selected_ids:
        groups[id_to_group.get(ident)].append(ident)

    can_stratify = len(groups) > 1 and all(len(v) >= 3 for v in groups.values())
    train_ids, val_ids, test_ids = [], [], []

    buckets = groups.values() if can_stratify else [list(selected_ids)]
    for bucket in buckets:
        b = list(bucket)
        rng.shuffle(b)
        n = len(b)
        n_train = max(1, round(n * train_ratio))
        n_val = max(1, round(n * val_ratio))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train_ids.extend(b[:n_train])
        val_ids.extend(b[n_train : n_train + n_val])
        test_ids.extend(b[n_train + n_val :])

    return sorted(train_ids), sorted(val_ids), sorted(test_ids)


def _hash_image_record(rec: ImageRecord) -> str:
    img = rec.load_rgb()
    h = hashlib.md5()
    h.update(f"{img.size[0]}x{img.size[1]}:".encode("ascii"))
    h.update(img.tobytes())
    return h.hexdigest()


def _load_hf_records(
    ds_key: str,
    ds_cfg: dict[str, Any],
    cfg: RuntimeConfig,
) -> tuple[list[ImageRecord], int, str]:
    from datasets import concatenate_datasets, load_dataset

    repo_id = ds_cfg["repo_id"]
    id_col = ds_cfg["identity_col"]
    img_col = ds_cfg["image_col"]
    strat_col = ds_cfg.get("stratify_col")

    is_pilot = cfg.run_mode == "pilot"
    pilot_files = ds_cfg.get("pilot_data_files")

    if is_pilot and pilot_files:
        ds = load_dataset(
            repo_id,
            data_files={"train": pilot_files},
            split="train",
            token=cfg.hf_token,
        )
        source_desc = f"HuggingFace ({repo_id}, pilot shard)"
    else:
        split_parts = [
            load_dataset(repo_id, split=sp, token=cfg.hf_token)
            for sp in ds_cfg["splits_to_combine"]
        ]
        ds = split_parts[0] if len(split_parts) == 1 else concatenate_datasets(split_parts)
        source_desc = f"HuggingFace ({repo_id})"

    id_vals = ds.data.column(id_col).to_pylist()
    strat_vals = (
        ds.data.column(strat_col).to_pylist()
        if strat_col and strat_col in ds.column_names
        else None
    )
    id_feature = ds.features.get(id_col)
    names = getattr(id_feature, "names", None)
    id_pattern = re.compile(ds_cfg["identity_regex"]) if ds_cfg.get("identity_regex") else None

    records: list[ImageRecord] = []
    for row_idx, raw_id in enumerate(id_vals):
        ident = names[raw_id] if (names is not None and isinstance(raw_id, int)) else str(raw_id)
        if id_pattern is not None:
            m = id_pattern.match(ident)
            if m:
                ident = m.group(1)
        group = str(strat_vals[row_idx]) if strat_vals is not None else None

        def _make_loader(dataset_ref=ds, i=row_idx, col=img_col) -> Callable[[], Image.Image]:
            return lambda: dataset_ref[i][col]

        records.append(
            ImageRecord(
                uid=f"{ds_key}_{row_idx}",
                identity=ident,
                group=group,
                loader=_make_loader(),
            )
        )

    return records, len(ds), source_desc


def _download_atomic(url: str, dest: Path, timeout: int = 120) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "CBIR-Research-Pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    part.replace(dest)


def _open_disk_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        im.load()
        return to_clean_rgb(im)


def _load_kth_tar_records(
    ds_key: str,
    ds_cfg: dict[str, Any],
    cfg: RuntimeConfig,
) -> tuple[list[ImageRecord], int, str]:
    target_dir = cfg.external_data_dir / ds_cfg["local_subdir"]
    target_dir.mkdir(parents=True, exist_ok=True)
    url = ds_cfg["url"]
    tar_path = target_dir / Path(url).name

    if not tar_path.exists():
        _download_atomic(url, tar_path)

    extract_marker = target_dir / ".extracted_ok"
    if not extract_marker.exists():
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(target_dir, filter="data")
        extract_marker.write_text("ok", encoding="utf-8")

    img_paths = sorted(
        p
        for p in target_dir.rglob("*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and p.parent.name.startswith("sample_")
    )
    records: list[ImageRecord] = []
    for idx, p in enumerate(img_paths):
        sample_dir = p.parent.name
        material_dir = p.parent.parent.name
        ident = f"{material_dir}/{sample_dir}"

        def _make_loader(path=p) -> Callable[[], Image.Image]:
            return lambda: _open_disk_rgb(path)

        records.append(
            ImageRecord(
                uid=f"{ds_key}_{idx}",
                identity=ident,
                group=material_dir,
                loader=_make_loader(),
            )
        )

    return records, len(records), f"External Archive ({url} -> {target_dir})"
