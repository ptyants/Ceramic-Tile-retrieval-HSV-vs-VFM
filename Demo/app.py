"""Streamlit CBIR Demo for Ceramic Tile & Surface Retrieval (HSV vs CLIP & DINOv2)."""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

from PIL import Image, ImageEnhance
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.datasets import load_and_prepare_dataset
from src.features import build_base_extractors, extract_records_multi
from src.query_demo import rank_single_query

TEST_INPUT_DIR = Path(__file__).resolve().parent / "test_inputs"

METHOD_TITLES = {
    "M1_HSV_Global_bhattacharyya": "M1: HSV Global (Bhattacharyya)",
    "M1_HSV_Global_correlation": "M1: HSV Global (Correlation)",
    "M4_CLIP_ViTB32": "M4: OpenAI CLIP ViT-B/32 (Frozen)",
    "M5_DINOv2_ViTB14": "M5: Meta DINOv2 ViT-B/14 (Frozen)",
}


@st.cache_resource(show_spinner="Đang nạp cấu hình và các mô hình (HSV, CLIP, DINOv2)...")
def load_models_and_cfg():
    cfg = load_config(ROOT / "configs" / "experiment_config.yaml")
    exts_all = build_base_extractors(cfg, include_deep_models=True)
    extractors = {
        k: v
        for k, v in exts_all.items()
        if k in ("M1_HSV_Global", "M4_CLIP_ViTB32", "M5_DINOv2_ViTB14")
    }
    return cfg, extractors


@st.cache_resource(show_spinner="Đang trích xuất đặc trưng thư viện ảnh Test...")
def load_gallery_bundle(dataset_key: str):
    cfg, extractors = load_models_and_cfg()
    ds = load_and_prepare_dataset(dataset_key, cfg)
    gallery_feats = extract_records_multi(extractors, ds.test.gallery, batch_size=cfg.batch_size)
    return ds, gallery_feats


def load_sample_labels() -> dict[str, dict[str, str]]:
    lbl_path = TEST_INPUT_DIR / "labels.csv"
    out: dict[str, dict[str, str]] = {}
    if lbl_path.exists():
        with lbl_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[row["filename"]] = row
    return out


def apply_condition(img: Image.Image, cond: str) -> Image.Image:
    if cond == "Sáng +35%":
        return ImageEnhance.Brightness(img).enhance(1.35)
    if cond == "Tối -35%":
        return ImageEnhance.Brightness(img).enhance(0.65)
    if cond == "Xoay 15°":
        return img.rotate(15, resample=Image.Resampling.BILINEAR)
    if cond == "Xoay 45°":
        return img.rotate(45, resample=Image.Resampling.BILINEAR)
    return img


def main() -> None:
    st.set_page_config(
        page_title="CBIR Gạch Men — HSV vs CLIP & DINOv2",
        page_icon="🧱",
        layout="wide",
    )
    st.title("🧱 Demo Truy Xuất Ảnh Mẫu Gạch Men / Bề Mặt (CBIR)")
    st.caption("Đối chiếu lược đồ màu HSV (Lab 3 · OpenCV) với mô hình nền đóng băng CLIP ViT-B/32 và DINOv2 ViT-B/14")

    cfg, extractors = load_models_and_cfg()
    sample_labels = load_sample_labels()
    sample_files = sorted([p.name for p in TEST_INPUT_DIR.glob("*.jpg")])

    with st.sidebar:
        st.header("⚙️ Cấu hình truy vấn")
        dataset_key = st.selectbox(
            "Thư viện ảnh Test (Gallery)",
            options=["dtd", "kth_tips2b"],
            format_func=lambda k: "DTD Test (924 ảnh bề mặt)" if k == "dtd" else "KTH-TIPS2-b Test (836 ảnh vật liệu)",
        )
        input_mode = st.radio(
            "Nguồn ảnh truy vấn",
            options=["Ảnh mẫu từ Demo/test_inputs", "Tải ảnh từ máy"],
        )

        selected_file = None
        uploaded_file = None
        if input_mode == "Ảnh mẫu từ Demo/test_inputs":
            selected_file = st.selectbox("Chọn ảnh gạch/bề mặt mẫu", options=sample_files)
        else:
            uploaded_file = st.file_uploader("Tải lên ảnh gạch men (.jpg, .png)", type=["jpg", "jpeg", "png", "webp"])

        cond = st.selectbox(
            "Mô phỏng điều kiện chụp",
            options=["Thường (Ảnh gốc)", "Sáng +35%", "Tối -35%", "Xoay 15°", "Xoay 45°"],
        )
        top_k = st.slider("Số lượng kết quả Top-K", min_value=3, max_value=10, value=5)

    ds, gallery_feats = load_gallery_bundle(dataset_key)

    query_img: Image.Image | None = None
    query_label = "unknown"
    query_name = ""
    if uploaded_file is not None:
        query_img = Image.open(uploaded_file).convert("RGB")
        query_name = uploaded_file.name
        query_label = Path(uploaded_file.name).stem
    elif selected_file is not None:
        query_img = Image.open(TEST_INPUT_DIR / selected_file).convert("RGB")
        query_name = selected_file
        query_label = sample_labels.get(selected_file, {}).get("identity", Path(selected_file).stem)

    if query_img is None:
        st.info("Hãy chọn một ảnh mẫu ở thanh bên trái hoặc tải ảnh lên để bắt đầu.")
        return

    proc_img = apply_condition(query_img, cond)

    col_q1, col_q2 = st.columns([1, 2.6])
    with col_q1:
        st.subheader("Ảnh truy vấn (Query)")
        st.image(proc_img, caption=f"{query_name} | Nhãn: {query_label} | {cond}", use_container_width=True)
    with col_q2:
        st.subheader("Thông tin thư viện đối chiếu")
        st.markdown(
            f"- **Tập thư viện**: `{dataset_key}` ({len(ds.test.gallery)} ảnh)\n"
            f"- **Điều kiện đầu vào**: `{cond}`\n"
            f"- **Số kết quả trả về**: `Top-{top_k}` kèm độ tương đồng `sim` và khoảng cách `d = 1 - sim`"
        )
        run_btn = st.button("🔍 Chạy truy xuất & So sánh phương pháp", type="primary", use_container_width=True)

    if "last_result" not in st.session_state or run_btn:
        t0 = time.perf_counter()
        rankings = rank_single_query(
            proc_img,
            ds.test.gallery,
            extractors,
            top_k=top_k,
            gallery_feats=gallery_feats,
            batch_size=cfg.batch_size,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st.session_state["last_result"] = (rankings, elapsed_ms, query_name, query_label, cond, dataset_key)

    rankings, elapsed_ms, r_name, r_lbl, r_cond, r_ds = st.session_state["last_result"]
    st.success(f"Hoàn tất truy xuất `{r_name}` trên `{r_ds}` ({r_cond}) trong **{elapsed_ms:.1f} ms**.")

    # Summary comparison table
    summary_rows = []
    for m_key, hits in rankings.items():
        correct_cnt = sum(1 for h in hits if h["identity"] == r_lbl)
        top1_ok = hits[0]["identity"] == r_lbl if hits else False
        summary_rows.append({
            "Phương pháp": METHOD_TITLES.get(m_key, m_key),
            "Top-1 Đúng": "✅ Đúng" if top1_ok else "❌ Sai",
            f"Số ảnh đúng trong Top-{len(hits)}": f"{correct_cnt}/{len(hits)}",
            "Sim #1": f"{hits[0]['similarity']:.4f}",
            "Khoảng cách d #1": f"{hits[0]['distance']:.4f}",
        })
    st.subheader("📊 Bảng tổng hợp kết quả theo phương pháp")
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.subheader(f"🖼️ Danh sách Top-{top_k} ảnh giống nhất")
    for m_key, hits in rankings.items():
        st.markdown(f"#### {METHOD_TITLES.get(m_key, m_key)}")
        cols = st.columns(top_k)
        for idx, hit in enumerate(hits):
            gr = ds.test.gallery[hit["gallery_index"]]
            ok = hit["identity"] == r_lbl
            badge = "✅ ĐÚNG" if ok else "❌ SAI"
            with cols[idx]:
                st.image(gr.load_rgb(), use_container_width=True)
                st.markdown(
                    f"**#{hit['rank']} {badge}**  \n"
                    f"`{hit['identity']}`  \n"
                    f"sim = `{hit['similarity']:.4f}`  \n"
                    f"d = `{hit['distance']:.4f}`"
                )


if __name__ == "__main__":
    main()
