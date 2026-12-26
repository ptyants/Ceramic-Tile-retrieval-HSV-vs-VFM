# CBIR Benchmark: HSV vs. CLIP vs. DINOv2 (Đề tài 1a – Truy xuất mẫu gạch men / bề mặt)

Hệ thống thực nghiệm **Content-Based Image Retrieval (CBIR)** đối chiếu lược đồ màu **HSV (`cv2.compareHist`)** với đặc trưng mô hình nền đóng băng (**CLIP ViT-B/32**, **DINOv2 ViT-B/14**) và cấu hình kết hợp muộn (*late fusion*), phục vụ tiểu luận môn học hệ thống thị giác máy tính.

## 1. Môi trường và phiên bản thư viện kiểm chứng
- **Python**: `3.11.9` (`.venv`)
- **OpenCV**: `opencv-python-headless 5.1.0.95`
- **Deep Learning & HF**: `torch 2.14.1+cu126` (CUDA), `transformers 5.27.0`, `datasets 5.2.0`
- **Tìm kiếm & Xử lý ảnh**: `faiss-cpu 1.16.1`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `scikit-image >= 0.22.0`, `Pillow >= 10.2.0`

## 2. Cấu trúc thư mục
Có thể sửa lại config để phù hợp với cấu hình máy trong file `configs/experiment_config.yaml`
- `configs/experiment_config.yaml`: Cấu hình đầy đủ (`run_mode: "full"`, cache HF, splits, hyperparameters, robustness, efficiency).
- `src/`: Thư viện Python (`config.py`, `datasets.py`, `features.py`, `metrics.py`, `retrieval.py`, `robustness.py`, `efficiency.py`, `pipeline.py`, `query_demo.py`, `export_tile_tables.py`).
- `Demo/`: Giao diện web tương tác Streamlit (`app.py`), bộ `5` ảnh mẫu đầu vào từ tập Test (`test_inputs/` + `labels.csv`) và video quay màn hình thao tác thực tế (`demo_gachmen_cbir.mp4`).
- `notebooks/CBIR_HSV_CLIP_DINOv2_Pipeline.ipynb`: Notebook điều khiển toàn bộ quy trình Train → Val → Test → Robustness → Efficiency.
- `outputs/full/`: Các tệp CSV và JSON kết quả chính (`test_results.csv`, `val_results.csv`, `robustness_results.csv`, `efficiency_results.csv`, `hsv_calibration.csv`, `hsv_comparehist_test.csv`, `tile_proxy_normal_vs_hard.csv`, `experiment_report.json`).
- `tests/test_pipeline.py`: Bộ kiểm thử đơn vị (`pytest`).

## 3. Quy ước lưu trữ mô hình & dữ liệu
- HuggingFace models & datasets (`HF_HOME`): `A:\System_libSave\huggingface`
- Datasets ngoài (`KTH-TIPS2-b`): `A:\System_libSave`
- Artifacts/calibration: `A:\System_libSave\OutModel`
- Token HuggingFace đọc từ `.env` (`huggingfaceAccessToken`).

## 4. Hướng dẫn cài đặt, chạy và tái lập kết quả
```powershell
# 1. Kích hoạt virtualenv và cài đặt gói phụ thuộc
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Chạy kiểm thử đơn vị
pytest tests -v

# 3. Tái tạo toàn bộ bảng kết quả Full Run -> outputs/full/*.csv
python -c "from pathlib import Path; from src.config import load_config; from src.pipeline import run_experiment_pipeline; run_experiment_pipeline(load_config(Path('configs/experiment_config.yaml')))"

# 4. Tái tạo 3 bảng CSV bổ sung cho tiểu luận gạch men (Bảng 8, 9, 11)
python -m src.export_tile_tables

# 5. Minh họa truy vấn 1 ảnh -> Top-5 ảnh giống nhất kèm độ tương đồng & khoảng cách
python -m src.query_demo --dataset dtd --query-index 39 --top-k 5

# 6. Chạy giao diện web tương tác Streamlit Demo (truy vấn trực tiếp 5 ảnh mẫu hoặc tải ảnh mới)
streamlit run Demo/app.py
```
