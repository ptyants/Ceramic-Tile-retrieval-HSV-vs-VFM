# Demo Streamlit — Truy xuất ảnh mẫu gạch men / bề mặt (CBIR)

Ứng dụng web tương tác sử dụng trực tiếp các hàm xử lý dữ liệu, trích xuất đặc trưng và đối sánh từ thư mục `src/` (`src.config`, `src.datasets`, `src.features`, `src.query_demo`).

## 1. Ảnh đầu vào mẫu (`Demo/test_inputs/`)
Gồm 5 ảnh bề mặt tương đồng gạch men có tỷ lệ truy xuất đúng cao được trích từ tập Test thực tế (`DTD` & `KTH-TIPS2-b`), kèm nhãn đối chiếu tại `Demo/test_inputs/labels.csv`:
- `01_gach_caro_chequered.jpg` (`dtd`, `chequered`, query `#59`)
- `02_gach_ranh_lat_grooved.jpg` (`dtd`, `grooved`, query `#270`)
- `03_gach_nut_cracked.jpg` (`dtd`, `cracked`, query `#120`)
- `04_gach_duc_lo_perforated.jpg` (`dtd`, `perforated`, query `#313`)
- `05_vat_lieu_ban_cork_kth.jpg` (`kth_tips2b`, `cork/sample_d`, query `#96`)

## 2. Chạy ứng dụng Demo
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run Demo/app.py
```
