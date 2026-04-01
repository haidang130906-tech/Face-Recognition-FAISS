# Real-time Face Recognition with FAISS Vector Database

Dự án nhận diện khuôn mặt thực tế ảo (Real-time) sử dụng thư viện **face_recognition** để trích xuất đặc trưng và **FAISS** (Facebook AI Similarity Search) để tối ưu hóa tốc độ tìm kiếm.

## 1. Tính năng nổi bật

- **Tốc độ cực nhanh:** Sử dụng Vector Database (FAISS) thay vì vòng lặp truyền thống, cho phép mở rộng lên hàng nghìn khuôn mặt.
- **Bền vững:** Tự động lưu trữ đặc trưng khuôn mặt vào file `.index` để tái sử dụng mà không cần mã hóa lại ảnh.
- **Độ chính xác cao:** Dựa trên mô hình ResNet-34 pre-trained.

## 2. Cấu trúc thư mục

- `data/`: Chứa ảnh các thành viên (Định dạng: `Ten_Nguoi.jpg`).
- `model/`: Lưu trữ file `face_db.index` (Vector) và `face_db.index.names` (Danh sách tên).
- `main.py`: Mã nguồn chính xử lý luồng nhận diện.

## 3. Hướng dẫn cài đặt

1. **Khởi tạo môi trường ảo:**
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
