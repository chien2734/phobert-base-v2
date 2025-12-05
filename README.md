<h1> Trợ Lý Phân Loại Cảm Xúc Tiếng Việt (Vietnamese Sentiment Assistant) 🤖 </h1>

Đồ án môn học: **Seminar Chuyên đề** Sinh viên thực hiện: **Bùi Đức Chiến** - MSSV: **3122410039**

## 1. Giới thiệu 📝
Dự án này là một ứng dụng Desktop (Web-based) chạy độc lập, sử dụng mô hình ngôn ngữ Transformer (PhoBERT) để phân tích và phân loại cảm xúc của các câu văn bản tiếng Việt.

Hệ thống có khả năng nhận diện 3 trạng thái cảm xúc chính:

* 🟢 POSITIVE (Tích cực)

* 🔴 NEGATIVE (Tiêu cực)

* 🟡 NEUTRAL (Trung tính)

Ứng dụng hướng tới việc hỗ trợ các doanh nghiệp hoặc cá nhân phân tích nhanh phản hồi khách hàng, bình luận mạng xã hội một cách tự động.

## 2. Tính năng chính ✨
* Phân tích cảm xúc: Nhập câu tiếng Việt và nhận kết quả phân loại tức thì cùng độ tin cậy (Confidence Score).

* Xử lý ngôn ngữ tự nhiên (NLP):

  * Tự động chuẩn hóa văn bản.

  * Tách từ tiếng Việt (Word Segmentation) sử dụng thư viện underthesea.

  * Xử lý tốt các câu viết tắt, không dấu, teencode cơ bản.

* Kiểm soát lỗi: Cảnh báo khi người dùng nhập câu quá ngắn hoặc rỗng.

* Lưu trữ lịch sử: Tự động lưu kết quả phân tích vào cơ sở dữ liệu SQLite cục bộ (sentiments.db).

* Test Suite: Chức năng tự động chạy kiểm thử trên bộ 10 câu mẫu để đánh giá độ chính xác của mô hình.

## 3. Công nghệ sử dụng 🛠
* Ngôn ngữ: Python

* Giao diện (GUI): Streamlit

* Mô hình AI: Hugging Face Transformers, VinAI PhoBERT

* Xử lý tiếng Việt: Underthesea

* Cơ sở dữ liệu: SQLite3

## 4. Yêu cầu hệ thống & Cài đặt ⚙️
**Yêu cầu phần cứng**
* RAM: Tối thiểu 4GB (Khuyến nghị 8GB).

* Dung lượng ổ cứng: Trống ít nhất 1GB (để lưu model).

**Các bước cài đặt**
**Bước 1**: Tải mã nguồn Tải thư mục dự án về máy tính và giải nén.

**Bước 2**: Cài đặt thư viện phụ thuộc Mở Terminal (hoặc Command Prompt/PowerShell) tại thư mục dự án và chạy lệnh:

  `pip install streamlit transformers torch underthesea pandas accelerate`

**Bước 3**: Chuẩn bị Model (Offline Mode) Đảm bảo bạn đã tải bộ model PhoBERT về máy. Cấu trúc thư mục model cần có các file:

* config.json

* model.safetensors (hoặc pytorch_model.bin)

* vocab.txt

* tokenizer.json

**Bước 4**: Cấu hình đường dẫn Mở file app.py, tìm dòng sau và sửa lại đường dẫn trỏ đến thư mục model trên máy của bạn:
  # Sửa đường dẫn này thành nơi bạn lưu model
  `MODEL_PATH = r"C:\Đường\Dẫn\Tới\Thu_Muc\Model_Cua_Ban"`

## 5. Hướng dẫn chạy ứng dụng 🚀
Tại thư mục dự án, chạy lệnh sau trong Terminal:
  `streamlit run app.py`

Trình duyệt sẽ tự động mở địa chỉ `http://localhost:8501`.

* **Nhập liệu:** Gõ câu tiếng Việt vào ô trống.

* **Phân tích:** Nhấn nút "Phân loại cảm xúc".

* **Xem kết quả:** Nhãn cảm xúc và điểm số sẽ hiện ở cột bên phải.

* **Kiểm tra:** Mở mục "Kiểm tra độ chính xác" ở dưới cùng để chạy Test Suite.

## 6. Cấu trúc thư mục 📂
    Do_An_Sentiment/
    ├── app.py                # File mã nguồn chính
    ├── sentiments.db         # Cơ sở dữ liệu (Tự tạo khi chạy app)
    ├── requirements.txt      # Danh sách thư viện
    ├── README.md             # Hướng dẫn sử dụng
    └── phobert-base-v2/      # Thư mục chứa Model Offline
        ├── config.json
        ├── model.safetensors
        ├── vocab.txt
        └── ...

## 7. Xử lý lỗi thường gặp (Troubleshooting) 🔧
* Lỗi OS Error 1455 (Page file too small):

  * Nguyên nhân: Máy thiếu RAM khi load model nặng.

  * Khắc phục: Tăng dung lượng Ram ảo (Virtual Memory) trên Windows hoặc đóng bớt các ứng dụng khác.

* Lỗi ModuleNotFoundError:

    * Khắc phục: Chạy lại lệnh pip install ... để cài thư viện còn thiếu.

## 8. Kết quả thực nghiệm 📊
* Độ chính xác (Accuracy): 100% trên tập dữ liệu kiểm thử (10 câu).

* Thời gian phản hồi: < 0.1s/câu (trên CPU).
