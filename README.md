# AI Translate — Dịch Văn Bản & Tài Liệu Đa Ngôn Ngữ (Công khai & Nội bộ)

Ứng dụng Web & API dịch thuật hai chiều (**Tiếng Việt ↔ Anh • Nhật • Hàn • Trung Giản thể • Trung Phồn thể • Pháp • Đức • Tây Ban Nha • Bồ Đào Nha • Ý • Nga • Indonesia • Thái • Lào • Khmer • Hindi • Ả Rập • Do Thái**) viết bằng **Python + FastAPI**, hỗ trợ cả **dịch văn bản thời gian thực (SSE Streaming)** và **dịch file tài liệu (`.pdf`, `.docx`, `.doc`) giữ nguyên bố cục, bảng biểu** kèm giao diện đối chiếu song song.

---

## Tính năng nổi bật

- **2 chế độ dịch rõ ràng & Hàng rào bảo mật PII (`PIIGuard`):**
  - **Công khai (`public`):** Sử dụng Cloud LLM (mặc định Google Gemini qua OpenAI-compatible API) cho tốc độ cao và văn phong tự nhiên; tự động fallback sang máy chủ Nội bộ nếu Cloud API gián đoạn.
  - **Nội bộ (`internal`):** Sử dụng LLM tự host trong mạng LAN/on-premise (Ollama / vLLM) — hỗ trợ song song **`TranslateGemma 12B`** (`translategemma:12b`, chuyên dịch bám sát nguyên tác) và **`Qwen3 14B`** (`qwen3:14b`, đa năng, văn phong mượt) để chọn nhanh và so sánh trực tiếp ngay trên giao diện; dữ liệu được xử lý 100% nội bộ.
  - **Tự động phát hiện dữ liệu nhạy cảm:** Dù đang ở chế độ Công khai, nếu văn bản hoặc bất kỳ trang nào trong file chứa Email, SĐT, CCCD/CMND, API Key/JWT, số thẻ tín dụng (Luhn) hoặc nhãn mật, hệ thống tự động khóa toàn bộ phiên dịch sang **Nội bộ**, tuyệt đối không gửi dữ liệu ra ngoài và không lưu lịch sử trình duyệt.
- **Dịch hai chiều & Chống sót chữ CJK tự động:**
  - Dịch linh hoạt 2 chiều giữa `vi`, `en`, `ja`, `ko`, `zh-CN`, `zh-TW`, `fr`, `de`, `es`, `pt`, `it`, `ru`, `id`, `th`, `lo`, `km`, `hi`, `ar`, `he` (có tự động nhận diện ngôn ngữ `auto` và cảnh báo khi chọn nhầm ngôn ngữ nguồn).
  - Chia nhỏ đoạn thông minh cho văn bản CJK kết hợp cơ chế tự phát hiện & hậu biên tập 2 tầng khi model để sót ký tự nguồn.
- **Dịch tài liệu giữ nguyên cấu trúc & Đối chiếu song song (`.pdf`, `.docx`, `.doc`):**
  - **PDF Hybrid (`Paddle PP-DocLayout-M` + `PyMuPDF` + `PaddleOCR`):** Dùng AI thị giác của Paddle (`PP-DocLayout-M`) nhận diện chính xác tọa độ khung đoạn văn, tiêu đề, bảng biểu và bảo vệ vùng công thức toán / biểu đồ / con dấu; kết hợp `PyMuPDF` trích xuất chữ vector giữ nguyên 100% khung bảng, màu chữ, cỡ chữ, căn lề từng cột (`left` / `center` / `right`); tự động kích hoạt `PaddleOCR` (`PP-OCRv5_mobile`) nếu gặp trang PDF Scan từ ảnh.
  - **Word (`python-docx`):** Giữ nguyên Heading, danh sách, định dạng in đậm/nghiêng/gạch chân/màu sắc inline, cấu trúc bảng (`colspan`, `rowspan`, tỷ lệ cột, bảng lồng nhau), ký tự canh cột `\t`, Header/Footer và tự chuyển đổi `.doc` cũ sang `.docx`.
  - **Giao diện đối chiếu trực quan:** Xem song song **Bản gốc ↔ Bản dịch** với cuộn đồng bộ tự động, highlight vị trí đoạn/ô tương ứng khi di chuột và chỉ tải file khi người dùng bấm **Tải xuống bản dịch**.

---

## Kiến trúc định tuyến

```mermaid
flowchart TD
    A["Văn bản hoặc Tài liệu (.pdf / .docx / .doc)"] --> B["Nhận diện ngôn ngữ & Quét bảo mật PIIGuard"]
    B --> C{"Chế độ Nội bộ HOẶC chứa PII / nhãn mật?"}
    C -- "Có (private)" --> D["InternalLLMProvider (Ollama / vLLM)\nKhóa cứng 100% nội bộ — Cấm fallback ra ngoài"]
    C -- "Không (public)" --> E["PublicLLMProvider (Gemini / OpenAI)\nCho phép fallback về InternalLLM nếu lỗi"]
    D --> F["Hậu xử lý CJK + Cache tách biệt theo mức bảo mật + Xuất kết quả"]
    E --> F
```

---

## Cấu trúc thư mục

```text
AI-translate/
├── app/
│   ├── api/routes.py               # REST & SSE endpoints (văn bản + tài liệu + đối chiếu)
│   ├── core/                       # Cấu hình (.env) & JSON observability/metrics
│   ├── documents/                  # Dịch PDF, Word (.docx/.doc) giữ nguyên bố cục & bảng biểu
│   ├── models/schemas.py           # Pydantic request/response schemas
│   ├── pipeline/                   # Nhận diện ngôn ngữ, chunker, glossary, cache, hậu xử lý
│   ├── prompts/                    # System prompt dịch thuật & kiểm soát thuật ngữ
│   ├── providers/                  # Adapter OpenAI-compatible cho Public LLM & Internal LLM
│   ├── routing/                    # PIIGuard firewall, Circuit Breaker & TranslationRouter
│   ├── static/                     # Giao diện Web (index.html, styles.css, app.js)
│   └── main.py                     # Khởi tạo FastAPI app & lifespan
├── config/default_glossary.yaml    # Từ điển thuật ngữ & danh sách từ giữ nguyên mặc định
├── tests/                          # 64 unit & integration tests
├── .env.example                    # Mẫu biến môi trường (không chứa khóa bí mật)
└── requirements.txt                # Danh sách thư viện Python
```

---

## Cài đặt & Chạy ứng dụng

### 1. Tạo môi trường ảo và cài thư viện

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

*(Nếu muốn kích hoạt `.venv` trực tiếp trong PowerShell mà bị chặn quyền script, chạy: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned; .\.venv\Scripts\Activate.ps1`)*

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Cấu hình file `.env`

Mở file `.env` và điền thông tin kết nối của bạn:
- `PUBLIC_LLM_API_KEY`: API key cho dịch vụ Cloud (ví dụ Google Gemini API Key).
- `PUBLIC_LLM_MODEL`: Tên model công khai (ví dụ `gemini-2.5-flash`).
- `INTERNAL_LLM_BASE_URL`: Địa chỉ OpenAI-compatible của máy chủ nội bộ (ví dụ `http://localhost:11434/v1` hoặc `http://<ip-lan>:11434/v1`).
- `INTERNAL_LLM_MODEL`: Model nội bộ chính trên Ollama/vLLM (mặc định `translategemma:12b` — cài trên máy chủ Ollama bằng `ollama pull translategemma:12b`).
- `INTERNAL_LLM_SECONDARY_MODEL`: Model nội bộ phụ để đối chiếu/so sánh trực tiếp trên giao diện và dự phòng nội bộ tự động khi model chính chưa tải xong (mặc định `qwen3:14b`).
- `PADDLE_LAYOUT_ENABLED`: Bật nhận diện khung bố cục PDF bằng Paddle `PP-DocLayout-M` và OCR cho PDF Scan (`true` / `false`).
- `REDIS_URL`: *(Tùy chọn)* Để trống để dùng bộ nhớ đệm LRU trên RAM, hoặc điền `redis://localhost:6379/0` nếu có Redis.

### 3. Khởi động máy chủ

Chạy trực tiếp bằng Python trong `.venv` (không cần `Activate.ps1`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

- Giao diện Web: **http://localhost:8000**
- Tài liệu OpenAPI (Swagger): **http://localhost:8000/docs**

---

## API chính

| Phương thức | Đường dẫn | Mô tả |
| :--- | :--- | :--- |
| `POST` | `/v1/translate` | Dịch văn bản trả về JSON |
| `POST` | `/v1/translate/stream` | Dịch văn bản streaming thời gian thực (SSE) |
| `POST` | `/v1/translate/document` | Tạo tiến trình dịch file `.pdf` / `.docx` / `.doc` bất đồng bộ |
| `GET` | `/v1/translate/document/{job_id}` | Kiểm tra tiến độ dịch tài liệu (`%`) |
| `GET` | `/v1/translate/document/{job_id}/comparison` | Lấy dữ liệu bố cục đối chiếu song song |
| `GET` | `/v1/translate/document/{job_id}/page/{side}/{page}` | Kết xuất ảnh PNG từng trang PDF gốc / bản dịch |
| `GET` | `/v1/translate/document/{job_id}/download` | Tải file tài liệu đã dịch |
| `POST` | `/v1/translate/file` | Dịch file đồng bộ trả trực tiếp file kết quả |
| `GET` | `/health`, `/v1/providers`, `/v1/metrics` | Kiểm tra trạng thái hệ thống & thống kê |

---

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
