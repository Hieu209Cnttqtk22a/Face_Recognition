# Face Recognition Service

Hệ thống nhận diện khuôn mặt cá nhân - Backend API service được xây dựng bằng Python, cung cấp khả năng nhận diện khuôn mặt sinh viên thông qua REST API. Hệ thống phục vụ cho cả ứng dụng web và mobile.

## 📋 Tổng quan

Dự án này cung cấp một dịch vụ backend FastAPI để nhận diện khuôn mặt dựa trên thư viện `face_recognition` và OpenCV. Hệ thống sử dụng face embedding (vector đặc trưng 128 chiều) và so sánh khoảng cách Euclidean để xác định xem khuôn mặt trong ảnh có phải là sinh viên hay không.

### Tính năng chính

- ✅ Nhận diện khuôn mặt qua REST API
- ✅ Web console để test và demo (Streamlit)
- ✅ Hỗ trợ tích hợp mobile app
- ✅ Xử lý lỗi toàn diện với thông báo tiếng Việt
- ✅ Cấu hình ngưỡng nhận diện linh hoạt
- ✅ API để rebuild embedding khi cần

## 🏗️ Kiến trúc hệ thống

```
┌─────────────────┐         ┌─────────────────┐
│   Web Client    │         │  Mobile Client  │
│   (Streamlit)   │         │ (Flutter/RN)    │
└────────┬────────┘         └────────┬────────┘
         │                           │
         │    HTTP/JSON (CORS)       │
         └───────────┬───────────────┘
                     │
         ┌───────────▼────────────┐
         │   FastAPI Backend      │
         │  ┌──────────────────┐  │
         │  │  API Endpoints   │  │
         │  └────────┬─────────┘  │
         │  ┌────────▼─────────┐  │
         │  │  Face Utils      │  │
         │  └────────┬─────────┘  │
         │  ┌────────▼─────────┐  │
         │  │ face_recognition │  │
         │  │     OpenCV       │  │
         │  └──────────────────┘  │
         └────────────────────────┘
                     │
         ┌───────────▼────────────┐
         │   File System          │
         │  - myface/*.jpg        │
         │  - data/embedding.npy  │
         └────────────────────────┘
```

### Cấu trúc thư mục

```
face-recognition-service/
├── backend/                 # Backend FastAPI
│   ├── __init__.py
│   ├── config.py           # Cấu hình đường dẫn và ngưỡng
│   ├── face_utils.py       # Logic nhận diện khuôn mặt
│   └── main.py             # FastAPI application
├── scripts/                # Scripts tiện ích
│   ├── capture_myface.py   # Chụp ảnh từ webcam
│   └── prepare_myface.py   # Tạo embedding từ ảnh
├── web_console/            # Web UI (Streamlit)
│   └── app_streamlit.py    # Streamlit application
├── myface/                 # Thư mục chứa ảnh training (5-10 ảnh)
├── data/                   # Thư mục chứa embedding
│   └── myface_embedding.npy
├── requirements.txt        # Python dependencies
└── README.md              # Tài liệu này
```

## 🚀 Cài đặt

### Yêu cầu hệ thống

- Python 3.8 trở lên
- Webcam (cho việc chụp ảnh training)
- 500MB RAM khả dụng

### Bước 1: Clone repository

```bash
git clone <repository-url>
cd face-recognition-service
```

### Bước 2: Tạo virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Bước 3: Cài đặt dependencies

```bash
pip install -r requirements.txt
```

**Lưu ý:** Quá trình cài đặt có thể mất vài phút do `face_recognition` cần compile dlib.

## 📸 Chuẩn bị dữ liệu

Trước khi sử dụng hệ thống, bạn cần chuẩn bị ảnh khuôn mặt của mình để tạo embedding.

### Bước 1: Chụp ảnh khuôn mặt

Chạy script để chụp ảnh từ webcam:

```bash
python scripts/capture_myface.py
```

**Hướng dẫn sử dụng:**
- Webcam sẽ mở và hiển thị video trực tiếp
- Nhấn phím `s` để lưu ảnh hiện tại
- Nhấn phím `q` để thoát
- Ảnh sẽ được lưu vào thư mục `myface/` với tên `img_01.jpg`, `img_02.jpg`, ...

**Khuyến nghị:**
- Chụp 5-10 ảnh với các góc độ khác nhau (thẳng, nghiêng trái, nghiêng phải)
- Chụp cả khi đeo và không đeo kính (nếu có)
- Đảm bảo ánh sáng tốt và khuôn mặt rõ ràng
- Tránh ảnh mờ hoặc bị che khuất

### Bước 2: Tạo embedding

Sau khi có đủ ảnh, chạy script để tạo embedding:

```bash
python scripts/prepare_myface.py
```

Script sẽ:
1. Đọc tất cả ảnh từ thư mục `myface/`
2. Trích xuất face encoding từ mỗi ảnh
3. Tính embedding trung bình
4. Lưu vào file `data/myface_embedding.npy`

**Output mẫu:**
```
2024-11-19 10:30:15 [INFO] Loading images from myface directory...
2024-11-19 10:30:15 [INFO] Found 7 images
2024-11-19 10:30:16 [INFO] Processing img_01.jpg...
2024-11-19 10:30:17 [INFO] Processing img_02.jpg...
...
2024-11-19 10:30:25 [INFO] Successfully extracted 7 embeddings
2024-11-19 10:30:25 [INFO] Mean embedding saved to data/myface_embedding.npy
Embedding đã được tạo thành công!
```

## 🖥️ Chạy Backend Server

Khởi động FastAPI backend server:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

**Tham số:**
- `--reload`: Tự động reload khi code thay đổi (chỉ dùng trong development)
- `--host 0.0.0.0`: Cho phép truy cập từ các máy khác trong mạng
- `--port 8000`: Port của server (mặc định 8000)

**Output khi khởi động thành công:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Started reloader process [12345] using StatReload
INFO:     Started server process [12346]
INFO:     Waiting for application startup.
2024-11-19 10:35:00 [INFO] ============================================================
2024-11-19 10:35:00 [INFO] Starting Face Recognition Service...
2024-11-19 10:35:00 [INFO] Embedding path: data/myface_embedding.npy
2024-11-19 10:35:00 [INFO] Embedding loaded successfully into memory (shape: (128,))
2024-11-19 10:35:00 [INFO] Service is ready to accept requests
2024-11-19 10:35:00 [INFO] ============================================================
INFO:     Application startup complete.
```

Server sẽ chạy tại: `http://localhost:8000`

## 🌐 Chạy Web Console

Mở terminal mới (giữ backend server chạy) và khởi động Streamlit:

```bash
streamlit run web_console/app_streamlit.py
```

Web console sẽ mở tự động tại: `http://localhost:8501`

**Tính năng Web Console:**
- Upload ảnh từ file hoặc chụp từ webcam
- Điều chỉnh ngưỡng nhận diện (threshold slider)
- Hiển thị kết quả nhận diện chi tiết
- Xem JSON response đầy đủ

## 📡 API Documentation

### Base URL

```
http://localhost:8000
```

### Endpoints

#### 1. Health Check

Kiểm tra trạng thái service.

**Request:**
```http
GET /api/v1/health
```

**Response:**
```json
{
  "status": "ok",
  "embedding_exists": true,
  "threshold_default": 0.6
}
```

**Status Codes:**
- `200 OK`: Service hoạt động bình thường
- `500 Internal Server Error`: Lỗi server

---

#### 2. Face Recognition

Nhận diện khuôn mặt từ ảnh upload.

**Request:**
```http
POST /api/v1/recognize?threshold=0.6
Content-Type: multipart/form-data

file: <binary image data>
```

**Parameters:**
- `file` (required): File ảnh (jpg, png, bmp)
- `threshold` (optional): Ngưỡng khoảng cách (default: 0.6, range: 0.0-2.0)

**Response (Success - Đúng là sinh viên):**
```json
{
  "success": true,
  "is_me": true,
  "distance": 0.4231,
  "threshold": 0.6,
  "message": "Kết luận: ĐÚNG là sinh viên."
}
```

**Response (Success - Không phải sinh viên):**
```json
{
  "success": true,
  "is_me": false,
  "distance": 0.8542,
  "threshold": 0.6,
  "message": "Kết luận: KHÔNG phải là sinh viên."
}
```

**Response (No face detected):**
```json
{
  "success": true,
  "is_me": false,
  "distance": null,
  "threshold": 0.6,
  "message": "Không phát hiện khuôn mặt trong ảnh."
}
```

**Status Codes:**
- `200 OK`: Xử lý thành công (kể cả khi không phát hiện khuôn mặt)
- `400 Bad Request`: File ảnh không hợp lệ
- `500 Internal Server Error`: Lỗi server (chưa có embedding, etc.)

---

#### 3. Rebuild Embedding

Tạo lại embedding từ thư mục myface.

**Request:**
```http
POST /api/v1/rebuild-embedding
```

**Response:**
```json
{
  "success": true,
  "message": "Đã tạo lại embedding thành công."
}
```

**Status Codes:**
- `200 OK`: Rebuild thành công
- `400 Bad Request`: Lỗi dữ liệu (không có ảnh, không có khuôn mặt)
- `500 Internal Server Error`: Lỗi server

**Lưu ý:** Endpoint này nên được bảo vệ bằng authentication trong production.

## 📱 Tích hợp Mobile App

### Ví dụ với cURL

```bash
curl -X POST "http://localhost:8000/api/v1/recognize?threshold=0.6" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/image.jpg"
```

### Ví dụ với Flutter

```dart
import 'package:http/http.dart' as http;
import 'dart:convert';

Future<Map<String, dynamic>> recognizeFace(String imagePath, double threshold) async {
  final uri = Uri.parse('http://YOUR_SERVER_IP:8000/api/v1/recognize?threshold=$threshold');
  
  var request = http.MultipartRequest('POST', uri);
  request.files.add(await http.MultipartFile.fromPath('file', imagePath));
  
  var response = await request.send();
  var responseBody = await response.stream.bytesToString();
  
  if (response.statusCode == 200) {
    return json.decode(responseBody);
  } else {
    throw Exception('Recognition failed: ${response.statusCode}');
  }
}

// Sử dụng
void main() async {
  try {
    var result = await recognizeFace('/path/to/image.jpg', 0.6);
    print('Is me: ${result['is_me']}');
    print('Distance: ${result['distance']}');
    print('Message: ${result['message']}');
  } catch (e) {
    print('Error: $e');
  }
}
```

### Ví dụ với React Native

```javascript
const recognizeFace = async (imageUri, threshold = 0.6) => {
  const formData = new FormData();
  formData.append('file', {
    uri: imageUri,
    type: 'image/jpeg',
    name: 'photo.jpg',
  });

  try {
    const response = await fetch(
      `http://YOUR_SERVER_IP:8000/api/v1/recognize?threshold=${threshold}`,
      {
        method: 'POST',
        body: formData,
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      }
    );

    const result = await response.json();
    
    if (response.ok) {
      console.log('Is me:', result.is_me);
      console.log('Distance:', result.distance);
      console.log('Message:', result.message);
      return result;
    } else {
      throw new Error(`Error: ${response.status}`);
    }
  } catch (error) {
    console.error('Recognition failed:', error);
    throw error;
  }
};
```

### Lưu ý khi tích hợp

1. **Network Configuration:**
   - Development: Sử dụng IP của máy chạy backend (không dùng localhost)
   - Production: Sử dụng domain hoặc IP public với HTTPS

2. **Error Handling:**
   - Luôn kiểm tra `response.statusCode` trước khi parse JSON
   - Xử lý các trường hợp: network error, timeout, server error

3. **Image Quality:**
   - Nén ảnh trước khi upload để giảm thời gian truyền tải
   - Đảm bảo ảnh có khuôn mặt rõ ràng và đủ sáng

4. **Threshold Tuning:**
   - Ngưỡng mặc định: 0.6
   - Giảm ngưỡng (0.4-0.5) nếu muốn chặt chẽ hơn
   - Tăng ngưỡng (0.7-0.8) nếu muốn dễ dàng hơn

## 🔧 Troubleshooting

### 1. Lỗi: "Chưa có file embedding"

**Triệu chứng:**
```json
{
  "detail": "Chưa có file embedding. Vui lòng chạy prepare_myface.py trước."
}
```

**Nguyên nhân:** Chưa tạo embedding từ ảnh training.

**Giải pháp:**
1. Chụp ảnh khuôn mặt: `python scripts/capture_myface.py`
2. Tạo embedding: `python scripts/prepare_myface.py`
3. Restart backend server

---

### 2. Lỗi: "Không phát hiện khuôn mặt trong ảnh"

**Triệu chứng:**
```json
{
  "success": true,
  "is_me": false,
  "distance": null,
  "message": "Không phát hiện khuôn mặt trong ảnh."
}
```

**Nguyên nhân:** 
- Ảnh không có khuôn mặt
- Khuôn mặt quá nhỏ hoặc bị che khuất
- Ảnh mờ hoặc chất lượng kém

**Giải pháp:**
- Sử dụng ảnh có khuôn mặt rõ ràng
- Đảm bảo khuôn mặt chiếm ít nhất 1/4 ảnh
- Cải thiện ánh sáng và độ nét

---

### 3. Lỗi: ModuleNotFoundError

**Triệu chứng:**
```
ModuleNotFoundError: No module named 'face_recognition'
```

**Nguyên nhân:** Chưa cài đặt dependencies hoặc không activate virtual environment.

**Giải pháp:**
```bash
# Activate venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Cài đặt lại dependencies
pip install -r requirements.txt
```

---

### 4. Lỗi: dlib compilation failed

**Triệu chứng:** Lỗi khi cài đặt `face_recognition` do không compile được dlib.

**Giải pháp:**

**Windows:**
```bash
# Cài đặt Visual C++ Build Tools
# Download từ: https://visualstudio.microsoft.com/visual-cpp-build-tools/

# Hoặc cài đặt dlib từ wheel
pip install dlib-19.24.0-cp39-cp39-win_amd64.whl
pip install face_recognition
```

**Linux:**
```bash
sudo apt-get update
sudo apt-get install build-essential cmake
sudo apt-get install libopenblas-dev liblapack-dev
pip install face_recognition
```

**Mac:**
```bash
brew install cmake
pip install face_recognition
```

---

### 5. Nhận diện không chính xác

**Triệu chứng:** Hệ thống nhận diện sai (false positive hoặc false negative).

**Giải pháp:**

**Nếu bị false negative (không nhận ra đúng người):**
- Tăng threshold lên 0.7 hoặc 0.8
- Thêm nhiều ảnh training với các góc độ khác nhau
- Rebuild embedding: `python scripts/prepare_myface.py`

**Nếu bị false positive (nhận nhầm người khác):**
- Giảm threshold xuống 0.4 hoặc 0.5
- Đảm bảo ảnh training chất lượng cao và đa dạng
- Kiểm tra xem có ảnh không phải của bạn trong thư mục myface không

---

### 6. CORS Error từ web client

**Triệu chứng:**
```
Access to fetch at 'http://localhost:8000/api/v1/recognize' from origin 'http://localhost:3000' 
has been blocked by CORS policy
```

**Nguyên nhân:** CORS chưa được cấu hình đúng.

**Giải pháp:** Backend đã enable CORS cho tất cả origins. Nếu vẫn gặp lỗi, kiểm tra:
1. Backend server có đang chạy không
2. URL có đúng không
3. Thử restart backend server

---

### 7. Webcam không mở được

**Triệu chứng:** Script `capture_myface.py` không mở được webcam.

**Giải pháp:**
- Kiểm tra webcam có hoạt động không (thử app khác)
- Đảm bảo không có app nào khác đang sử dụng webcam
- Thử thay đổi camera index trong code (0 → 1)
- Cấp quyền truy cập camera cho terminal/Python

---

### 8. Server chạy chậm

**Triệu chứng:** API response time > 5 giây.

**Nguyên nhân:**
- Ảnh upload quá lớn
- CPU yếu
- Nhiều request đồng thời

**Giải pháp:**
- Nén ảnh trước khi upload (< 1MB)
- Resize ảnh về kích thước hợp lý (800x600)
- Sử dụng production server (Gunicorn) thay vì uvicorn
- Scale horizontal với load balancer

## 🚀 Production Deployment

### Sử dụng Gunicorn

```bash
pip install gunicorn

gunicorn backend.main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --timeout 120
```

### Docker Deployment

```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    libopenblas-dev \
    liblapack-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Run application
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Build và run:**
```bash
docker build -t face-recognition-service .
docker run -p 8000:8000 -v $(pwd)/data:/app/data face-recognition-service
```

### Security Checklist

- [ ] Thêm authentication cho endpoint `/api/v1/rebuild-embedding`
- [ ] Giới hạn file upload size (max 10MB)
- [ ] Thêm rate limiting để chống abuse
- [ ] Cấu hình CORS chỉ cho phép origins cụ thể
- [ ] Sử dụng HTTPS trong production
- [ ] Validate file type trước khi xử lý
- [ ] Log và monitor tất cả requests
- [ ] Backup embedding file định kỳ

## 📊 Performance Metrics

**Typical Performance:**
- Embedding generation: 2-5 giây (cho 5-10 ảnh)
- Recognition API response: 0.5-2 giây
- Memory usage: ~300-500 MB
- Concurrent requests: Hỗ trợ 10+ requests đồng thời

## 📝 License

[Thêm license của bạn ở đây]

## 👥 Contributors

[Thêm thông tin contributors ở đây]

## 📞 Support

Nếu gặp vấn đề, vui lòng:
1. Kiểm tra phần Troubleshooting ở trên
2. Xem logs của backend server
3. Tạo issue trên GitHub repository

---

**Happy Coding! 🎉**
