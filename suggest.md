# Ứng dụng Python nhận diện khuôn mặt cá nhân (Backend dùng chung cho Web & Mobile)

> **Lưu ý:** Đây là tài liệu thiết kế + hướng dẫn triển khai **backend nhận diện khuôn mặt** dùng chung cho:
> - Web app (VD: Streamlit, React, Vue, NextJS…)
> - Mobile app (VD: Flutter, React Native, Android/iOS native…)
>
> Sinh viên tự điền thông tin cá nhân (Họ tên, MSSV, Lớp) trước khi nộp bài.

---

## 1. Mục tiêu

Xây dựng một **dịch vụ backend** bằng Python có khả năng:

- Nhận diện **đúng khuôn mặt của chính sinh viên**.
- Cung cấp **API REST** để:
  - Web app gọi tới.
  - Mobile app gọi tới.
- Có **giao diện web đơn giản** bằng Streamlit (hoặc tương đương) để:
  - Test nhanh kết quả nhận diện.
  - Hỗ trợ demo/báo cáo.
- Ứng dụng:
  - Hoạt động ổn định.
  - Có xử lý **ngoại lệ (exception)** rõ ràng.
  - Dễ mở rộng (nhiều người dùng, thêm chức năng…).

---

## 2. Yêu cầu kỹ thuật

- Ngôn ngữ: **Python 3.8+**
- Thư viện chính:
  - `face_recognition` – trích xuất đặc trưng & so sánh khuôn mặt.
  - `opencv-python` (OpenCV) – xử lý ảnh.
  - **`fastapi`** – xây dựng backend REST API.
  - `uvicorn` – chạy server FastAPI.
  - `streamlit` – giao diện web test nhanh.
- Thư viện phụ trợ:
  - `numpy`, `Pillow`, `pathlib`, `logging`, `requests`.
- Thiết bị:
  - Webcam (nếu muốn chụp ảnh trực tiếp khi chuẩn bị dữ liệu).
- Hệ điều hành:
  - Windows / Linux / macOS.

---

## 3. Kiến trúc tổng quan

### 3.1 Sơ đồ logic

```text
[Mobile App] --                [Web Frontend] --- HTTP/JSON ---> [Python Backend (FastAPI)]
                                       |
                                       v
                     [face_recognition + OpenCV + Model (embedding)]
```

- **Backend (FastAPI)**:
  - Cung cấp các API:
    - `POST /api/v1/recognize` – Nhận ảnh, trả về kết quả nhận diện.
    - `POST /api/v1/rebuild-embedding` – (tuỳ chọn) tạo lại embedding từ thư mục `myface/`.
    - `GET  /api/v1/health` – Kiểm tra trạng thái server.
- **Frontend Web (Streamlit)**:
  - Giao diện test/điều khiển.
  - Gửi ảnh lên backend thông qua HTTP.
- **Mobile App**:
  - Chụp ảnh/browse ảnh trên điện thoại.
  - Gửi ảnh dạng file (multipart/form-data) lên cùng API `POST /api/v1/recognize`.

---

## 4. Cấu trúc thư mục dự án

Đề xuất:

```text
face_recognition_service/
├─ backend/
│  ├─ main.py                # FastAPI app: định nghĩa API
│  ├─ face_utils.py          # Hàm xử lý khuôn mặt (embedding, so sánh)
│  ├─ config.py              # Cấu hình đường dẫn, ngưỡng...
│  └─ __init__.py
├─ web_console/
│  └─ app_streamlit.py       # Giao diện Streamlit gọi backend
├─ scripts/
│  ├─ capture_myface.py      # Script (tuỳ chọn) chụp ảnh và lưu vào myface
│  └─ prepare_myface.py      # Script tạo embedding từ thư mục myface
├─ data/
│  └─ myface_embedding.npy   # Vector đặc trưng khuôn mặt sinh viên (được sinh ra)
├─ myface/
│  ├─ img_01.jpg
│  ├─ ...
│  └─ img_10.jpg
├─ requirements.txt
└─ README.md                 # (Có thể chính là file .md này)
```

> Có thể đổi vị trí file cho phù hợp, nhưng nên giữ ý tưởng:
> - `backend/` chứa API.
> - `scripts/` chứa các script thao tác trước (chuẩn bị dữ liệu).
> - `myface/` chứa ảnh khuôn mặt.
> - `data/` chứa embedding đã huấn luyện.

---

## 5. Bước 1 – Cài đặt công cụ

### 5.1 Tạo file `requirements.txt`

```text
face_recognition
opencv-python
fastapi
uvicorn
streamlit
numpy
Pillow
requests
```

Cài đặt:

```bash
python -m venv venv
# Windows
venv\Scriptsctivate
# Linux/macOS
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

> Nếu cài `face_recognition` bị lỗi, cần:
> - Dùng Python version ổn định (thường 3.8–3.11).
> - Cài sẵn `cmake` và các build tools (Windows).
> - Hoặc cài bản `dlib`/`face_recognition` dạng prebuilt wheel phù hợp.

---

## 6. Bước 2 – Chuẩn bị dữ liệu khuôn mặt (`myface`)

### 6.1 Chụp ảnh khuôn mặt

Yêu cầu:

- **5–10 ảnh** khuôn mặt rõ, chỉ có **khuôn mặt của sinh viên**.
- Tư thế:
  - Nhìn thẳng.
  - Nghiêng trái/phải.
  - Có thể thêm ảnh đeo kính, ánh sáng khác nhau.

Lưu vào:

```text
myface/
├─ img_01.jpg
├─ img_02.jpg
├─ ...
└─ img_10.jpg
```

### 6.2 Script hỗ trợ chụp (tuỳ chọn) – `scripts/capture_myface.py`

```python
import cv2
from pathlib import Path

OUTPUT_DIR = Path("myface")
OUTPUT_DIR.mkdir(exist_ok=True)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không mở được webcam. Vui lòng kiểm tra lại.")
        return

    print("Nhấn phím 's' để chụp ảnh, 'q' để thoát.")
    img_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không đọc được frame từ webcam!")
            break

        cv2.imshow("Chụp ảnh myface - Nhấn 's' để lưu, 'q' để thoát", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            img_count += 1
            file_path = OUTPUT_DIR / f"img_{img_count:02d}.jpg"
            cv2.imwrite(str(file_path), frame)
            print(f"Đã lưu {file_path}")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
```

Chạy:

```bash
python scripts/capture_myface.py
```

---

## 7. Bước 3 – Cấu hình & tạo dữ liệu nhận diện (embedding)

### 7.1 File `backend/config.py`

```python
from pathlib import Path

# Đường dẫn thư mục ảnh khuôn mặt
BASE_DIR = Path(__file__).resolve().parent.parent
MYFACE_DIR = BASE_DIR / "myface"

# Đường dẫn lưu embedding
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
EMBEDDING_PATH = DATA_DIR / "myface_embedding.npy"

# Ngưỡng khoảng cách (có thể chỉnh)
DEFAULT_DISTANCE_THRESHOLD = 0.6
```

### 7.2 File `backend/face_utils.py`

```python
from pathlib import Path
from typing import Optional, List

import cv2
import numpy as np
import face_recognition
import logging

from .config import MYFACE_DIR, EMBEDDING_PATH, DEFAULT_DISTANCE_THRESHOLD

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

def load_images_from_folder(folder: Path) -> List[Path]:
    if not folder.exists():
        raise FileNotFoundError(f"Thư mục {folder} không tồn tại.")

    image_paths = [
        p for p in folder.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    if not image_paths:
        raise ValueError(f"Không tìm thấy ảnh nào trong thư mục {folder}.")

    return image_paths

def build_myface_embedding(save_path: Path = EMBEDDING_PATH) -> np.ndarray:
    """Tạo embedding đại diện cho khuôn mặt sinh viên từ thư mục myface."""
    image_paths = load_images_from_folder(MYFACE_DIR)

    embeddings = []
    for img_path in image_paths:
        try:
            image = face_recognition.load_image_file(str(img_path))
            face_locations = face_recognition.face_locations(image)

            if not face_locations:
                logging.warning(f"Không tìm thấy khuôn mặt trong ảnh {img_path}. Bỏ qua.")
                continue

            face_encodings = face_recognition.face_encodings(image, face_locations)
            if len(face_encodings) == 0:
                logging.warning(f"Không trích xuất được embedding cho ảnh {img_path}.")
                continue

            embeddings.append(face_encodings[0])

        except Exception as e:
            logging.error(f"Lỗi khi xử lý ảnh {img_path}: {e}")

    if not embeddings:
        raise RuntimeError(
            "Không tạo được embedding nào. "
            "Kiểm tra lại ảnh trong thư mục myface (độ nét, khuôn mặt rõ...)."
        )

    mean_embedding = np.mean(embeddings, axis=0)
    np.save(save_path, mean_embedding)
    logging.info(f"Đã lưu embedding đại diện vào {save_path}")

    return mean_embedding

def load_myface_embedding(path: Path = EMBEDDING_PATH) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    return np.load(path)

def compute_face_embedding_from_image(image_bgr) -> Optional[np.ndarray]:
    """Nhận ảnh BGR (OpenCV), trích xuất embedding khuôn mặt đầu tiên tìm được."""
    if image_bgr is None:
        return None

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(image_rgb)

    if not face_locations:
        return None

    encodings = face_recognition.face_encodings(image_rgb, face_locations)
    if len(encodings) == 0:
        return None

    return encodings[0]

def compare_with_myface(
    image_bgr,
    myface_embedding: np.ndarray,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
):
    """So sánh khuôn mặt trong image_bgr với embedding đã lưu.

    Trả về:
        is_me (bool): Có phải sinh viên không.
        distance (float | None): Khoảng cách; None nếu không tìm thấy mặt.
        message (str): Thông điệp tiếng Việt.
    """
    embedding = compute_face_embedding_from_image(image_bgr)
    if embedding is None:
        return False, None, "Không tìm thấy khuôn mặt trong ảnh."

    distance = float(np.linalg.norm(myface_embedding - embedding))

    if distance <= threshold:
        return True, distance, "Kết luận: ĐÚNG là sinh viên."
    else:
        return False, distance, "Kết luận: KHÔNG phải sinh viên."
```

### 7.3 Script tạo embedding – `scripts/prepare_myface.py`

```python
import sys
from pathlib import Path

# Thêm đường dẫn project để import backend
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from backend.face_utils import build_myface_embedding

if __name__ == "__main__":
    build_myface_embedding()
    print("Hoàn tất tạo dữ liệu nhận diện (embedding) cho sinh viên.")
```

Chạy:

```bash
python scripts/prepare_myface.py
```

Nếu ok, sẽ tạo `data/myface_embedding.npy`.

---

## 8. Bước 4 – Xây dựng Backend API dùng chung (FastAPI)

### 8.1 File `backend/main.py`

```python
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import EMBEDDING_PATH, DEFAULT_DISTANCE_THRESHOLD
from .face_utils import (
    load_myface_embedding,
    compare_with_myface,
)

app = FastAPI(
    title="Face Recognition API",
    description="API nhận diện khuôn mặt sinh viên dùng chung cho Web & Mobile",
    version="1.0.0",
)

# Cho phép CORS để web app/mobile gọi từ domain khác
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Có thể giới hạn lại theo domain sản phẩm
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Biến global lưu embedding trong RAM
MYFACE_EMBEDDING: Optional[np.ndarray] = None

def load_embedding_or_fail() -> np.ndarray:
    global MYFACE_EMBEDDING
    if MYFACE_EMBEDDING is None:
        emb = load_myface_embedding(EMBEDDING_PATH)
        if emb is None:
            raise RuntimeError("Chưa có file embedding. Cần chạy prepare_myface.py trước.")
        MYFACE_EMBEDDING = emb
    return MYFACE_EMBEDDING

def bytes_to_bgr_image(file_bytes: bytes):
    """Chuyển bytes ảnh thành OpenCV BGR image."""
    np_arr = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img_bgr

@app.on_event("startup")
def on_startup():
    """Load embedding vào RAM khi server khởi động (nếu có)."""
    try:
        emb = load_myface_embedding(EMBEDDING_PATH)
        if emb is not None:
            global MYFACE_EMBEDDING
            MYFACE_EMBEDDING = emb
            print("[INFO] Đã load embedding thành công.")
        else:
            print("[WARN] Chưa tìm thấy embedding. Hãy chạy prepare_myface.py.")
    except Exception as e:
        print(f"[ERROR] Lỗi load embedding: {e}")

@app.get("/api/v1/health")
def health_check():
    """Kiểm tra trạng thái API."""
    has_embedding = EMBEDDING_PATH.exists()
    return {
        "status": "ok",
        "embedding_exists": has_embedding,
        "threshold_default": DEFAULT_DISTANCE_THRESHOLD,
    }

@app.post("/api/v1/recognize")
async def recognize_face(
    file: UploadFile = File(...),
    threshold: float = Query(
        DEFAULT_DISTANCE_THRESHOLD,
        description="Ngưỡng khoảng cách để quyết định có phải sinh viên hay không.",
    ),
):
    """Nhận 1 ảnh (file), trả về kết quả nhận diện khuôn mặt sinh viên."""
    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File upload phải là ảnh (image/*).")

    try:
        embedding = load_embedding_or_fail()
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    try:
        file_bytes = await file.read()
        image_bgr = bytes_to_bgr_image(file_bytes)

        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Không đọc được ảnh. File có thể bị hỏng.")

        is_me, distance, message = compare_with_myface(
            image_bgr,
            embedding,
            threshold=threshold,
        )

        if distance is None:
            return JSONResponse(
                status_code=200,
                content={
                    "success": False,
                    "is_me": False,
                    "distance": None,
                    "threshold": threshold,
                    "message": "Không tìm thấy khuôn mặt trong ảnh.",
                },
            )

        return {
            "success": True,
            "is_me": is_me,
            "distance": distance,
            "threshold": threshold,
            "message": message,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi nội bộ: {e}")

@app.post("/api/v1/rebuild-embedding")
def rebuild_embedding():
    """(Tuỳ chọn) API để tạo lại embedding từ thư mục myface.

    Có thể bảo vệ bằng token/secret trong thực tế.
    """
    from .face_utils import build_myface_embedding

    try:
        new_emb = build_myface_embedding()
        global MYFACE_EMBEDDING
        MYFACE_EMBEDDING = new_emb
        return {
            "success": True,
            "message": "Đã tạo lại embedding thành công.",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi khi tạo lại embedding: {e}")
```

### 8.2 Chạy backend

Từ thư mục gốc `face_recognition_service/`:

```bash
uvicorn backend.main:app --reload
```

- Backend chạy ở: `http://127.0.0.1:8000`
- API docs (tự tạo bởi FastAPI): `http://127.0.0.1:8000/docs`

---

## 9. Bước 5 – Giao diện Web (Streamlit) gọi Backend API

### 9.1 File `web_console/app_streamlit.py`

```python
import io

import numpy as np
import streamlit as st
from PIL import Image
import requests

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Nhận diện khuôn mặt sinh viên (Client)",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 Web client – Nhận diện khuôn mặt sinh viên")

st.markdown(
    """
Ứng dụng này chỉ là **client**.  
Tất cả xử lý nhận diện được thực hiện ở **backend FastAPI**.
"""
)

st.sidebar.header("⚙️ Cấu hình")
threshold = st.sidebar.slider(
    "Ngưỡng khoảng cách nhận diện",
    min_value=0.3,
    max_value=1.0,
    value=0.6,
    step=0.01,
)
mode = st.sidebar.radio(
    "Chọn nguồn ảnh:",
    ("Chụp từ webcam", "Tải ảnh từ máy"),
)

def pil_to_jpeg_bytes(pil_img: Image.Image) -> bytes:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG")
    return buf.getvalue()

uploaded_pil = None

if mode == "Tải ảnh từ máy":
    file = st.file_uploader(
        "Tải lên ảnh khuôn mặt (jpg, png...)",
        type=["jpg", "jpeg", "png"],
    )
    if file is not None:
        try:
            uploaded_pil = Image.open(file)
            st.image(uploaded_pil, caption="Ảnh đã tải lên", use_column_width=True)
        except Exception as e:
            st.error(f"Lỗi đọc ảnh: {e}")

elif mode == "Chụp từ webcam":
    camera_image = st.camera_input("Chụp ảnh khuôn mặt của bạn")
    if camera_image is not None:
        try:
            uploaded_pil = Image.open(camera_image)
            st.image(uploaded_pil, caption="Ảnh chụp từ webcam", use_column_width=True)
        except Exception as e:
            st.error(f"Lỗi xử lý ảnh từ webcam: {e}")

if st.button("Nhận diện"):
    if uploaded_pil is None:
        st.warning("Vui lòng chụp hoặc tải lên một ảnh khuôn mặt trước.")
    else:
        try:
            img_bytes = pil_to_jpeg_bytes(uploaded_pil)
            files = {
                "file": ("image.jpg", img_bytes, "image/jpeg")
            }
            params = {"threshold": threshold}

            with st.spinner("Đang gửi ảnh lên backend..."):
                resp = requests.post(
                    f"{BACKEND_URL}/api/v1/recognize",
                    files=files,
                    params=params,
                    timeout=30,
                )

            if resp.status_code != 200:
                st.error(f"Lỗi từ backend: {resp.status_code} - {resp.text}")
            else:
                data = resp.json()
                st.write("**Kết quả từ backend:**")
                st.json(data)

                if data.get("success") and data.get("distance") is not None:
                    dist = data["distance"]
                    if data.get("is_me"):
                        st.success(f"➡ {data.get('message')} (khoảng cách = {dist:.4f})")
                    else:
                        st.error(f"➡ {data.get('message')} (khoảng cách = {dist:.4f})")
                else:
                    st.warning(data.get("message", "Không rõ kết quả."))

        except Exception as e:
            st.error(f"Lỗi khi gửi request đến backend: {e}")
```

### 9.2 Chạy web client

```bash
streamlit run web_console/app_streamlit.py
```

- Yêu cầu backend đã chạy ở `http://127.0.0.1:8000`.

---

## 10. Mobile App gọi Backend như thế nào?

Mobile app **không cần biết** về `face_recognition` hay OpenCV. Chỉ cần:

1. Chụp ảnh (camera) hoặc chọn ảnh trong gallery.
2. Gửi ảnh qua HTTP đến API `/api/v1/recognize`.

### 10.1 Ví dụ `curl` (giống logic mobile sẽ làm)

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/recognize?threshold=0.6"   -H "accept: application/json"   -H "Content-Type: multipart/form-data"   -F "file=@test.jpg"
```

Kết quả:

```json
{
  "success": true,
  "is_me": true,
  "distance": 0.4231,
  "threshold": 0.6,
  "message": "Kết luận: ĐÚNG là sinh viên."
}
```

### 10.2 Mô tả chung cho mọi mobile framework

- **Flutter**:
  - Dùng `http` package.
  - Lấy ảnh bằng `image_picker`.
  - Gửi `MultipartRequest` lên endpoint.
- **React Native**:
  - Dùng `fetch` hoặc `axios` với `FormData`.
- **Android (Kotlin)**:
  - Dùng `OkHttp` hoặc `Retrofit` với multipart.

Chỉ cần đảm bảo:

- Method: `POST`
- URL: `/api/v1/recognize`
- Body: `multipart/form-data` với field `file` là ảnh.

---

## 11. Bước 6 – Kiểm thử ứng dụng (Web & Mobile)

Các test case giống yêu cầu bài:

- **Nhìn thẳng** – app phải nhận diện đúng sinh viên.
- **Nghiêng trái/phải** – vẫn nhận diện đúng nếu không quá lệch.
- **Đeo kính / không đeo kính**.
- **Ánh sáng khác nhau**.
- **Người khác xuất hiện** – phải trả về `is_me = false`.
- **Ảnh mờ / bị che mặt** – backend nên trả:
  - `success = false` hoặc `distance = null`
  - `message = "Không tìm thấy khuôn mặt trong ảnh."`

Có thể lập bảng test:

| STT | Kịch bản                        | Client (Web/Mobile) | Kết quả mong đợi               | Thực tế | Đạt/Không |
|-----|---------------------------------|---------------------|--------------------------------|--------|-----------|
| 1   | Nhìn thẳng, ánh sáng tốt        | Web                 | is_me = true                   | ...    | ...       |
| 2   | Nghiêng trái                    | Mobile              | is_me = true                   | ...    | ...       |
| 3   | Đeo kính                        | Web                 | is_me = true                   | ...    | ...       |
| 4   | Người khác                      | Mobile              | is_me = false                  | ...    | ...       |
| 5   | Ảnh mờ                          | Web                 | Báo không tìm thấy khuôn mặt   | ...    | ...       |

---

## 12. Xử lý ngoại lệ (Exception Handling) & Ổn định hệ thống

### 12.1 Nhóm lỗi phía backend

1. **Không có embedding**:
   - Nguyên nhân: Chưa chạy `prepare_myface.py`.
   - Xử lý:
     - Hàm `load_embedding_or_fail` raise `RuntimeError`.
     - API trả HTTP 500 với message `"Chưa có file embedding..."`.
2. **Không đọc được ảnh**:
   - File hỏng, không đúng định dạng.
   - `bytes_to_bgr_image` trả `None` → HTTP 400.
3. **Không tìm thấy khuôn mặt trong ảnh**:
   - Hàm `compute_face_embedding_from_image` trả `None`.
   - API trả JSON:
     - `success = False`
     - `distance = null`
     - `message = "Không tìm thấy khuôn mặt trong ảnh."`
4. **Lỗi nội bộ khác**:
   - Bọc trong `try/except` → HTTP 500, message `"Lỗi nội bộ: ..."`.

### 12.2 Nhóm lỗi phía client (web/mobile)

- **Backend không chạy / sai URL**:
  - Web Streamlit sẽ bắt exception khi `requests.post` lỗi.
  - Mobile nên hiển thị thông báo: *"Không kết nối được server, vui lòng thử lại"*.
- **Timeout**:
  - Thiết lập `timeout` hợp lý (VD: 30s).
  - Thông báo: *"Server phản hồi quá lâu."*.

### 12.3 Đảm bảo ổn định

- Load embedding vào RAM khi start server → mỗi request không phải đọc file.
- Ghi log (logging) cho:
  - Thời điểm gọi `/rebuild-embedding`.
  - Các lỗi xử lý ảnh.

---

## 13. Chức năng bổ sung (Khuyến khích)

1. **Nhận diện nhiều người dùng**:
   - Thay vì `myface_embedding.npy` duy nhất:
     - Lưu nhiều file, ví dụ: `user_<id>.npy`.
     - Hoặc 1 file `embeddings.npy` kèm `labels.json`.
   - API `/recognize` có thể trả về:
     - `user_id` hoặc `label` gần nhất.
2. **Lưu lịch sử nhận diện (log)**:
   - Lưu vào CSV/SQLite:
     - Thời gian gọi.
     - IP client.
     - Kết quả (`is_me`, `distance`).
3. **Vẽ bounding box mặt & trả về thông tin**:
   - Backend có thể trả thêm:
     - Toạ độ khuôn mặt.
   - Client tuỳ ý vẽ overlay.
4. **Bảo vệ API rebuild**:
   - Thêm API key đơn giản cho `/rebuild-embedding`.
5. **Đóng gói Docker**:
   - Giúp chạy backend dễ hơn trên nhiều máy.

---

## 14. Hướng dẫn tổng quát để chạy toàn hệ thống

1. **Chuẩn bị dữ liệu**:
   - Tạo thư mục `myface/` và chụp 5–10 ảnh.
   - Hoặc dùng `scripts/capture_myface.py`.

2. **Tạo embedding**:
   ```bash
   python scripts/prepare_myface.py
   ```

3. **Chạy backend**:
   ```bash
   uvicorn backend.main:app --reload
   ```

4. **(Tuỳ chọn) Chạy web client Streamlit**:
   ```bash
   streamlit run web_console/app_streamlit.py
   ```

5. **Kết nối mobile app**:
   - Dùng URL backend `/api/v1/recognize`.
   - Gửi ảnh qua `multipart/form-data` với field `file`.

---

## 15. Kết luận

Với kiến trúc này, sinh viên đã:

- Xây dựng **backend nhận diện khuôn mặt** dùng chung cho cả web và mobile.
- Đảm bảo đúng yêu cầu:
  - Nhận diện khuôn mặt sinh viên (qua embedding).
  - Sử dụng Python, `face_recognition`, OpenCV.
  - Có giao diện đơn giản bằng Streamlit để demo.
- Tách rõ:
  - **Backend (FastAPI)** – xử lý nghiệp vụ.
  - **Client (Web/Mobile)** – chỉ gửi ảnh & hiển thị kết quả.
- Dễ dàng mở rộng:
  - Nhiều người dùng.
  - Log lịch sử.
  - Thêm xác thực, triển khai thực tế.

