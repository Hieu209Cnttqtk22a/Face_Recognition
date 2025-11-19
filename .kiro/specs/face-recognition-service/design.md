# Design Document

## Overview

Hệ thống nhận diện khuôn mặt được thiết kế theo kiến trúc client-server, với backend FastAPI xử lý logic nhận diện và nhiều client (web Streamlit, mobile app) giao tiếp qua REST API. Hệ thống sử dụng thư viện face_recognition (dựa trên dlib) để trích xuất embedding 128 chiều từ khuôn mặt và so sánh bằng khoảng cách Euclidean.

## Architecture

### High-Level Architecture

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
         │  │  - Extract       │  │
         │  │  - Compare       │  │
         │  └────────┬─────────┘  │
         │  ┌────────▼─────────┐  │
         │  │  face_recognition│  │
         │  │  OpenCV          │  │
         │  └──────────────────┘  │
         └────────────────────────┘
                     │
         ┌───────────▼────────────┐
         │   File System          │
         │  - myface/*.jpg        │
         │  - data/embedding.npy  │
         └────────────────────────┘
```

### Component Interaction Flow

1. **Initialization Phase**:
   - User runs `prepare_myface.py` script
   - Script loads images from `myface/` directory
   - Extracts embeddings from each image
   - Computes mean embedding and saves to `data/myface_embedding.npy`

2. **Runtime Phase**:
   - Backend starts and loads embedding into memory
   - Client sends image via HTTP POST to `/api/v1/recognize`
   - Backend extracts embedding from uploaded image
   - Compares with stored embedding using Euclidean distance
   - Returns JSON response with recognition result

## Components and Interfaces

### 1. Backend Module (`backend/`)

#### 1.1 Configuration (`config.py`)

**Purpose**: Centralize all configuration values

**Exports**:
- `BASE_DIR`: Path - Project root directory
- `MYFACE_DIR`: Path - Directory containing training face images
- `DATA_DIR`: Path - Directory for storing embeddings
- `EMBEDDING_PATH`: Path - Full path to embedding file
- `DEFAULT_DISTANCE_THRESHOLD`: float - Default threshold (0.6)

**Design Decisions**:
- Use pathlib.Path for cross-platform compatibility
- Auto-create DATA_DIR if not exists
- Single source of truth for all paths

#### 1.2 Face Utilities (`face_utils.py`)

**Purpose**: Core face recognition logic

**Functions**:

```python
def load_images_from_folder(folder: Path) -> List[Path]:
    """Load all valid image paths from folder.
    
    Raises:
        FileNotFoundError: If folder doesn't exist
        ValueError: If no images found
    """

def build_myface_embedding(save_path: Path) -> np.ndarray:
    """Create mean embedding from myface images.
    
    Process:
        1. Load all images from MYFACE_DIR
        2. For each image:
           - Detect face locations
           - Extract face encoding (128-d vector)
           - Skip if no face detected
        3. Compute mean of all encodings
        4. Save to file
    
    Returns:
        Mean embedding vector
    
    Raises:
        RuntimeError: If no valid embeddings extracted
    """

def load_myface_embedding(path: Path) -> Optional[np.ndarray]:
    """Load embedding from file.
    
    Returns:
        Embedding vector or None if file doesn't exist
    """

def compute_face_embedding_from_image(image_bgr) -> Optional[np.ndarray]:
    """Extract embedding from single image.
    
    Args:
        image_bgr: OpenCV BGR image
    
    Returns:
        128-d embedding vector or None if no face detected
    """

def compare_with_myface(
    image_bgr,
    myface_embedding: np.ndarray,
    threshold: float
) -> Tuple[bool, Optional[float], str]:
    """Compare image with stored embedding.
    
    Returns:
        (is_me, distance, message)
        - is_me: True if distance <= threshold
        - distance: Euclidean distance or None
        - message: Vietnamese description
    """
```

**Design Decisions**:
- Use mean embedding instead of storing all embeddings (memory efficient)
- Return None for missing faces (explicit error handling)
- Compute Euclidean distance: `np.linalg.norm(emb1 - emb2)`
- Use logging for debugging and monitoring

#### 1.3 API Server (`main.py`)

**Purpose**: FastAPI application with REST endpoints

**Global State**:
- `MYFACE_EMBEDDING`: np.ndarray - Cached embedding in memory

**Endpoints**:

```python
@app.get("/api/v1/health")
def health_check() -> dict:
    """Check service status.
    
    Returns:
        {
            "status": "ok",
            "embedding_exists": bool,
            "threshold_default": float
        }
    """

@app.post("/api/v1/recognize")
async def recognize_face(
    file: UploadFile,
    threshold: float = Query(0.6)
) -> dict:
    """Recognize face in uploaded image.
    
    Request:
        - file: multipart/form-data image file
        - threshold: optional query parameter
    
    Response:
        {
            "success": bool,
            "is_me": bool,
            "distance": float | null,
            "threshold": float,
            "message": str
        }
    
    Status Codes:
        - 200: Success (even if no face detected)
        - 400: Invalid image file
        - 500: Server error (missing embedding, etc.)
    """

@app.post("/api/v1/rebuild-embedding")
def rebuild_embedding() -> dict:
    """Rebuild embedding from myface directory.
    
    Returns:
        {
            "success": bool,
            "message": str
        }
    
    Note: Should be protected with authentication in production
    """
```

**Middleware**:
- CORS: Allow all origins (configurable for production)

**Startup Event**:
- Load embedding into memory on server start
- Log warning if embedding doesn't exist

**Design Decisions**:
- Cache embedding in memory for fast response
- Use async/await for file upload handling
- Return 200 even when no face detected (not an error)
- Separate "no face" from "wrong person" in response

### 2. Scripts Module (`scripts/`)

#### 2.1 Capture Script (`capture_myface.py`)

**Purpose**: Helper to capture face images from webcam

**Flow**:
1. Open webcam (cv2.VideoCapture(0))
2. Display live video feed
3. Press 's' to save current frame
4. Press 'q' to quit
5. Save images to `myface/img_XX.jpg`

**Design Decisions**:
- Simple OpenCV-based capture
- Manual control (user decides when to capture)
- Sequential numbering for easy management

#### 2.2 Prepare Script (`prepare_myface.py`)

**Purpose**: Generate embedding from myface images

**Flow**:
1. Import `build_myface_embedding` from backend
2. Call function to process all images
3. Save embedding to data directory

**Design Decisions**:
- Thin wrapper around face_utils function
- Can be run multiple times (overwrites old embedding)
- Prints confirmation message

### 3. Web Console (`web_console/`)

#### 3.1 Streamlit App (`app_streamlit.py`)

**Purpose**: Web UI for testing recognition

**Features**:
- Upload image from file
- Capture image from webcam
- Adjust threshold via slider
- Display recognition result

**API Integration**:
```python
# Send image to backend
files = {"file": ("image.jpg", img_bytes, "image/jpeg")}
params = {"threshold": threshold}
response = requests.post(
    f"{BACKEND_URL}/api/v1/recognize",
    files=files,
    params=params
)
```

**Design Decisions**:
- Pure client (no face recognition logic)
- Convert PIL images to JPEG bytes before sending
- Display full JSON response for transparency
- Use st.camera_input for webcam capture

## Data Models

### 1. Face Embedding

**Format**: NumPy array (.npy file)
- **Shape**: (128,)
- **Type**: float64
- **Content**: Mean of all face encodings from myface images

**Storage**: `data/myface_embedding.npy`

### 2. API Request/Response Models

#### Recognition Request
```
POST /api/v1/recognize
Content-Type: multipart/form-data

file: <binary image data>
threshold: <float> (query parameter)
```

#### Recognition Response
```json
{
  "success": true,
  "is_me": true,
  "distance": 0.4231,
  "threshold": 0.6,
  "message": "Kết luận: ĐÚNG là sinh viên."
}
```

#### Health Check Response
```json
{
  "status": "ok",
  "embedding_exists": true,
  "threshold_default": 0.6
}
```

#### Rebuild Response
```json
{
  "success": true,
  "message": "Đã tạo lại embedding thành công."
}
```

### 3. Image Data Flow

```
Input Image (any format)
    ↓
bytes (from upload)
    ↓
np.ndarray (BGR, via cv2.imdecode)
    ↓
np.ndarray (RGB, via cv2.cvtColor)
    ↓
face_locations (list of tuples)
    ↓
face_encodings (128-d vector)
    ↓
distance calculation
    ↓
JSON response
```

## Error Handling

### 1. Backend Error Categories

#### Category A: Missing Resources
- **Error**: Embedding file doesn't exist
- **Detection**: `load_embedding_or_fail()` checks file
- **Response**: HTTP 500, message "Chưa có file embedding..."
- **Recovery**: User must run `prepare_myface.py`

#### Category B: Invalid Input
- **Error**: Corrupted/invalid image file
- **Detection**: `cv2.imdecode()` returns None
- **Response**: HTTP 400, message "Không đọc được ảnh..."
- **Recovery**: User uploads valid image

#### Category C: No Face Detected
- **Error**: No face in image
- **Detection**: `face_locations` is empty
- **Response**: HTTP 200, success=False, distance=null
- **Recovery**: User uploads image with visible face

#### Category D: Internal Errors
- **Error**: Unexpected exceptions
- **Detection**: try/except blocks
- **Response**: HTTP 500, message with error details
- **Recovery**: Check logs, fix code/environment

### 2. Client Error Handling

#### Web Console (Streamlit)
- **Connection Error**: Display "Không kết nối được backend"
- **Timeout**: Display "Server phản hồi quá lâu"
- **HTTP Error**: Display status code and response text
- **Success**: Parse JSON and display result

#### Mobile App (General Pattern)
- Wrap API calls in try/catch
- Check HTTP status code
- Parse JSON response
- Display appropriate message to user

### 3. Logging Strategy

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# Log levels:
# - INFO: Normal operations (embedding loaded, image processed)
# - WARNING: Recoverable issues (no face in training image)
# - ERROR: Errors that need attention (file read failure)
```

## Testing Strategy

### 1. Unit Testing

**Test `face_utils.py`**:
- `test_load_images_from_folder_success`: Valid folder with images
- `test_load_images_from_folder_not_found`: Non-existent folder
- `test_load_images_from_folder_empty`: Folder with no images
- `test_build_myface_embedding_success`: Valid images with faces
- `test_build_myface_embedding_no_faces`: Images without faces
- `test_compute_face_embedding_with_face`: Image with clear face
- `test_compute_face_embedding_no_face`: Image without face
- `test_compare_with_myface_match`: Same person (distance < threshold)
- `test_compare_with_myface_no_match`: Different person (distance > threshold)

**Test `main.py`**:
- `test_health_check_with_embedding`: Embedding exists
- `test_health_check_without_embedding`: Embedding missing
- `test_recognize_valid_image`: Valid image with face
- `test_recognize_invalid_image`: Corrupted image
- `test_recognize_no_face`: Image without face
- `test_recognize_custom_threshold`: Different threshold values
- `test_rebuild_embedding_success`: Successful rebuild

### 2. Integration Testing

**Test Cases**:

| ID | Scenario | Input | Expected Output |
|----|----------|-------|-----------------|
| IT-01 | Straight face, good lighting | Student face image | is_me=true, distance<0.6 |
| IT-02 | Left tilt | Student face tilted left | is_me=true, distance<0.6 |
| IT-03 | Right tilt | Student face tilted right | is_me=true, distance<0.6 |
| IT-04 | With glasses | Student wearing glasses | is_me=true, distance<0.6 |
| IT-05 | Without glasses | Student without glasses | is_me=true, distance<0.6 |
| IT-06 | Different lighting | Student in dim/bright light | is_me=true, distance<0.6 |
| IT-07 | Different person | Another person's face | is_me=false, distance>0.6 |
| IT-08 | Blurry image | Out of focus image | success=false, distance=null |
| IT-09 | Partially covered | Face with hand/mask | success=false, distance=null |
| IT-10 | No face | Landscape/object image | success=false, distance=null |

### 3. End-to-End Testing

**Web Client Flow**:
1. Start backend server
2. Start Streamlit app
3. Upload test image
4. Verify result displayed correctly
5. Test with different threshold values
6. Test webcam capture (manual)

**Mobile Client Flow** (Manual):
1. Start backend server
2. Open mobile app
3. Capture image from camera
4. Send to backend
5. Verify result displayed
6. Test with gallery images

### 4. Performance Testing

**Metrics to Measure**:
- Embedding generation time (one-time setup)
- API response time for recognition
- Memory usage with embedding loaded
- Concurrent request handling

**Targets**:
- Recognition response: < 2 seconds
- Memory usage: < 500 MB
- Support 10 concurrent requests

### 5. Security Testing

**Considerations**:
- File upload size limits (prevent DoS)
- File type validation (only images)
- API rate limiting (prevent abuse)
- Authentication for rebuild endpoint

## Performance Optimization

### 1. Memory Optimization
- Load embedding once at startup (not per request)
- Use mean embedding (single vector vs. multiple)
- Release image memory after processing

### 2. Response Time Optimization
- Cache embedding in RAM
- Use efficient NumPy operations
- Async file upload handling

### 3. Scalability Considerations
- Stateless API (can run multiple instances)
- Embedding stored on disk (shared storage)
- Consider Redis for multi-user scenarios

## Deployment Considerations

### 1. Development Environment
```bash
# Install dependencies
pip install -r requirements.txt

# Prepare data
python scripts/prepare_myface.py

# Run backend
uvicorn backend.main:app --reload

# Run web console (separate terminal)
streamlit run web_console/app_streamlit.py
```

### 2. Production Environment

**Recommendations**:
- Use Gunicorn with Uvicorn workers
- Set up reverse proxy (Nginx)
- Enable HTTPS
- Configure CORS properly
- Add authentication for sensitive endpoints
- Set up logging to file/service
- Monitor with health check endpoint

**Docker Deployment** (Optional):
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 3. Mobile Integration

**API Base URL**:
- Development: `http://localhost:8000` (emulator)
- Production: `https://api.example.com`

**Request Example** (Flutter):
```dart
var request = http.MultipartRequest(
  'POST',
  Uri.parse('$baseUrl/api/v1/recognize?threshold=0.6')
);
request.files.add(
  await http.MultipartFile.fromPath('file', imagePath)
);
var response = await request.send();
```

## Future Enhancements

### 1. Multi-User Support
- Store multiple embeddings with user IDs
- Return closest match user ID
- Database for user management

### 2. History Logging
- Log all recognition attempts
- Store timestamp, IP, result
- Analytics dashboard

### 3. Advanced Features
- Return face bounding box coordinates
- Support multiple faces in one image
- Liveness detection (anti-spoofing)
- Face quality assessment

### 4. API Improvements
- Batch recognition endpoint
- Webhook notifications
- API key authentication
- Rate limiting

## Conclusion

Thiết kế này cung cấp một hệ thống nhận diện khuôn mặt đơn giản nhưng hiệu quả, với kiến trúc rõ ràng, xử lý lỗi toàn diện, và khả năng mở rộng tốt. Backend FastAPI cung cấp API REST chuẩn cho cả web và mobile client, trong khi Streamlit web console giúp test và demo dễ dàng.
