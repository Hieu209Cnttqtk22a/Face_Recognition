# Requirements Document

## Introduction

Hệ thống nhận diện khuôn mặt cá nhân là một dịch vụ backend được xây dựng bằng Python, cung cấp khả năng nhận diện khuôn mặt sinh viên thông qua API REST. Hệ thống phục vụ cho cả ứng dụng web và mobile, sử dụng thư viện face_recognition và OpenCV để xử lý ảnh và trích xuất đặc trưng khuôn mặt.

## Glossary

- **Backend Service**: Dịch vụ máy chủ FastAPI xử lý các yêu cầu nhận diện khuôn mặt
- **Face Embedding**: Vector đặc trưng 128 chiều đại diện cho khuôn mặt, được trích xuất bởi face_recognition
- **Recognition API**: API REST endpoint nhận ảnh và trả về kết quả nhận diện
- **Web Console**: Giao diện web Streamlit để test và demo hệ thống
- **Distance Threshold**: Ngưỡng khoảng cách Euclidean để quyết định có phải là sinh viên hay không
- **MyFace Dataset**: Tập ảnh khuôn mặt của sinh viên được sử dụng để tạo embedding đại diện

## Requirements

### Requirement 1

**User Story:** Là một sinh viên, tôi muốn hệ thống nhận diện chính xác khuôn mặt của tôi từ ảnh, để xác thực danh tính của tôi

#### Acceptance Criteria

1. WHEN THE Backend Service receives an image containing the student's face, THE Backend Service SHALL extract face embedding and compare with stored embedding
2. WHEN THE distance between embeddings is less than or equal to Distance Threshold, THE Backend Service SHALL return recognition result with is_me equals true
3. WHEN THE distance between embeddings is greater than Distance Threshold, THE Backend Service SHALL return recognition result with is_me equals false
4. THE Backend Service SHALL calculate and return the Euclidean distance value between the two embeddings
5. WHEN THE image contains the student's face in different poses (straight, left tilt, right tilt), THE Backend Service SHALL recognize the face correctly with distance less than 0.6

### Requirement 2

**User Story:** Là một sinh viên, tôi muốn chuẩn bị dữ liệu khuôn mặt của mình, để hệ thống có thể học và nhận diện tôi

#### Acceptance Criteria

1. THE Backend Service SHALL provide a script to capture face images from webcam
2. THE Backend Service SHALL accept 5 to 10 face images in MyFace Dataset directory
3. WHEN THE prepare script is executed, THE Backend Service SHALL load all valid images from MyFace Dataset
4. WHEN THE Backend Service processes each image in MyFace Dataset, THE Backend Service SHALL extract face embedding from the image
5. WHEN THE Backend Service completes processing all images, THE Backend Service SHALL compute mean embedding and save to data directory as npy file

### Requirement 3

**User Story:** Là một developer, tôi muốn tích hợp API nhận diện vào ứng dụng web hoặc mobile, để người dùng có thể sử dụng chức năng nhận diện

#### Acceptance Criteria

1. THE Recognition API SHALL expose POST endpoint at path /api/v1/recognize
2. WHEN THE Recognition API receives multipart form data with image file, THE Recognition API SHALL process the image and return JSON response
3. THE Recognition API SHALL accept optional threshold query parameter with default value 0.6
4. THE Recognition API SHALL return JSON response containing success status, is_me boolean, distance value, threshold value, and message string
5. THE Recognition API SHALL enable CORS to allow requests from web and mobile applications

### Requirement 4

**User Story:** Là một sinh viên, tôi muốn test hệ thống nhận diện qua giao diện web đơn giản, để kiểm tra độ chính xác trước khi tích hợp vào ứng dụng chính

#### Acceptance Criteria

1. THE Web Console SHALL provide interface to upload image file or capture from webcam
2. WHEN THE user clicks recognize button, THE Web Console SHALL send image to Recognition API via HTTP POST request
3. THE Web Console SHALL display recognition result including is_me status and distance value
4. THE Web Console SHALL allow user to adjust Distance Threshold via slider control
5. WHEN THE Recognition API returns error, THE Web Console SHALL display error message to user

### Requirement 5

**User Story:** Là một developer, tôi muốn hệ thống xử lý các trường hợp ngoại lệ một cách rõ ràng, để ứng dụng hoạt động ổn định và dễ debug

#### Acceptance Criteria

1. WHEN THE Face Embedding file does not exist, THE Backend Service SHALL return HTTP 500 error with message indicating missing embedding file
2. WHEN THE uploaded image file is corrupted or invalid format, THE Recognition API SHALL return HTTP 400 error with message indicating invalid image
3. WHEN THE Recognition API cannot detect any face in the image, THE Recognition API SHALL return success false with distance null and appropriate message
4. THE Backend Service SHALL log all errors with timestamp and error details using Python logging module
5. WHEN THE Backend Service encounters internal error during processing, THE Recognition API SHALL return HTTP 500 error with error description

### Requirement 6

**User Story:** Là một developer, tôi muốn hệ thống cung cấp các API bổ trợ, để quản lý và kiểm tra trạng thái hệ thống

#### Acceptance Criteria

1. THE Backend Service SHALL expose GET endpoint at path /api/v1/health to check service status
2. WHEN THE health endpoint is called, THE Backend Service SHALL return JSON with status, embedding existence, and default threshold
3. THE Backend Service SHALL expose POST endpoint at path /api/v1/rebuild-embedding to regenerate embedding
4. WHEN THE rebuild endpoint is called, THE Backend Service SHALL execute embedding generation process and reload embedding into memory
5. WHEN THE Backend Service starts, THE Backend Service SHALL load Face Embedding into memory to optimize response time

### Requirement 7

**User Story:** Là một sinh viên, tôi muốn hệ thống nhận diện chính xác trong các điều kiện khác nhau, để đảm bảo tính thực tế của ứng dụng

#### Acceptance Criteria

1. WHEN THE image shows student wearing glasses, THE Backend Service SHALL recognize the face correctly with distance less than 0.6
2. WHEN THE image shows student without glasses, THE Backend Service SHALL recognize the face correctly with distance less than 0.6
3. WHEN THE image has different lighting conditions, THE Backend Service SHALL recognize the face correctly with distance less than 0.6
4. WHEN THE image contains a different person's face, THE Backend Service SHALL return is_me false with distance greater than 0.6
5. WHEN THE image is blurry or face is partially covered, THE Backend Service SHALL return appropriate message indicating face not detected

### Requirement 8

**User Story:** Là một developer, tôi muốn cài đặt và cấu hình hệ thống dễ dàng, để triển khai nhanh chóng

#### Acceptance Criteria

1. THE Backend Service SHALL provide requirements.txt file listing all Python dependencies
2. THE Backend Service SHALL provide config.py file with configurable paths and threshold values
3. THE Backend Service SHALL create necessary directories automatically if they do not exist
4. THE Backend Service SHALL support Python version 3.8 or higher
5. THE Backend Service SHALL provide clear documentation for installation and setup process
