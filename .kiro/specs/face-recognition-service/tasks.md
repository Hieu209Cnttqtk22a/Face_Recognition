# Implementation Plan

- [x] 1. Set up project structure and configuration





  - Create directory structure: backend/, scripts/, web_console/, data/, myface/
  - Create requirements.txt with all necessary dependencies (face_recognition, opencv-python, fastapi, uvicorn, streamlit, numpy, Pillow, requests)
  - Create backend/config.py with path configurations and default threshold
  - Create backend/__init__.py for package initialization
  - _Requirements: 8.1, 8.2, 8.3_

- [x] 2. Implement core face recognition utilities





  - [x] 2.1 Create face_utils.py with image loading function


    - Implement load_images_from_folder() to scan myface directory for valid image files
    - Add error handling for missing directory and empty folder cases
    - Support jpg, jpeg, png, bmp formats
    - _Requirements: 2.2, 5.1_


  - [x] 2.2 Implement embedding generation logic

    - Create build_myface_embedding() function to process all training images
    - Extract face encodings from each image using face_recognition library
    - Compute mean embedding from all valid encodings
    - Save embedding to data/myface_embedding.npy file
    - Add logging for processing status and warnings
    - _Requirements: 2.3, 2.4, 2.5_


  - [x] 2.3 Implement embedding loading and comparison functions

    - Create load_myface_embedding() to load embedding from file
    - Implement compute_face_embedding_from_image() to extract embedding from single image
    - Create compare_with_myface() to calculate Euclidean distance and determine match
    - Return tuple with is_me boolean, distance value, and Vietnamese message
    - _Requirements: 1.1, 1.2, 1.3, 1.4_

- [x] 3. Build FastAPI backend server






  - [x] 3.1 Create main.py with FastAPI application setup

    - Initialize FastAPI app with title and description
    - Add CORS middleware to allow cross-origin requests
    - Create global variable for cached embedding
    - Implement startup event to load embedding into memory
    - _Requirements: 3.1, 3.5, 6.5_

  - [x] 3.2 Implement health check endpoint


    - Create GET /api/v1/health endpoint
    - Return JSON with status, embedding existence, and default threshold
    - _Requirements: 6.1, 6.2_

  - [x] 3.3 Implement face recognition endpoint


    - Create POST /api/v1/recognize endpoint accepting multipart file upload
    - Add optional threshold query parameter with default value
    - Implement bytes_to_bgr_image() helper to convert uploaded bytes to OpenCV image
    - Call compare_with_myface() and return JSON response
    - Handle all error cases: missing embedding, invalid image, no face detected
    - Return appropriate HTTP status codes (200, 400, 500)
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 5.1, 5.2, 5.3_

  - [x] 3.4 Implement rebuild embedding endpoint


    - Create POST /api/v1/rebuild-embedding endpoint
    - Call build_myface_embedding() to regenerate embedding
    - Reload embedding into memory after successful generation
    - Return success status and message
    - _Requirements: 6.3, 6.4_

- [x] 4. Create data preparation scripts






  - [x] 4.1 Implement webcam capture script

    - Create scripts/capture_myface.py to capture face images from webcam
    - Use OpenCV to open webcam and display live feed
    - Allow user to press 's' to save frame and 'q' to quit
    - Save images to myface/ directory with sequential numbering
    - _Requirements: 2.1_

  - [x] 4.2 Create embedding preparation script


    - Create scripts/prepare_myface.py as wrapper for build_myface_embedding()
    - Add sys.path configuration to import backend modules
    - Call embedding generation function and print confirmation
    - _Requirements: 2.3, 2.4, 2.5_

- [x] 5. Build Streamlit web console






  - [x] 5.1 Create Streamlit app with UI components

    - Create web_console/app_streamlit.py with page configuration
    - Add title and description
    - Create sidebar with threshold slider and mode selection (upload vs webcam)
    - Implement file uploader for image upload mode
    - Implement camera input for webcam capture mode
    - Display uploaded/captured image
    - _Requirements: 4.1, 4.4_


  - [x] 5.2 Implement backend API integration

    - Create helper function to convert PIL image to JPEG bytes
    - Implement recognize button click handler
    - Send POST request to backend /api/v1/recognize endpoint with image file
    - Pass threshold as query parameter
    - Handle connection errors and timeouts with appropriate messages
    - _Requirements: 4.2, 5.4_

  - [x] 5.3 Display recognition results


    - Parse JSON response from backend
    - Display full JSON for transparency
    - Show success/error message based on is_me status
    - Display distance value and threshold
    - Handle error responses from backend
    - _Requirements: 4.3, 4.5_

- [x] 6. Add comprehensive error handling and logging





  - Review all functions in face_utils.py for proper exception handling
  - Add try/except blocks in API endpoints with specific error messages
  - Configure Python logging module with INFO level and timestamp format
  - Add logging statements for key operations (embedding loaded, image processed, errors)
  - Ensure all error responses include descriptive Vietnamese messages
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5_

- [x] 7. Create project documentation





  - Create README.md with project overview and architecture description
  - Document installation steps (venv creation, pip install)
  - Document data preparation process (capture images, run prepare script)
  - Document how to run backend server (uvicorn command)
  - Document how to run web console (streamlit command)
  - Add API documentation with endpoint descriptions and examples
  - Include mobile integration guide with curl example
  - Add troubleshooting section for common issues
  - _Requirements: 8.5_

- [-] 8. Write unit tests for core functionality



  - Create tests/ directory structure
  - Write unit tests for face_utils.py functions (load images, build embedding, compare)
  - Write unit tests for API endpoints using FastAPI TestClient
  - Create test fixtures with sample images (valid face, no face, multiple faces)
  - Test error handling paths (missing embedding, invalid image, no face detected)
  - _Requirements: 1.1, 1.2, 1.3, 2.3, 2.4, 3.2, 5.1, 5.2, 5.3_

- [ ] 9. Perform integration testing
  - Create integration test suite with real images
  - Test recognition with student face in different poses (straight, left tilt, right tilt)
  - Test recognition with glasses on and off
  - Test recognition with different lighting conditions
  - Test recognition with different person's face (should fail)
  - Test with blurry images and partially covered faces
  - Document test results in test report
  - _Requirements: 1.5, 7.1, 7.2, 7.3, 7.4, 7.5_
