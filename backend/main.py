"""
FastAPI backend server for face recognition service.
Provides REST API endpoints for face recognition, health checks, and embedding management.
"""

import logging
from typing import Optional
import numpy as np
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import cv2

from backend.config import EMBEDDING_PATH, DEFAULT_DISTANCE_THRESHOLD
from backend.face_utils import (
    load_myface_embedding,
    build_myface_embedding,
    compare_with_myface
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize FastAPI application
app = FastAPI(
    title="Face Recognition Service",
    description="Backend API for personal face recognition system",
    version="1.0.0"
)

# Add CORS middleware to allow cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (configure for production)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variable for cached embedding
MYFACE_EMBEDDING: Optional[np.ndarray] = None


@app.on_event("startup")
async def startup_event():
    """
    Startup event handler to load embedding into memory.
    Runs when the FastAPI application starts.
    """
    global MYFACE_EMBEDDING
    
    try:
        logger.info("=" * 60)
        logger.info("Starting Face Recognition Service...")
        logger.info(f"Embedding path: {EMBEDDING_PATH}")
        
        # Load embedding into memory
        MYFACE_EMBEDDING = load_myface_embedding(EMBEDDING_PATH)
        
        if MYFACE_EMBEDDING is not None:
            logger.info(f"Embedding loaded successfully into memory (shape: {MYFACE_EMBEDDING.shape})")
            logger.info("Service is ready to accept requests")
        else:
            logger.warning("Embedding file not found. Please run prepare_myface.py first.")
            logger.warning("Service started but recognition endpoint will return errors until embedding is created")
        
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")
        logger.warning("Service started with errors - some endpoints may not work correctly")



@app.get("/api/v1/health")
def health_check():
    """
    Health check endpoint to verify service status.
    
    Returns:
        JSON with status, embedding existence, and default threshold
    """
    try:
        logger.info("Health check requested")
        
        embedding_exists = MYFACE_EMBEDDING is not None
        
        response = {
            "status": "ok",
            "embedding_exists": embedding_exists,
            "threshold_default": DEFAULT_DISTANCE_THRESHOLD
        }
        
        if not embedding_exists:
            logger.warning("Health check: Embedding not loaded")
        
        return response
        
    except Exception as e:
        logger.error(f"Error in health check: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi kiểm tra trạng thái: {str(e)}"
        )



def bytes_to_bgr_image(image_bytes: bytes):
    """
    Helper function to convert uploaded bytes to OpenCV BGR image.
    
    Args:
        image_bytes: Raw image bytes from file upload
        
    Returns:
        OpenCV BGR image (numpy array) or None if conversion fails
    """
    try:
        if not image_bytes:
            logger.error("Empty image bytes received")
            return None
        
        logger.info(f"Converting image bytes (size: {len(image_bytes)} bytes)")
        
        # Convert bytes to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        
        if nparr.size == 0:
            logger.error("Failed to create numpy array from bytes")
            return None
        
        # Decode image
        image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image_bgr is None:
            logger.error("Failed to decode image - possibly corrupted or unsupported format")
            return None
        
        logger.info(f"Successfully decoded image with shape: {image_bgr.shape}")
        return image_bgr
        
    except Exception as e:
        logger.error(f"Unexpected error converting bytes to image: {str(e)}")
        return None


@app.post("/api/v1/recognize")
async def recognize_face(
    file: UploadFile = File(...),
    threshold: float = Query(DEFAULT_DISTANCE_THRESHOLD, ge=0.0, le=2.0)
):
    """
    Face recognition endpoint that accepts image upload and returns recognition result.
    
    Args:
        file: Uploaded image file (multipart/form-data)
        threshold: Optional distance threshold (default: 0.6)
        
    Returns:
        JSON response with recognition result
        
    Status Codes:
        200: Success (even if no face detected)
        400: Invalid image file
        500: Server error (missing embedding, etc.)
    """
    try:
        logger.info("=" * 60)
        logger.info(f"Recognition request received - filename: {file.filename}, threshold: {threshold}")
        
        # Check if embedding is loaded
        if MYFACE_EMBEDDING is None:
            logger.error("Recognition failed: Embedding not loaded")
            raise HTTPException(
                status_code=500,
                detail="Chưa có file embedding. Vui lòng chạy prepare_myface.py trước."
            )
        
        # Validate file
        if not file.filename:
            logger.error("No filename provided")
            raise HTTPException(
                status_code=400,
                detail="Không có file được upload."
            )
        
        # Read uploaded file bytes
        try:
            image_bytes = await file.read()
            logger.info(f"Read {len(image_bytes)} bytes from uploaded file")
        except Exception as e:
            logger.error(f"Failed to read uploaded file: {str(e)}")
            raise HTTPException(
                status_code=400,
                detail=f"Không thể đọc file upload: {str(e)}"
            )
        
        # Convert bytes to OpenCV image
        image_bgr = bytes_to_bgr_image(image_bytes)
        
        if image_bgr is None:
            logger.error("Failed to decode image from bytes")
            raise HTTPException(
                status_code=400,
                detail="Không đọc được ảnh. Vui lòng upload file ảnh hợp lệ (jpg, png, bmp)."
            )
        
        # Compare with stored embedding
        is_me, distance, message = compare_with_myface(
            image_bgr,
            MYFACE_EMBEDDING,
            threshold
        )
        
        # Build response
        response = {
            "success": True,
            "is_me": is_me,
            "distance": float(distance) if distance is not None else None,
            "threshold": threshold,
            "message": message
        }
        
        logger.info(f"Recognition complete - is_me: {is_me}, distance: {distance}")
        logger.info("=" * 60)
        
        return response
        
    except HTTPException:
        # Re-raise HTTP exceptions
        logger.info("=" * 60)
        raise
    except Exception as e:
        logger.error(f"Unexpected error during recognition: {str(e)}")
        logger.info("=" * 60)
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi xử lý không xác định: {str(e)}"
        )



@app.post("/api/v1/rebuild-embedding")
def rebuild_embedding():
    """
    Rebuild embedding from myface directory.
    Regenerates the embedding from all images in the myface folder and reloads it into memory.
    
    Returns:
        JSON response with success status and message
        
    Note: Should be protected with authentication in production
    """
    global MYFACE_EMBEDDING
    
    try:
        logger.info("=" * 60)
        logger.info("Rebuild embedding request received")
        logger.info(f"Current embedding status: {'Loaded' if MYFACE_EMBEDDING is not None else 'Not loaded'}")
        
        # Regenerate embedding from myface images
        logger.info("Starting embedding generation process...")
        new_embedding = build_myface_embedding(EMBEDDING_PATH)
        
        if new_embedding is None:
            logger.error("Embedding generation returned None")
            raise RuntimeError("Không thể tạo embedding. Vui lòng kiểm tra log để biết chi tiết.")
        
        # Reload embedding into memory
        MYFACE_EMBEDDING = new_embedding
        
        logger.info(f"Embedding rebuilt and reloaded successfully (shape: {MYFACE_EMBEDDING.shape})")
        logger.info("=" * 60)
        
        return {
            "success": True,
            "message": "Đã tạo lại embedding thành công."
        }
        
    except FileNotFoundError as e:
        logger.error(f"File not found during rebuild: {str(e)}")
        logger.info("=" * 60)
        raise HTTPException(
            status_code=400,
            detail=f"Lỗi: {str(e)}"
        )
    except ValueError as e:
        logger.error(f"Value error during rebuild: {str(e)}")
        logger.info("=" * 60)
        raise HTTPException(
            status_code=400,
            detail=f"Lỗi: {str(e)}"
        )
    except RuntimeError as e:
        logger.error(f"Runtime error during rebuild: {str(e)}")
        logger.info("=" * 60)
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Unexpected error during rebuild: {str(e)}")
        logger.info("=" * 60)
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi không xác định: {str(e)}"
        )
