"""
Face recognition utilities for the face recognition service.
Provides functions for loading images, generating embeddings, and comparing faces.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import face_recognition
import cv2

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def load_images_from_folder(folder: Path) -> List[Path]:
    """
    Load all valid image paths from folder.
    
    Args:
        folder: Path to directory containing images
        
    Returns:
        List of Path objects for valid image files
        
    Raises:
        FileNotFoundError: If folder doesn't exist
        ValueError: If no images found in folder
    """
    try:
        if not folder.exists():
            logger.error(f"Folder does not exist: {folder}")
            raise FileNotFoundError(f"Thư mục không tồn tại: {folder}")
        
        if not folder.is_dir():
            logger.error(f"Path is not a directory: {folder}")
            raise FileNotFoundError(f"Đường dẫn không phải là thư mục: {folder}")
        
        # Supported image formats
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        # Collect all valid image files
        image_paths = []
        for file_path in folder.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in valid_extensions:
                image_paths.append(file_path)
        
        if not image_paths:
            logger.error(f"No valid image files found in folder: {folder}")
            raise ValueError(f"Không tìm thấy file ảnh hợp lệ trong thư mục: {folder}")
        
        logger.info(f"Found {len(image_paths)} valid image(s) in {folder}")
        return image_paths
        
    except (FileNotFoundError, ValueError):
        # Re-raise expected exceptions
        raise
    except Exception as e:
        logger.error(f"Unexpected error while loading images from folder {folder}: {e}")
        raise RuntimeError(f"Lỗi không xác định khi đọc thư mục: {str(e)}")


def build_myface_embedding(save_path: Path) -> np.ndarray:
    """
    Create mean embedding from myface images.
    
    Process:
        1. Load all images from MYFACE_DIR
        2. For each image:
           - Detect face locations
           - Extract face encoding (128-d vector)
           - Skip if no face detected
        3. Compute mean of all encodings
        4. Save to file
    
    Args:
        save_path: Path where the embedding will be saved
        
    Returns:
        Mean embedding vector (128-d numpy array)
        
    Raises:
        RuntimeError: If no valid embeddings extracted from any image
    """
    try:
        from backend.config import MYFACE_DIR
        
        logger.info(f"Starting embedding generation from {MYFACE_DIR}")
        
        # Load all image paths
        image_paths = load_images_from_folder(MYFACE_DIR)
        
        all_encodings = []
        processed_count = 0
        error_count = 0
        
        for img_path in image_paths:
            try:
                logger.info(f"Processing image: {img_path.name}")
                
                # Load image using face_recognition library
                image = face_recognition.load_image_file(str(img_path))
                
                # Detect face locations
                face_locations = face_recognition.face_locations(image)
                
                if not face_locations:
                    logger.warning(f"No face detected in image: {img_path.name}")
                    error_count += 1
                    continue
                
                if len(face_locations) > 1:
                    logger.warning(f"Multiple faces detected in {img_path.name}, using first face")
                
                # Extract face encodings (128-d vectors)
                face_encodings = face_recognition.face_encodings(image, face_locations)
                
                if face_encodings:
                    # Use the first face if multiple faces detected
                    encoding = face_encodings[0]
                    all_encodings.append(encoding)
                    processed_count += 1
                    logger.info(f"Successfully extracted encoding from: {img_path.name}")
                else:
                    logger.warning(f"Could not extract encoding from: {img_path.name}")
                    error_count += 1
                    
            except Exception as e:
                logger.error(f"Error processing image {img_path.name}: {str(e)}")
                error_count += 1
                continue
        
        logger.info(f"Processing complete: {processed_count} successful, {error_count} failed")
        
        if not all_encodings:
            logger.error("No valid face embeddings extracted from any image")
            raise RuntimeError("Không thể trích xuất embedding từ bất kỳ ảnh nào. Vui lòng kiểm tra lại ảnh trong thư mục myface.")
        
        # Compute mean embedding
        mean_embedding = np.mean(all_encodings, axis=0)
        logger.info(f"Computed mean embedding from {len(all_encodings)} face(s)")
        
        # Ensure parent directory exists
        try:
            save_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.error(f"Failed to create directory {save_path.parent}: {e}")
            raise RuntimeError(f"Không thể tạo thư mục lưu trữ: {str(e)}")
        
        # Save embedding to file
        try:
            np.save(save_path, mean_embedding)
            logger.info(f"Saved embedding to: {save_path}")
        except Exception as e:
            logger.error(f"Failed to save embedding to {save_path}: {e}")
            raise RuntimeError(f"Không thể lưu file embedding: {str(e)}")
        
        return mean_embedding
        
    except (FileNotFoundError, ValueError, RuntimeError):
        # Re-raise expected exceptions
        raise
    except Exception as e:
        logger.error(f"Unexpected error during embedding generation: {str(e)}")
        raise RuntimeError(f"Lỗi không xác định khi tạo embedding: {str(e)}")


def load_myface_embedding(path: Path) -> Optional[np.ndarray]:
    """
    Load embedding from file.
    
    Args:
        path: Path to the embedding .npy file
        
    Returns:
        Embedding vector (128-d numpy array) or None if file doesn't exist
    """
    try:
        if not path.exists():
            logger.warning(f"Embedding file does not exist: {path}")
            return None
        
        if not path.is_file():
            logger.error(f"Path exists but is not a file: {path}")
            return None
        
        embedding = np.load(path)
        
        # Validate embedding shape
        if embedding.shape != (128,):
            logger.error(f"Invalid embedding shape: {embedding.shape}, expected (128,)")
            return None
        
        logger.info(f"Loaded embedding from: {path} (shape: {embedding.shape})")
        return embedding
        
    except np.lib.npyio.NpzFile as e:
        logger.error(f"Invalid numpy file format at {path}: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error loading embedding from {path}: {str(e)}")
        return None


def compute_face_embedding_from_image(image_bgr) -> Optional[np.ndarray]:
    """
    Extract embedding from single image.
    
    Args:
        image_bgr: OpenCV BGR image (numpy array)
        
    Returns:
        128-d embedding vector or None if no face detected
    """
    try:
        # Validate input
        if image_bgr is None:
            logger.error("Input image is None")
            return None
        
        if not isinstance(image_bgr, np.ndarray):
            logger.error(f"Invalid image type: {type(image_bgr)}, expected numpy.ndarray")
            return None
        
        if len(image_bgr.shape) != 3:
            logger.error(f"Invalid image shape: {image_bgr.shape}, expected 3 dimensions")
            return None
        
        logger.info(f"Processing image with shape: {image_bgr.shape}")
        
        # Convert BGR to RGB (face_recognition uses RGB)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        # Detect face locations
        face_locations = face_recognition.face_locations(image_rgb)
        
        if not face_locations:
            logger.warning("No face detected in the image")
            return None
        
        if len(face_locations) > 1:
            logger.warning(f"Multiple faces detected ({len(face_locations)}), using first face")
        
        # Extract face encodings
        face_encodings = face_recognition.face_encodings(image_rgb, face_locations)
        
        if not face_encodings:
            logger.warning("Could not extract face encoding despite detecting face location")
            return None
        
        # Return the first face encoding
        encoding = face_encodings[0]
        logger.info(f"Successfully extracted face embedding from image (shape: {encoding.shape})")
        return encoding
        
    except cv2.error as e:
        logger.error(f"OpenCV error while processing image: {str(e)}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error computing face embedding: {str(e)}")
        return None


def compare_with_myface(
    image_bgr,
    myface_embedding: np.ndarray,
    threshold: float
) -> Tuple[bool, Optional[float], str]:
    """
    Compare image with stored embedding.
    
    Args:
        image_bgr: OpenCV BGR image to compare
        myface_embedding: Stored embedding vector to compare against
        threshold: Distance threshold for matching
        
    Returns:
        Tuple of (is_me, distance, message):
        - is_me: True if distance <= threshold
        - distance: Euclidean distance or None if no face detected
        - message: Vietnamese description of the result
    """
    try:
        # Validate inputs
        if myface_embedding is None:
            logger.error("Stored embedding is None")
            return (False, None, "Lỗi: Embedding chưa được tải.")
        
        if not isinstance(myface_embedding, np.ndarray):
            logger.error(f"Invalid embedding type: {type(myface_embedding)}")
            return (False, None, "Lỗi: Embedding không hợp lệ.")
        
        if threshold < 0:
            logger.warning(f"Invalid threshold value: {threshold}, using absolute value")
            threshold = abs(threshold)
        
        logger.info(f"Starting face comparison with threshold: {threshold}")
        
        # Extract embedding from the input image
        image_embedding = compute_face_embedding_from_image(image_bgr)
        
        if image_embedding is None:
            logger.warning("No face detected in input image")
            return (False, None, "Không phát hiện khuôn mặt trong ảnh.")
        
        # Compute Euclidean distance
        distance = float(np.linalg.norm(image_embedding - myface_embedding))
        
        # Determine if it's a match
        is_me = distance <= threshold
        
        # Create Vietnamese message
        if is_me:
            message = f"Kết luận: ĐÚNG là sinh viên. (Khoảng cách: {distance:.4f}, Ngưỡng: {threshold})"
            logger.info(f"Match found - distance: {distance:.4f} <= threshold: {threshold}")
        else:
            message = f"Kết luận: KHÔNG phải sinh viên. (Khoảng cách: {distance:.4f}, Ngưỡng: {threshold})"
            logger.info(f"No match - distance: {distance:.4f} > threshold: {threshold}")
        
        return (is_me, distance, message)
        
    except Exception as e:
        logger.error(f"Unexpected error during face comparison: {str(e)}")
        return (False, None, f"Lỗi không xác định khi so sánh khuôn mặt: {str(e)}")
