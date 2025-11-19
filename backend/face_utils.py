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
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    
    if not folder.is_dir():
        raise FileNotFoundError(f"Path is not a directory: {folder}")
    
    # Supported image formats
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    # Collect all valid image files
    image_paths = []
    for file_path in folder.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in valid_extensions:
            image_paths.append(file_path)
    
    if not image_paths:
        raise ValueError(f"No valid image files found in folder: {folder}")
    
    logger.info(f"Found {len(image_paths)} valid image(s) in {folder}")
    return image_paths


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
    from backend.config import MYFACE_DIR
    
    # Load all image paths
    image_paths = load_images_from_folder(MYFACE_DIR)
    
    all_encodings = []
    
    for img_path in image_paths:
        try:
            # Load image using face_recognition library
            image = face_recognition.load_image_file(str(img_path))
            
            # Detect face locations
            face_locations = face_recognition.face_locations(image)
            
            if not face_locations:
                logger.warning(f"No face detected in image: {img_path.name}")
                continue
            
            # Extract face encodings (128-d vectors)
            face_encodings = face_recognition.face_encodings(image, face_locations)
            
            if face_encodings:
                # Use the first face if multiple faces detected
                encoding = face_encodings[0]
                all_encodings.append(encoding)
                logger.info(f"Successfully extracted encoding from: {img_path.name}")
            else:
                logger.warning(f"Could not extract encoding from: {img_path.name}")
                
        except Exception as e:
            logger.error(f"Error processing image {img_path.name}: {e}")
            continue
    
    if not all_encodings:
        raise RuntimeError("No valid face embeddings extracted from any image")
    
    # Compute mean embedding
    mean_embedding = np.mean(all_encodings, axis=0)
    logger.info(f"Computed mean embedding from {len(all_encodings)} face(s)")
    
    # Ensure parent directory exists
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save embedding to file
    np.save(save_path, mean_embedding)
    logger.info(f"Saved embedding to: {save_path}")
    
    return mean_embedding


def load_myface_embedding(path: Path) -> Optional[np.ndarray]:
    """
    Load embedding from file.
    
    Args:
        path: Path to the embedding .npy file
        
    Returns:
        Embedding vector (128-d numpy array) or None if file doesn't exist
    """
    if not path.exists():
        logger.warning(f"Embedding file does not exist: {path}")
        return None
    
    try:
        embedding = np.load(path)
        logger.info(f"Loaded embedding from: {path}")
        return embedding
    except Exception as e:
        logger.error(f"Error loading embedding from {path}: {e}")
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
        # Convert BGR to RGB (face_recognition uses RGB)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        # Detect face locations
        face_locations = face_recognition.face_locations(image_rgb)
        
        if not face_locations:
            logger.warning("No face detected in the image")
            return None
        
        # Extract face encodings
        face_encodings = face_recognition.face_encodings(image_rgb, face_locations)
        
        if not face_encodings:
            logger.warning("Could not extract face encoding")
            return None
        
        # Return the first face encoding
        encoding = face_encodings[0]
        logger.info("Successfully extracted face embedding from image")
        return encoding
        
    except Exception as e:
        logger.error(f"Error computing face embedding: {e}")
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
    # Extract embedding from the input image
    image_embedding = compute_face_embedding_from_image(image_bgr)
    
    if image_embedding is None:
        return (False, None, "Không phát hiện khuôn mặt trong ảnh.")
    
    # Compute Euclidean distance
    distance = np.linalg.norm(image_embedding - myface_embedding)
    
    # Determine if it's a match
    is_me = distance <= threshold
    
    # Create Vietnamese message
    if is_me:
        message = f"Kết luận: ĐÚNG là sinh viên. (Khoảng cách: {distance:.4f}, Ngưỡng: {threshold})"
    else:
        message = f"Kết luận: KHÔNG phải sinh viên. (Khoảng cách: {distance:.4f}, Ngưỡng: {threshold})"
    
    logger.info(f"Comparison result - is_me: {is_me}, distance: {distance:.4f}, threshold: {threshold}")
    
    return (is_me, distance, message)
