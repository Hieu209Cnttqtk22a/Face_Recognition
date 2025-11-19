"""
Configuration module for face recognition backend.
Centralizes all path configurations and default values.
"""

from pathlib import Path

# Base directory (project root)
BASE_DIR = Path(__file__).resolve().parent.parent

# Directory containing training face images
MYFACE_DIR = BASE_DIR / "myface"

# Directory for storing embeddings and data
DATA_DIR = BASE_DIR / "data"

# Full path to embedding file
EMBEDDING_PATH = DATA_DIR / "myface_embedding.npy"

# Default distance threshold for face recognition
DEFAULT_DISTANCE_THRESHOLD = 0.6

# Create data directory if it doesn't exist
DATA_DIR.mkdir(exist_ok=True)
