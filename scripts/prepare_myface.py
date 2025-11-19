"""
Embedding preparation script.
Generates face embedding from images in myface/ directory.
"""
import sys
from pathlib import Path

# Add project root to Python path to import backend modules
script_dir = Path(__file__).parent
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

from backend.face_utils import build_myface_embedding
from backend.config import EMBEDDING_PATH, MYFACE_DIR

def main():
    print("=" * 60)
    print("Face Embedding Preparation Script")
    print("=" * 60)
    print(f"Source directory: {MYFACE_DIR}")
    print(f"Output file: {EMBEDDING_PATH}")
    print()
    
    try:
        # Build the embedding
        print("Processing images and generating embedding...")
        embedding = build_myface_embedding(EMBEDDING_PATH)
        
        print()
        print("=" * 60)
        print("✓ Success!")
        print(f"✓ Embedding created with shape: {embedding.shape}")
        print(f"✓ Saved to: {EMBEDDING_PATH}")
        print("=" * 60)
        print()
        print("You can now start the backend server:")
        print("  uvicorn backend.main:app --reload")
        
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        print()
        print("Please ensure the myface/ directory exists and contains images.")
        print("You can use scripts/capture_myface.py to capture face images.")
        sys.exit(1)
        
    except ValueError as e:
        print(f"✗ Error: {e}")
        print()
        print("Please add 5-10 face images to the myface/ directory.")
        sys.exit(1)
        
    except RuntimeError as e:
        print(f"✗ Error: {e}")
        print()
        print("Please ensure your images contain clear, visible faces.")
        sys.exit(1)
        
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
