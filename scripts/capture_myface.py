"""
Webcam capture script for collecting face images.
Press 's' to save current frame, 'q' to quit.
"""
import cv2
import os
from pathlib import Path

def main():
    # Get project root and myface directory
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    myface_dir = project_root / "myface"
    
    # Ensure myface directory exists
    myface_dir.mkdir(exist_ok=True)
    
    # Find next available image number
    existing_images = list(myface_dir.glob("img_*.jpg"))
    if existing_images:
        numbers = []
        for img in existing_images:
            try:
                num = int(img.stem.split("_")[1])
                numbers.append(num)
            except (IndexError, ValueError):
                continue
        next_num = max(numbers) + 1 if numbers else 1
    else:
        next_num = 1
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Webcam opened successfully!")
    print("Press 's' to save current frame")
    print("Press 'q' to quit")
    print(f"Images will be saved to: {myface_dir}")
    
    saved_count = 0
    
    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Failed to capture frame")
            break
        
        # Display the frame
        cv2.imshow('Capture MyFace - Press S to save, Q to quit', frame)
        
        # Wait for key press
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s') or key == ord('S'):
            # Save the current frame
            filename = f"img_{next_num:02d}.jpg"
            filepath = myface_dir / filename
            cv2.imwrite(str(filepath), frame)
            print(f"Saved: {filename}")
            next_num += 1
            saved_count += 1
        
        elif key == ord('q') or key == ord('Q'):
            # Quit
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nCapture session complete!")
    print(f"Total images saved: {saved_count}")
    print(f"Images location: {myface_dir}")

if __name__ == "__main__":
    main()
