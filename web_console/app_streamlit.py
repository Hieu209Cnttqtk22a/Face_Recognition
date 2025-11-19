"""
Streamlit Web Console for Face Recognition System
Provides a web interface to test face recognition functionality.
"""

import streamlit as st
import requests
from PIL import Image
from io import BytesIO

# Backend API configuration
BACKEND_URL = "http://localhost:8000"

# Page configuration
st.set_page_config(
    page_title="Face Recognition Console",
    page_icon="👤",
    layout="centered"
)

# Title and description
st.title("👤 Face Recognition Console")
st.markdown("""
Hệ thống nhận diện khuôn mặt sinh viên. Upload ảnh hoặc chụp từ webcam để kiểm tra.
""")

# Sidebar configuration
st.sidebar.header("⚙️ Cấu hình")

# Threshold slider
threshold = st.sidebar.slider(
    "Distance Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.6,
    step=0.05,
    help="Ngưỡng khoảng cách để quyết định có phải là sinh viên hay không"
)

# Mode selection
mode = st.sidebar.radio(
    "Chọn chế độ",
    options=["📁 Upload ảnh", "📷 Chụp từ webcam"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.info(f"Backend URL: {BACKEND_URL}")


def pil_image_to_jpeg_bytes(pil_image: Image.Image) -> bytes:
    """
    Convert PIL Image to JPEG bytes for API upload.
    
    Args:
        pil_image: PIL Image object
        
    Returns:
        JPEG image as bytes
    """
    buffer = BytesIO()
    # Convert to RGB if necessary (e.g., RGBA images)
    if pil_image.mode in ("RGBA", "LA", "P"):
        pil_image = pil_image.convert("RGB")
    pil_image.save(buffer, format="JPEG", quality=95)
    buffer.seek(0)
    return buffer.getvalue()


def recognize_face(image_bytes: bytes, threshold_value: float) -> dict:
    """
    Send image to backend API for face recognition.
    
    Args:
        image_bytes: Image data as bytes
        threshold_value: Distance threshold for recognition
        
    Returns:
        JSON response from API or error dict
    """
    try:
        # Prepare multipart form data
        files = {"file": ("image.jpg", image_bytes, "image/jpeg")}
        params = {"threshold": threshold_value}
        
        # Send POST request to recognition endpoint
        response = requests.post(
            f"{BACKEND_URL}/api/v1/recognize",
            files=files,
            params=params,
            timeout=10
        )
        
        # Return JSON response
        return response.json()
        
    except requests.exceptions.ConnectionError:
        return {
            "error": True,
            "message": "❌ Không kết nối được backend. Vui lòng kiểm tra server đã chạy chưa."
        }
    except requests.exceptions.Timeout:
        return {
            "error": True,
            "message": "⏱️ Server phản hồi quá lâu. Vui lòng thử lại."
        }
    except requests.exceptions.RequestException as e:
        return {
            "error": True,
            "message": f"❌ Lỗi kết nối: {str(e)}"
        }
    except Exception as e:
        return {
            "error": True,
            "message": f"❌ Lỗi không xác định: {str(e)}"
        }


# Main content area
image_to_process = None

if mode == "📁 Upload ảnh":
    # File uploader mode
    uploaded_file = st.file_uploader(
        "Chọn ảnh khuôn mặt",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Upload ảnh chứa khuôn mặt cần nhận diện"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image_to_process = Image.open(uploaded_file)
        st.image(image_to_process, caption="Ảnh đã upload", use_container_width=True)

else:
    # Webcam capture mode
    camera_image = st.camera_input(
        "Chụp ảnh từ webcam",
        help="Nhấn nút để chụp ảnh từ webcam"
    )
    
    if camera_image is not None:
        # Display captured image
        image_to_process = Image.open(camera_image)
        st.image(image_to_process, caption="Ảnh đã chụp", use_container_width=True)

# Recognition button and results
if image_to_process is not None:
    st.markdown("---")
    
    # Recognize button
    if st.button("🔍 Nhận diện", type="primary", use_container_width=True):
        with st.spinner("Đang xử lý..."):
            # Convert PIL image to JPEG bytes
            img_bytes = pil_image_to_jpeg_bytes(image_to_process)
            
            # Call recognition API
            result = recognize_face(img_bytes, threshold)
            
            # Display results
            st.markdown("### 📊 Kết quả")
            
            # Check for connection errors
            if result.get("error"):
                st.error(result["message"])
            else:
                # Display full JSON response for transparency
                st.json(result)
                
                # Display formatted result
                if result.get("success"):
                    is_me = result.get("is_me")
                    distance = result.get("distance")
                    message = result.get("message", "")
                    
                    if is_me:
                        st.success(f"✅ {message}")
                    else:
                        st.warning(f"⚠️ {message}")
                    
                    # Display distance and threshold
                    if distance is not None:
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Distance", f"{distance:.4f}")
                        with col2:
                            st.metric("Threshold", f"{threshold:.2f}")
                        
                        # Visual indicator
                        if distance <= threshold:
                            st.progress(distance / threshold, text="✅ Dưới ngưỡng")
                        else:
                            st.progress(1.0, text="❌ Vượt ngưỡng")
                else:
                    # Recognition failed (no face detected, etc.)
                    st.error(f"❌ {result.get('message', 'Không nhận diện được')}")
                    
                    if result.get("distance") is None:
                        st.info("💡 Không phát hiện khuôn mặt trong ảnh. Vui lòng thử ảnh khác.")

else:
    # No image selected
    st.info("👆 Vui lòng chọn ảnh hoặc chụp từ webcam để bắt đầu.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 0.9em;'>
    Face Recognition System | Backend API: FastAPI | Frontend: Streamlit
</div>
""", unsafe_allow_html=True)
