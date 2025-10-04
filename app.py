"""
Streamlit Web App for AI vs Real Image Detection
A user-friendly interface for detecting AI-generated vs real images
"""

import streamlit as st
import cv2
import numpy as np
import time
from PIL import Image
import io
import os
import sys
import threading

# Add the detector module path
sys.path.append('.')

from detector import AIImageDetector
import tempfile

# Page configuration
st.set_page_config(
    page_title="AI Image Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1e88e5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .real-image {
        background-color: #e8f5e8;
        border-left: 5px solid #4caf50;
    }
    .ai-image {
        background-color: #ffeaa7;
        border-left: 5px solid #fdcb6e;
    }
    .uncertain-image {
        background-color: #e3f2fd;
        border-left: 5px solid #2196f3;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

def initialize_detector():
    """Initialize the AI detector"""
    try:
        detector = AIImageDetector(models_dir="models/")
        detector.load_model("best_model")
        
        # Validate that the model was loaded properly
        if not hasattr(detector, 'model') or detector.model is None:
            return None, "Model failed to load properly"
        
        return detector, None
    except Exception as e:
        return None, str(e)

def process_image(detector, uploaded_file):
    """Process uploaded image and return results"""
    try:
        # Convert uploaded file to image
        image = Image.open(uploaded_file)
        
        # Convert PIL image to OpenCV format
        img_array = np.array(image)
        if len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Save temporarily for processing
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            cv2.imwrite(tmp_file.name, img_array)
            
            # Process with detector
            start_time = time.time()
            probability, confidence, explanation = detector.predict_image(tmp_file.name)
            end_time = time.time()
            
            # Clean up
            os.unlink(tmp_file.name)
            
            processing_time = end_time - start_time
            
            # Validate prediction results
            if probability is None:
                return {
                    'success': False,
                    'error': 'Model prediction returned None - possibly no face detected or model error'
                }
            
            return {
                'probability': probability,
                'confidence': confidence if confidence is not None else "Unknown",
                'explanation': explanation if explanation is not None else "No explanation available",
                'processing_time': processing_time,
                'success': True,
                'error': None
            }
            
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

def capture_from_camera():
    """Capture image from camera using OpenCV"""
    try:
        # Initialize camera
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            return None, "Camera not accessible"
        
        # Set camera properties for better quality
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Capture frame
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return None, "Failed to capture image"
        
        # Convert BGR to RGB for PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        
        return pil_image, None
        
    except Exception as e:
        return None, str(e)

def process_camera_image(detector, pil_image):
    """Process camera captured image"""
    try:
        # Convert PIL to OpenCV format
        img_array = np.array(pil_image)
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Save temporarily for processing
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            cv2.imwrite(tmp_file.name, img_bgr)
            
            # Process with detector
            start_time = time.time()
            probability, confidence, explanation = detector.predict_image(tmp_file.name)
            end_time = time.time()
            
            # Clean up
            os.unlink(tmp_file.name)
            
            processing_time = end_time - start_time
            
            # Validate prediction results
            if probability is None:
                return {
                    'success': False,
                    'error': 'Camera image prediction returned None - possibly no face detected or model error'
                }
            
            return {
                'probability': probability,
                'confidence': confidence if confidence is not None else "Unknown",
                'explanation': explanation if explanation is not None else "No explanation available",
                'processing_time': processing_time,
                'success': True,
                'error': None
            }
            
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

def display_results(result, uploaded_image):
    """Display the detection results"""
    if not result['success']:
        st.error(f"Error processing image: {result['error']}")
        return
    
    probability = result['probability']
    confidence = result['confidence']
    explanation = result['explanation']
    processing_time = result['processing_time']
    
    # Validate results and provide defaults if None
    if probability is None:
        st.error("❌ Model prediction failed - probability is None")
        return
    
    if confidence is None:
        confidence = "Unknown"
    
    if explanation is None:
        explanation = "Unable to generate explanation"
    
    # Determine classification
    if probability > 0.5:
        classification = "AI-Generated"
        certainty = f"{probability:.1%}"
        box_class = "ai-image"
        emoji = "🤖"
    else:
        classification = "Real"
        certainty = f"{(1-probability):.1%}"
        box_class = "real-image"
        emoji = "📸"
    
    # Display results in columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📸 Uploaded Image")
        st.image(uploaded_image, caption="Your uploaded image", width="stretch")
    
    with col2:
        st.subheader("🔍 Detection Results")
        
        # Main result box
        st.markdown(f"""
        <div class="result-box {box_class}">
            <h2 style="margin: 0; color: #333;">{emoji} {classification}</h2>
            <p style="font-size: 1.2rem; margin: 0.5rem 0;"><strong>Certainty: {certainty}</strong></p>
        </div>
        """, unsafe_allow_html=True)
        
        # Metrics
        col2a, col2b, col2c = st.columns(3)
        
        with col2a:
            st.markdown(f"""
            <div class="metric-card">
                <h4>AI Probability</h4>
                <h2 style="color: #e74c3c;">{probability:.3f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2b:
            st.markdown(f"""
            <div class="metric-card">
                <h4>Confidence</h4>
                <h2 style="color: #3498db;">{confidence}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2c:
            st.markdown(f"""
            <div class="metric-card">
                <h4>Processing Time</h4>
                <h2 style="color: #27ae60;">{processing_time:.2f}s</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Explanation
        st.subheader("💡 Explanation")
        st.info(explanation)
        
        # Performance indicator
        if processing_time < 60:
            st.success(f"✅ Processing completed in {processing_time:.2f} seconds (Target: <60s)")
        else:
            st.warning(f"⚠️ Processing took {processing_time:.2f} seconds (Target: <60s)")

def main():
    """Main Streamlit app"""
    
    # Header
    st.markdown('<h1 class="main-header">🔍 AI Image Detector</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar information
    with st.sidebar:
        st.header("ℹ️ About")
        st.write("""
        This app detects whether an image is AI-generated or real using advanced machine learning techniques.
        
        **Features:**
        - 🎯 Probability score (0.0-1.0)
        - 📊 Confidence level assessment
        - 💬 Human-readable explanations
        - ⚡ Fast processing (<60 seconds)
        """)
        
        st.header("📋 Instructions")
        st.write("""
        **Option 1: Upload Image**
        1. Upload an image (JPG, PNG, etc.)
        2. Wait for processing
        3. View the results and explanation
        
        **Option 2: Camera Capture**
        1. Click "Capture from Camera"
        2. Allow camera access
        3. Click capture to take photo
        4. Get instant AI detection!
        """)
        
        st.header("🔧 Technical Details")
        st.write("""
        - **Model**: Linear SVM with 180+ features
        - **Features**: Texture, frequency, statistical, edge analysis
        - **Accuracy**: ~68% AUC on test set
        - **Processing**: Face detection + feature extraction
        """)
    
    # Initialize detector
    with st.spinner("🔄 Loading AI detection model..."):
        detector, error = initialize_detector()
    
    if detector is None:
        st.error(f"❌ Failed to load detector: {error}")
        st.info("💡 Make sure the model has been trained and saved in '../ai_detector/models/'")
        return
    
    st.success("✅ AI Detection Model Loaded Successfully!")
    
    # Create tabs for different input methods
    tab1, tab2 = st.tabs(["📤 Upload Image", "📷 Camera Capture"])
    
    with tab1:
        # File uploader
        st.subheader("📤 Upload Image for Detection")
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
            help="Upload any image to detect if it's AI-generated or real"
        )
        
        if uploaded_file is not None:
            # Display loading message
            with st.spinner("🔍 Analyzing image... This may take a moment."):
                # Process the image
                result = process_image(detector, uploaded_file)
            
            # Display results
            if result['success']:
                display_results(result, uploaded_file)
                
                # Additional information
                st.markdown("---")
                st.subheader("📈 Detection Process")
                with st.expander("View technical details"):
                    st.write(f"""
                    **Processing Steps:**
                    1. Face detection and extraction
                    2. Feature extraction (193+ features)
                    3. Model prediction using Linear SVM
                    4. Confidence assessment
                    5. Explanation generation
                    
                    **Model Information:**
                    - Model Type: {detector.model_name if hasattr(detector, 'model_name') else 'Unknown'}
                    - Features: Texture (LBP, GLCM), Frequency (DCT, FFT), Statistical, Edge, Color, Skin Analysis
                    - Processing Time: {result['processing_time']:.3f} seconds
                    """)
            else:
                st.error(f"❌ Processing failed: {result.get('error', 'Unknown error')}")
                st.warning("""
                **🎯 This might be because:**
                - No face was detected in the image
                - The face is too small, blurry, or at an angle
                - The image quality is too low
                - The lighting is poor
                
                **💡 Try uploading:**
                - A clear, front-facing photo of a person
                - Good lighting and resolution
                - Face should be clearly visible and centered
                - Portrait photos work best
                """)
        else:
            # Sample images section
            st.subheader("🖼️ No Image Uploaded")
            st.info("👆 Please upload an image above to start detection")
            
            # Example results
            st.subheader("📊 Example Results")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                **Real Image Example:**
                - AI Probability: 0.175
                - Confidence: Medium
                - Classification: Real
                - Processing: 0.18s
                """)
            
            with col2:
                st.markdown("""
                **AI-Generated Example:**
                - AI Probability: 0.847
                - Confidence: High  
                - Classification: AI-Generated
                - Processing: 0.15s
                """)
    
    with tab2:
        # Camera capture section
        st.subheader("📷 Live Camera Detection")
        st.write("Capture your face in real-time and get instant AI vs Real detection!")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            if st.button("📸 Capture from Camera", type="primary", use_container_width=True):
                with st.spinner("📷 Accessing camera and capturing image..."):
                    captured_image, error = capture_from_camera()
                
                if captured_image is not None:
                    # Display captured image
                    st.image(captured_image, caption="📸 Captured Image", width="stretch")
                    
                    # Process the captured image
                    with st.spinner("🔍 Analyzing your face... Please wait."):
                        camera_result = process_camera_image(detector, captured_image)
                    
                    # Display results
                    if camera_result['success']:
                        display_results(camera_result, captured_image)
                        
                        # Real-time detection info
                        st.markdown("---")
                        st.subheader("📊 Live Detection Results")
                        
                        col_res1, col_res2, col_res3 = st.columns(3)
                        
                        with col_res1:
                            st.metric("🎯 Detection Speed", f"{camera_result['processing_time']:.2f}s")
                        
                        with col_res2:
                            classification = "Real Person" if camera_result['probability'] < 0.5 else "AI-Generated"
                            st.metric("🤖 Classification", classification)
                        
                        with col_res3:
                            confidence_color = "🟢" if camera_result['confidence'] == "High" else "🟡" if camera_result['confidence'] == "Medium" else "🔴"
                            st.metric("📊 Confidence", f"{confidence_color} {camera_result['confidence']}")
                        
                        # Technical details for camera capture
                        with st.expander("🔍 Camera Detection Technical Details"):
                            st.write(f"""
                            **Real-time Processing:**
                            - Camera Resolution: 640x480
                            - Face Detection: OpenCV Haar Cascades
                            - Feature Extraction: 193+ AI-specific features
                            - Model: Linear SVM with enhanced texture analysis
                            - Total Processing Time: {camera_result['processing_time']:.3f} seconds
                            
                            **AI Detection Features Used:**
                            - Skin texture analysis and pore detection
                            - Facial microstructure patterns
                            - Laplacian variance for smoothness detection
                            - Local Binary Patterns for texture uniformity
                            - Edge and gradient analysis
                            """)
                    else:
                        st.error(f"❌ Error processing camera image: {camera_result['error']}")
                else:
                    st.error(f"❌ Camera Error: {error}")
                    st.info("""
                    **Camera Troubleshooting:**
                    - Make sure your camera is connected and working
                    - Allow camera permissions in your browser
                    - Close other applications that might be using the camera
                    - Try refreshing the page and clicking capture again
                    """)
        
        # Camera instructions
        st.markdown("---")
        st.subheader("📋 Camera Tips for Best Results")
        
        col_tip1, col_tip2 = st.columns(2)
        
        with col_tip1:
            st.markdown("""
            **🎯 For Accurate Detection:**
            - Look directly at the camera
            - Ensure good lighting on your face
            - Keep your face centered in frame
            - Avoid heavy makeup or filters
            """)
        
        with col_tip2:
            st.markdown("""
            **⚡ Technical Requirements:**
            - Working webcam/camera
            - Browser camera permissions
            - Good internet connection
            - Desktop/laptop recommended
            """)

if __name__ == "__main__":
    main()
