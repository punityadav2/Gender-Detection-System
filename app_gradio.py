"""
Gradio Web App for Gender Detection
Provides browser-based camera access
Run: python app_gradio.py
"""

import gradio as gr
import cv2
import numpy as np
from src.inference import GenderPredictor
from src.core import logger

# Load model once at startup
logger.info("Loading gender detection model...")
predictor = GenderPredictor(model_path='models/best_model.keras')
logger.info("Model loaded successfully!")

def predict_gender(image):
    """
    Predict gender from image - supports multiple faces
    
    Args:
        image: numpy array from Gradio webcam/upload
        
    Returns:
        tuple: (annotated_image, result_text)
    """
    if image is None:
        return None, "No image provided"
    
    try:
        # Import face detector
        from src.inference import FaceDetector
        
        # Initialize face detector
        detector = FaceDetector()
        
        # Detect all faces in the image
        faces = detector.detect_faces(image)
        
        # Create annotated image
        annotated = image.copy()
        
        # Track statistics
        men_count = 0
        women_count = 0
        predictions_list = []
        
        if len(faces) == 0:
            # No faces detected - predict on whole image
            prediction = predictor.predict(image)
            
            # Draw border on whole image
            h, w = annotated.shape[:2]
            color = (0, 255, 0) if prediction['gender'] == 'Woman' else (0, 0, 255)  # BGR: Green for Woman, Red for Man
            
            cv2.rectangle(annotated, (10, 10), (w-10, h-10), color, 5)
            
            label = f"{prediction['gender']}: {prediction['confidence']:.0%}"
            cv2.rectangle(annotated, (10, 10), (w-10, 80), (0, 0, 0), -1)
            cv2.rectangle(annotated, (10, 10), (w-10, 80), color, 3)
            cv2.putText(annotated, label, (30, 55), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            
            if prediction['gender'] == 'Man':
                men_count = 1
            else:
                women_count = 1
            
            predictions_list.append(prediction)
        else:
            # Multiple faces detected
            for i, (x, y, w, h) in enumerate(faces):
                # Extract face
                face_img = detector.extract_face(annotated, (x, y, w, h))
                
                if face_img.size > 0:
                    # Predict gender
                    prediction = predictor.predict(face_img)
                    predictions_list.append(prediction)
                    
                    # Count
                    if prediction['gender'] == 'Man':
                        men_count += 1
                        color = (0, 0, 255)  # Red for men (BGR)
                    else:
                        women_count += 1
                        color = (0, 255, 0)  # Green for women (BGR)
                    
                    # Draw rectangle
                    cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 3)
                    
                    # Draw label
                    label = f"{prediction['gender']}: {prediction['confidence']:.0%}"
                    
                    # Label background
                    (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    cv2.rectangle(annotated, (x, y-35), (x + label_w + 10, y), color, -1)
                    
                    # Label text
                    cv2.putText(annotated, label, (x+5, y-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Create result text
        total_faces = men_count + women_count
        
        result_text = f"""
## 📊 Detection Results

**Total Faces Detected:** {total_faces}  
🔴 **Men:** {men_count}  
🟢 **Women:** {women_count}

---

### Individual Predictions:
"""
        
        for i, pred in enumerate(predictions_list):
            emoji = "👨" if pred['gender'] == 'Man' else "👩"
            color_name = "🔴 Red" if pred['gender'] == 'Man' else "🟢 Green"
            result_text += f"""
**Face #{i+1}:** {emoji} {pred['gender']} ({color_name} box)  
- Confidence: {pred['confidence']:.1%}  
"""
        
        result_text += f"""
---

### Legend:
- 🔴 **Red Box** = Man
- 🟢 **Green Box** = Woman
        """
        
        return annotated, result_text
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return image, f"❌ Error: {str(e)}"

# Create Gradio interface
with gr.Blocks(title="Gender Detection System") as demo:
    gr.Markdown("""
    # 👤 Gender Detection System
    ### Real-time AI-powered gender classification
    
    **Model Accuracy:** 94.81% | **Trained on:** 2,307 images
    """)
    
    with gr.Row():
        with gr.Column():
            # Tabs for different input methods
            with gr.Tabs():
                with gr.Tab("📷 Webcam"):
                    webcam = gr.Image(
                        label="Webcam Feed",
                        type="numpy",
                        sources=["webcam"]
                    )
                    predict_webcam_btn = gr.Button("🔍 Predict from Webcam", variant="primary", size="lg")
                
                with gr.Tab("📁 Upload Image"):
                    upload = gr.Image(
                        label="Upload Image",
                        type="numpy",
                        sources=["upload"]
                    )
                    predict_upload_btn = gr.Button("🔍 Predict from Upload", variant="primary", size="lg")
            
            clear_btn = gr.ClearButton(value="🔄 Clear All")
        
        with gr.Column():
            # Output image
            output_image = gr.Image(label="📊 Result", type="numpy")
            
            # Result text
            output_text = gr.Markdown("### Waiting for prediction...")
    
    # Examples section
    gr.Markdown("""
    ---
    ### 📝 Instructions:
    
    **Using Webcam:**
    1. Click **"Webcam"** tab
    2. Click **"Allow"** when browser asks for camera permission
    3. Click the **camera icon** to capture your photo
    4. Click **"Predict from Webcam"** to analyze
    
    **Using Upload:**
    1. Click **"Upload Image"** tab
    2. Click to upload or drag & drop an image
    3. Click **"Predict from Upload"** to analyze
    
    ### 🎨 Color Coding:
    - 🔴 **Red Box** = Man detected
    - 🟢 **Green Box** = Woman detected
    
    ### 👥 Multiple Faces:
    - Detects **all faces** in the image
    - Shows count of men and women
    - Each face gets its own colored box
    
    ### 💡 Tips:
    - Good lighting improves accuracy
    - Face the camera directly
    - Works with groups of people!
    - Supported formats: JPG, PNG, JPEG
    """)
    
    # Connect buttons to function
    predict_webcam_btn.click(
        fn=predict_gender,
        inputs=[webcam],
        outputs=[output_image, output_text]
    )
    
    predict_upload_btn.click(
        fn=predict_gender,
        inputs=[upload],
        outputs=[output_image, output_text]
    )
    
    # Update clear button
    clear_btn.click(
        lambda: (None, None, "### Waiting for prediction..."),
        outputs=[webcam, upload, output_text]
    )
    
    # Footer
    gr.Markdown("""
    ---
    <div style="text-align: center;">
        <p><strong>Gender Detection System</strong> | Powered by TensorFlow & Gradio</p>
        <p>Model: CNN (3 layers) | Accuracy: 94.81%</p>
    </div>
    """)

if __name__ == "__main__":
    logger.info("="*60)
    logger.info("Starting Gradio Web App")
    logger.info("="*60)
    
    print("\n" + "="*60)
    print("🚀 GENDER DETECTION WEB APP - PUBLIC SHARING ENABLED!")
    print("="*60)
    print("\n📱 The app will open in your browser")
    print("🎥 Grant camera permission when prompted")
    print("\n🌐 PUBLIC LINK FEATURES:")
    print("   ✅ Share link will be generated")
    print("   ✅ Valid for 72 hours")
    print("   ✅ Anyone can access it worldwide!")
    print("   ✅ Perfect for demos and sharing")
    print("\n💡 Look for the 'Running on public URL:' message below")
    print("   Copy that link and share it with anyone!")
    print("\n" + "="*60 + "\n")
    
    # Launch app
    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,
        share=True,  # ✅ CREATE PUBLIC LINK!
        show_error=True,
        inbrowser=True  # Auto-open in browser
    )
