"""
Real-time Gender Detection from Webcam
Press 'q' to quit
Press 'd' to toggle face detection mode
"""

import cv2
from src.inference import FaceDetector, GenderPredictor
from src.core import logger

def draw_prediction_with_face(frame, face_box, prediction):
    """Draw bounding box and label on frame (when face detected)"""
    x, y, w, h = face_box
    
    # Choose color based on gender
    color = (255, 105, 180) if prediction['gender'] == 'Woman' else (30, 144, 255)
    
    # Draw rectangle
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    
    # Prepare label
    label = f"{prediction['gender']}: {prediction['confidence']:.0%}"
    
    # Draw label background
    (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, y-30), (x + label_w + 10, y), color, -1)
    
    # Draw label text
    cv2.putText(frame, label, (x+5, y-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return frame

def draw_prediction_fullframe(frame, prediction):
    """Draw prediction on full frame (no face detection)"""
    h, w = frame.shape[:2]
    
    # Choose color based on gender
    color = (255, 105, 180) if prediction['gender'] == 'Woman' else (30, 144, 255)
    
    # Gender emoji
    gender_emoji = "👨 MAN" if prediction['gender'] == 'Man' else "👩 WOMAN"
    
    # Draw large label at top
    label = f"{gender_emoji}"
    confidence = f"Confidence: {prediction['confidence']:.1%}"
    
    # Background box
    cv2.rectangle(frame, (10, 10), (w-10, 120), (0, 0, 0), -1)
    cv2.rectangle(frame, (10, 10), (w-10, 120), color, 3)
    
    # Text
    cv2.putText(frame, label, (30, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    cv2.putText(frame, confidence, (30, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Confidence bar
    bar_width = int((w - 40) * prediction['confidence'])
    cv2.rectangle(frame, (20, h-40), (20 + bar_width, h-20), color, -1)
    cv2.rectangle(frame, (20, h-40), (w-20, h-20), (255, 255, 255), 2)
    
    return frame

def main():
    """Main webcam application"""
    
    logger.info("="*60)
    logger.info("Starting Real-time Gender Detection")
    logger.info("="*60)
    
    # Initialize components
    logger.info("Loading face detector...")
    detector = FaceDetector()
    
    logger.info("Loading gender predictor...")
    predictor = GenderPredictor(model_path='models/best_model.keras')
    
    logger.info("Opening webcam...")
    
    # Try different camera indices
    cap = None
    for camera_index in [0, 1, 2]:
        logger.info(f"Trying camera index {camera_index}...")
        test_cap = cv2.VideoCapture(camera_index)
        if test_cap.isOpened():
            cap = test_cap
            logger.info(f"✓ Successfully opened camera at index {camera_index}")
            break
        else:
            test_cap.release()
    
    if cap is None or not cap.isOpened():
        logger.error("Failed to open webcam on any camera index")
        print("\n" + "="*60)
        print("❌ WEBCAM NOT FOUND")
        print("="*60)
        print("\nPlease check:")
        print("  1. Webcam is connected")
        print("  2. No other app is using the webcam (Teams, Zoom, etc.)")
        print("  3. Camera permissions are granted")
        print("\nAlternative: Use predict_gender.py for image files")
        print("  python predict_gender.py data/raw/woman/face_0.jpg")
        print("="*60 + "\n")
        return
    
    logger.info("Webcam opened successfully!")
    
    # Settings
    use_face_detection = True
    frame_count = 0
    last_prediction = None
    
    print("\n" + "="*60)
    print("WEBCAM CONTROLS")
    print("="*60)
    print("  'q' - Quit")
    print("  'd' - Toggle face detection mode")
    print("="*60 + "\n")
    
    try:
        while True:
            # Read frame
            ret, frame = cap.read()
            
            if not ret:
                logger.warning("Failed to read frame")
                break
            
            frame_count += 1
            
            # Process every 2nd frame for performance
            if frame_count % 2 == 0:
                if use_face_detection:
                    # Mode 1: Detect faces first
                    faces = detector.detect_faces(frame)
                    
                    if len(faces) > 0:
                        # Process each face
                        for face_box in faces:
                            face_img = detector.extract_face(frame, face_box)
                            
                            if face_img.size > 0:
                                prediction = predictor.predict(face_img)
                                last_prediction = prediction
                                frame = draw_prediction_with_face(frame, face_box, prediction)
                                
                                # Print to terminal
                                print(f"\r👤 {prediction['gender']}: {prediction['confidence']:.0%}  ", end='', flush=True)
                else:
                    # Mode 2: Predict on whole frame (no face detection)
                    prediction = predictor.predict(frame)
                    last_prediction = prediction
                    frame = draw_prediction_fullframe(frame, prediction)
                    
                    # Print to terminal
                    print(f"\r👤 {prediction['gender']}: {prediction['confidence']:.0%}  ", end='', flush=True)
            
            # Add mode indicator
            mode_text = "Mode: Face Detection ON" if use_face_detection else "Mode: Full Frame"
            cv2.putText(frame, mode_text, (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Add instructions
            cv2.putText(frame, "Press 'q' to quit | 'd' to toggle mode", (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Display
            cv2.imshow('Gender Detection', frame)
            
            # Check for keys
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                logger.info("Quit key pressed")
                break
            elif key == ord('d'):
                use_face_detection = not use_face_detection
                mode = "Face Detection" if use_face_detection else "Full Frame"
                logger.info(f"Switched to {mode} mode")
                print(f"\n\n🔄 Switched to {mode} mode\n")
                
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("\n")
        logger.info("Webcam closed")
        logger.info("="*60)
        logger.info("Application ended")
        logger.info("="*60)

if __name__ == '__main__':
    main()
