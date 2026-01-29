import pytest
import numpy as np
import cv2
from src.inference import FaceDetector, GenderPredictor

def test_face_detector_init():
    """Test face detector initialization"""
    detector = FaceDetector()
    assert detector.face_cascade is not None

def test_face_detector_on_image():
    """Test face detection on a dummy image"""
    detector = FaceDetector()
    
    # Create a dummy image
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Detect faces (should return empty on black image)
    faces = detector.detect_faces(dummy_img)
    
    assert isinstance(faces, (list, np.ndarray))

def test_predictor_loads_model():
    """Test if predictor loads the model"""
    predictor = GenderPredictor(model_path='models/best_model.keras')
    
    assert predictor.model is not None

def test_predictor_prediction():
    """Test if predictor makes predictions"""
    predictor = GenderPredictor(model_path='models/best_model.keras')
    
    # Create dummy face image
    dummy_face = np.random.randint(0, 255, (96, 96, 3), dtype=np.uint8)
    
    # Predict
    result = predictor.predict(dummy_face)
    
    # Check result structure
    assert 'gender' in result
    assert 'confidence' in result
    assert result['gender'] in ['Man', 'Woman']
    assert 0 <= result['confidence'] <= 1

def test_predictor_preprocess():
    """Test preprocessing"""
    predictor = GenderPredictor(model_path='models/best_model.keras')
    
    # Create dummy face
    dummy_face = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
    
    # Preprocess
    processed = predictor.preprocess_face(dummy_face)
    
    # Check shape
    assert processed.shape == (1, 96, 96, 3)
    assert processed.max() <= 1.0
    assert processed.min() >= 0.0
