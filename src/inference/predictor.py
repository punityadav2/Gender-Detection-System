import cv2
import numpy as np
from pathlib import Path
from tensorflow import keras
from src.core import logger, ModelError

class GenderPredictor:
    """Predicts gender from face images"""
    
    def __init__(self, model_path='models/best_model.keras', target_size=96):
        self.model_path = Path(model_path)
        self.target_size = target_size
        self.model = None
        
        # Load model
        self.load_model()
        
    def load_model(self):
        """Load the trained model"""
        if not self.model_path.exists():
            raise ModelError(f"Model not found at {self.model_path}")
            
        self.model = keras.models.load_model(self.model_path)
        logger.info(f"Model loaded from {self.model_path}")
        
    def preprocess_face(self, face_image):
        """
        Preprocess face for prediction
        
        Args:
            face_image: BGR image from cv2
            
        Returns:
            Preprocessed image ready for model
        """
        # Resize
        resized = cv2.resize(face_image, (self.target_size, self.target_size))
        
        # Normalize
        normalized = resized.astype('float32') / 255.0
        
        # Add batch dimension
        batch = np.expand_dims(normalized, axis=0)
        
        return batch
    
    def predict(self, face_image):
        """
        Predict gender from face image
        
        Args:
            face_image: BGR image from cv2
            
        Returns:
            dict with 'gender' and 'confidence'
        """
        # Preprocess
        processed = self.preprocess_face(face_image)
        
        # Predict
        prediction = self.model.predict(processed, verbose=0)[0][0]
        
        # Convert to label
        # Model outputs: 0 = Man, 1 = Woman
        if prediction > 0.5:
            gender = "Woman"
            confidence = prediction
        else:
            gender = "Man"
            confidence = 1 - prediction
            
        return {
            'gender': gender,
            'confidence': float(confidence),
            'raw_prediction': float(prediction)
        }
    
    def predict_batch(self, face_images):
        """
        Predict gender for multiple faces
        
        Args:
            face_images: List of face images
            
        Returns:
            List of prediction dicts
        """
        results = []
        
        for face in face_images:
            result = self.predict(face)
            results.append(result)
            
        return results
