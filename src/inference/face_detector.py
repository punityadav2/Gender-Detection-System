import cv2
import numpy as np
from src.core import logger

class FaceDetector:
    """Detects faces using Haar Cascade"""
    
    def __init__(self):
        # Load pre-trained Haar Cascade
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            raise ValueError("Failed to load Haar Cascade")
            
        logger.info("Face detector initialized")
    
    def detect_faces(self, image):
        """
        Detect faces in an image
        
        Args:
            image: BGR image from cv2
            
        Returns:
            List of (x, y, w, h) tuples for each detected face
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        return faces
    
    def extract_face(self, image, face_box, margin=20):
        """
        Extract face region from image with margin
        
        Args:
            image: Full image
            face_box: (x, y, w, h) tuple
            margin: Pixels to add around face
            
        Returns:
            Cropped face image
        """
        x, y, w, h = face_box
        
        # Add margin
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(image.shape[1], x + w + margin)
        y2 = min(image.shape[0], y + h + margin)
        
        # Extract face
        face = image[y1:y2, x1:x2]
        
        return face
