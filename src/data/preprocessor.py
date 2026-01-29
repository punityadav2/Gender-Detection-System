import cv2
import numpy as np
from src.core import logger

class Preprocessor:
    def __init__(self, target_size=96):
        self.target_size = target_size
    
    def normalize(self, images):
        """Resize and normalize images"""
        processed = []
        
        for img in images:
            # Resize
            resized = cv2.resize(img, (self.target_size, self.target_size))
            # Normalize
            normalized = resized.astype("float32") / 255.0
            processed.append(normalized)
        
        logger.info(f"Preprocessed {len(processed)} images")
        return np.array(processed)