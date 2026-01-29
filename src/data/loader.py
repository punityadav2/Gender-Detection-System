import cv2
from pathlib import Path
import numpy as np
from src.core import logger, DataError

class DataLoader:
    def __init__(self, data_path):
        self.data_path = Path(data_path)
        
    def load_all(self):
        """Load all images and labels"""
        images = []
        labels = []
        
        # Load man images (label=0)
        man_dir = self.data_path / 'man'
        for img_file in man_dir.glob('*.jpg'):
            try:
                img = cv2.imread(str(img_file))
                images.append(img)
                labels.append(0)
            except Exception as e:
                logger.warning(f"Failed to load {img_file}: {e}")
        
        # Load woman images (label=1)
        woman_dir = self.data_path / 'woman'
        for img_file in woman_dir.glob('*.jpg'):
            try:
                img = cv2.imread(str(img_file))
                images.append(img)
                labels.append(1)
            except Exception as e:
                logger.warning(f"Failed to load {img_file}: {e}")
        
        if not images:
            raise DataError("No images found in data directory")
        
        logger.info(f"Loaded {len(images)} images")
        return np.array(images, dtype=object), np.array(labels)