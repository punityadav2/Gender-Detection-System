import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src.core import logger

class GenderCNN:
    """Simple CNN for gender classification"""
    
    def __init__(self, input_shape=(96, 96, 3)):
        self.input_shape = input_shape
        self.model = None
        
    def build_model(self):
        """Build the CNN architecture"""
        
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),
            
            # Conv Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')  # Binary classification
        ])
        
        self.model = model
        logger.info(f"Model built successfully")
        return model
    
    def compile_model(self, learning_rate=0.001):
        """Compile the model"""
        if self.model is None:
            self.build_model()
            
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info("Model compiled successfully")
        return self.model
    
    def summary(self):
        """Print model summary"""
        if self.model is None:
            self.build_model()
        return self.model.summary()
