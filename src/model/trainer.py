import numpy as np
from pathlib import Path
from tensorflow import keras
from src.core import logger, ModelError
from src.model.cnn_model import GenderCNN

class ModelTrainer:
    """Handles model training and validation"""
    
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.cnn = GenderCNN()
        self.history = None
        
    def train(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=20,
        batch_size=32,
        learning_rate=0.001
    ):
        """Train the model"""
        
        # Build and compile model
        model = self.cnn.compile_model(learning_rate=learning_rate)
        
        # Define callbacks
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                filepath=str(self.model_dir / 'best_model.keras'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                verbose=1
            )
        ]
        
        logger.info(f"Starting training for {epochs} epochs...")
        logger.info(f"Train samples: {len(X_train)}, Val samples: {len(X_val)}")
        
        # Train the model
        self.history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Training completed!")
        return self.history
    
    def evaluate(self, X_test, y_test):
        """Evaluate model on test set"""
        if self.cnn.model is None:
            raise ModelError("Model not trained yet")
            
        logger.info("Evaluating model on test set...")
        test_loss, test_accuracy = self.cnn.model.evaluate(X_test, y_test, verbose=0)
        
        logger.info(f"Test Loss: {test_loss:.4f}")
        logger.info(f"Test Accuracy: {test_accuracy:.4f}")
        
        return {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy
        }
    
    def save_model(self, filename='final_model.keras'):
        """Save the trained model"""
        if self.cnn.model is None:
            raise ModelError("No model to save")
            
        save_path = self.model_dir / filename
        self.cnn.model.save(save_path)
        logger.info(f"Model saved to {save_path}")
        return save_path
    
    def get_training_metrics(self):
        """Get training metrics from history"""
        if self.history is None:
            return None
            
        return {
            'train_accuracy': self.history.history['accuracy'][-1],
            'val_accuracy': self.history.history['val_accuracy'][-1],
            'train_loss': self.history.history['loss'][-1],
            'val_loss': self.history.history['val_loss'][-1]
        }
