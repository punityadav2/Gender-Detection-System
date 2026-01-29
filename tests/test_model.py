import pytest
import numpy as np
from src.model import GenderCNN, ModelTrainer

def test_model_build():
    """Test if model builds correctly"""
    cnn = GenderCNN(input_shape=(96, 96, 3))
    model = cnn.build_model()
    
    assert model is not None
    assert len(model.layers) > 0
    
def test_model_compile():
    """Test if model compiles"""
    cnn = GenderCNN(input_shape=(96, 96, 3))
    model = cnn.compile_model()
    
    assert model is not None
    assert model.optimizer is not None
    
def test_model_prediction_shape():
    """Test if model outputs correct shape"""
    cnn = GenderCNN(input_shape=(96, 96, 3))
    model = cnn.compile_model()
    
    # Create dummy input
    dummy_input = np.random.rand(1, 96, 96, 3).astype('float32')
    
    # Predict
    output = model.predict(dummy_input, verbose=0)
    
    # Check shape
    assert output.shape == (1, 1)
    assert 0 <= output[0][0] <= 1  # Sigmoid output

def test_trainer_initialization():
    """Test if trainer initializes"""
    trainer = ModelTrainer(model_dir='models')
    
    assert trainer.model_dir.exists()
    assert trainer.cnn is not None
