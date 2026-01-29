import pytest
from src.data import DataLoader, Preprocessor, split_dataset

def test_loader():
    loader = DataLoader('data/raw')
    images, labels = loader.load_all()
    assert len(images) > 0
    assert len(labels) > 0

def test_preprocessor():
    loader = DataLoader('data/raw')
    images, labels = loader.load_all()
    
    preprocessor = Preprocessor(96)
    processed = preprocessor.normalize(images)
    
    assert processed.shape[-1] == 3
    assert processed.max() <= 1.0
    assert processed.min() >= 0.0

def test_split():
    loader = DataLoader('data/raw')
    images, labels = loader.load_all()
    
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        images, labels
    )
    
    assert len(X_train) > 0
    assert len(X_val) > 0
    assert len(X_test) > 0