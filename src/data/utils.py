from sklearn.model_selection import train_test_split
from src.core import logger

def split_dataset(X, y, train_split=0.7, val_split=0.15, test_split=0.15):
    """Split into train/val/test"""
    
    # Split into train and temp (val+test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, train_size=train_split, random_state=42
    )
    
    # Split temp into val and test
    val_ratio = val_split / (val_split + test_split)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, train_size=val_ratio, random_state=42
    )
    
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test