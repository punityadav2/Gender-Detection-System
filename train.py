"""
Training script for Gender Detection Model
Run this to train the model on your dataset
"""

from src.data import DataLoader, Preprocessor, split_dataset
from src.model import ModelTrainer
from src.core import logger

def main():
    """Main training pipeline"""
    
    logger.info("="*60)
    logger.info("Starting Gender Detection Model Training")
    logger.info("="*60)
    
    # Step 1: Load data
    logger.info("\n[Step 1/5] Loading data...")
    loader = DataLoader('data/raw')
    images, labels = loader.load_all()
    logger.info(f"✓ Loaded {len(images)} images")
    
    # Step 2: Preprocess
    logger.info("\n[Step 2/5] Preprocessing images...")
    preprocessor = Preprocessor(target_size=96)
    X = preprocessor.normalize(images)
    logger.info(f"✓ Preprocessed to shape: {X.shape}")
    
    # Step 3: Split dataset
    logger.info("\n[Step 3/5] Splitting dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, labels)
    logger.info(f"✓ Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Step 4: Train model
    logger.info("\n[Step 4/5] Training model...")
    trainer = ModelTrainer(model_dir='models')
    
    history = trainer.train(
        X_train, y_train,
        X_val, y_val,
        epochs=20,
        batch_size=32,
        learning_rate=0.001
    )
    
    # Get training metrics
    metrics = trainer.get_training_metrics()
    logger.info("\nTraining Metrics:")
    logger.info(f"  Final Train Accuracy: {metrics['train_accuracy']:.4f}")
    logger.info(f"  Final Val Accuracy: {metrics['val_accuracy']:.4f}")
    
    # Step 5: Evaluate on test set
    logger.info("\n[Step 5/5] Evaluating on test set...")
    test_results = trainer.evaluate(X_test, y_test)
    logger.info(f"✓ Test Accuracy: {test_results['test_accuracy']:.4f}")
    
    # Save final model
    logger.info("\nSaving final model...")
    model_path = trainer.save_model('gender_model.keras')
    logger.info(f"✓ Model saved to: {model_path}")
    
    logger.info("\n" + "="*60)
    logger.info("Training Complete! 🎉")
    logger.info("="*60)
    logger.info(f"\nFinal Results:")
    logger.info(f"  Test Accuracy: {test_results['test_accuracy']:.2%}")
    logger.info(f"  Model Location: {model_path}")
    logger.info(f"\nBest model saved at: models/best_model.keras")

if __name__ == '__main__':
    main()
