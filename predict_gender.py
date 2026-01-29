"""
Simple Gender Prediction on Face Images
Works directly on cropped face images (no face detection needed)
Usage: python predict_gender.py path/to/face_image.jpg
"""

import sys
import cv2
from pathlib import Path
from src.inference import GenderPredictor
from src.core import logger

def main():
    if len(sys.argv) < 2:
        print("\n" + "="*60)
        print("GENDER PREDICTION TOOL")
        print("="*60)
        print("\nUsage: python predict_gender.py path/to/image.jpg")
        print("\nExamples:")
        print("  python predict_gender.py data/raw/woman/face_0.jpg")
        print("  python predict_gender.py data/raw/man/face_0.jpg")
        print("\n" + "="*60)
        return
    
    image_path = Path(sys.argv[1])
    
    if not image_path.exists():
        print(f"\n❌ Error: Image not found at {image_path}\n")
        return
    
    # Load image
    img = cv2.imread(str(image_path))
    
    if img is None:
        print(f"\n❌ Error: Failed to load image\n")
        return
    
    print("\n" + "="*60)
    print("GENDER PREDICTION")
    print("="*60)
    print(f"\n📁 Image: {image_path.name}")
    print(f"📏 Size: {img.shape[1]}x{img.shape[0]} pixels")
    
    # Load predictor
    print("\n⏳ Loading model...")
    predictor = GenderPredictor(model_path='models/best_model.keras')
    
    # Predict
    print("🔍 Analyzing...")
    prediction = predictor.predict(img)
    
    # Display results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    
    gender_emoji = "👨" if prediction['gender'] == 'Man' else "👩"
    
    print(f"\n{gender_emoji} Gender:     {prediction['gender']}")
    print(f"📊 Confidence: {prediction['confidence']:.2%}")
    print(f"🔢 Raw Score:  {prediction['raw_prediction']:.4f}")
    
    # Confidence bar
    bar_length = int(prediction['confidence'] * 40)
    bar = "█" * bar_length + "░" * (40 - bar_length)
    print(f"\n{bar} {prediction['confidence']:.1%}")
    
    print("\n" + "="*60)
    
    # Interpretation
    if prediction['confidence'] > 0.9:
        print("✅ Very confident prediction!")
    elif prediction['confidence'] > 0.7:
        print("✓ Confident prediction")
    else:
        print("⚠️  Low confidence - image may be unclear")
    
    print("="*60 + "\n")

if __name__ == '__main__':
    main()
