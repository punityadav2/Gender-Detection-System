# Gender Detection System

A production-ready deep learning application for real-time gender classification using Convolutional Neural Networks (CNN). Features a web-based interface with webcam support, multiple face detection, and public sharing capabilities.



## Features

- **High Accuracy**: 94.81% test accuracy on 2,307 images
- **Real-time Detection**: Live webcam gender classification
- **Multiple Faces**: Detects and classifies all people in frame
- **Color-Coded Results**: Red boxes for men, green boxes for women
- **Dual Input Modes**: Webcam capture or image upload
- **Public Sharing**: Generate shareable links (72-hour validity)
- **Production Ready**: Clean code, comprehensive tests, full documentation


## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/punityadav2/Gender-Detection-System.git
cd Gender-Detection-System

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Application

```bash
# Launch web interface
python app_gradio.py
```

The app will open at `http://localhost:7860/` with a public shareable link.

## Usage

### Web Interface

1. **Webcam Mode**:
   - Click the "Webcam" tab
   - Allow camera permissions
   - Capture your photo
   - Click "Predict from Webcam"

2. **Upload Mode**:
   - Click the "Upload Image" tab
   - Upload or drag-drop an image
   - Click "Predict from Upload"

### Command Line Tools

```bash
# Predict gender from image file
python predict_gender.py data/raw/woman/face_0.jpg

# Run OpenCV webcam (alternative)
python run_webcam.py

# Train the model
python train.py
```

## Model Architecture

```
Input (96x96x3)
    ↓
Conv2D (32 filters) → MaxPool → Dropout (0.25)
    ↓
Conv2D (64 filters) → MaxPool → Dropout (0.25)
    ↓
Conv2D (128 filters) → MaxPool → Dropout (0.25)
    ↓
Flatten → Dense (256) → Dropout (0.5)
    ↓
Output (Sigmoid)
```

**Training Details**:
- Optimizer: Adam (lr=0.001)
- Loss: Binary Crossentropy
- Batch Size: 32
- Epochs: 20 (with early stopping)
- Data Split: 70% train, 15% validation, 15% test

## Performance

| Metric | Score |
|--------|-------|
| Test Accuracy | **94.81%** |
| Training Accuracy | 98.70% |
| Validation Accuracy | 95.95% |
| Dataset Size | 2,307 images |

## Project Structure

```
Gender-Detection-System/
├── app_gradio.py              # Main web application
├── train.py                   # Model training script
├── predict_gender.py          # Standalone prediction tool
├── run_webcam.py             # OpenCV webcam interface
├── requirements.txt          # Production dependencies
├── requirements-dev.txt      # Development dependencies
├── src/
│   ├── data/                 # Data loading and preprocessing
│   ├── model/                # CNN architecture and training
│   ├── inference/            # Face detection and prediction
│   ├── core/                 # Logging and configuration
│   └── config/               # Settings management
├── models/
│   └── best_model.keras      # Trained model (94.81% accuracy)
├── data/
│   └── raw/                  # Training dataset
│       ├── man/              # Male images (1,173)
│       └── woman/            # Female images (1,135)
└── tests/                    # Comprehensive test suite
```

## Technologies Used

- **Deep Learning**: TensorFlow/Keras
- **Computer Vision**: OpenCV
- **Web Interface**: Gradio
- **Data Processing**: NumPy, Pillow
- **Testing**: Pytest
- **Configuration**: Pydantic

## Dataset

- **Total Images**: 2,307
- **Men**: 1,173 images
- **Women**: 1,135 images
- **Image Size**: Resized to 96x96 pixels
- **Format**: JPG

## API Reference

### GenderPredictor

```python
from src.inference import GenderPredictor

# Initialize predictor
predictor = GenderPredictor(model_path='models/best_model.keras')

# Predict gender
result = predictor.predict(image)
# Returns: {'gender': 'Man'/'Woman', 'confidence': 0.95, 'raw_prediction': 0.05}
```

### FaceDetector

```python
from src.inference import FaceDetector

# Initialize detector
detector = FaceDetector()

# Detect faces
faces = detector.detect_faces(image)
# Returns: List of (x, y, w, h) bounding boxes
```

## Development

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src tests/

# Run specific test file
pytest tests/test_inference.py -v
```

### Training the Model

```bash
# Train with default settings
python train.py

# Model will be saved to models/best_model.keras
```

## Deployment

### Local Deployment
```bash
python app_gradio.py
```

### Cloud Deployment Options
- **Hugging Face Spaces**: Upload to HF Spaces for free hosting
- **AWS/Azure/GCP**: Deploy using Docker container
- **Heroku**: Use Procfile for deployment

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

\

---

**Built with ❤️ using TensorFlow and Gradio**
