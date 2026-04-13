# Image Classifier

A full-stack AI image classification web app built with TensorFlow, FastAPI, and vanilla JavaScript. Upload any image and get real-time predictions using a pretrained MobileNetV2 model.

## Features

- Drag and drop or click to upload any image
- Real-time classification using MobileNetV2 pretrained on ImageNet
- Top 5 predictions displayed with confidence scores and visual progress bars
- Clean dark UI with live image preview
- FastAPI backend with automatic model loading on startup

## Tech Stack

**Backend:** Python, FastAPI, TensorFlow, TensorFlow Hub, Pillow
**Frontend:** HTML, CSS, vanilla JavaScript
**Model:** MobileNetV2 (ImageNet, via TensorFlow Hub)

## Setup

**1. Clone the repo**
```
git clone https://github.com/milunm/image-classifier
cd image-classifier
```

**2. Create a virtual environment with Python 3.11**
```
py -3.11 -m venv venv
venv\Scripts\Activate
```

**3. Install dependencies**
```
pip install -r requirements.txt
```

**4. Run the backend**
```
uvicorn main:app --reload
```

**5. Open the frontend**

Open `index.html` in your browser. Make sure the backend is running on port 8000.

## How It Works

1. User uploads an image via the frontend
2. Image is sent to the FastAPI `/classify` endpoint
3. Backend preprocesses the image to 224x224 and runs inference via MobileNetV2
4. Top 5 predictions with confidence scores are returned and displayed

## Requirements

- Python 3.11
- See `requirements.txt` for full dependency list
