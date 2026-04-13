from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
from PIL import Image
import io

model = None
labels = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, labels
    model = hub.load("https://tfhub.dev/google/imagenet/mobilenet_v2_100_224/classification/5")
    labels_path = tf.keras.utils.get_file(
        "ImageNetLabels.txt",
        "https://storage.googleapis.com/download.tensorflow.org/data/ImageNetLabels.txt"
    )
    with open(labels_path) as f:
        labels = f.read().splitlines()
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/classify")
async def classify(file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB").resize((224, 224))
    img_array = tf.expand_dims(tf.keras.preprocessing.image.img_to_array(img) / 255.0, 0)
    predictions = model(img_array)
    probs = tf.nn.softmax(predictions[0])
    top5 = tf.argsort(probs, direction="DESCENDING")[:5].numpy()
    results = [{"label": labels[i], "confidence": float(probs[i]) * 100} for i in top5]
    return {"predictions": results}