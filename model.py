"""Model loading and prediction. Uses MobileNetV2 (ImageNet, 1000 classes) by default,
or your own model trained with train.py if models/custom_model.keras exists."""
import json
import os

import cv2
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import decode_predictions, preprocess_input
from tensorflow.keras.models import load_model

CUSTOM_MODEL = os.path.join("models", "custom_model.keras")
CUSTOM_LABELS = os.path.join("models", "labels.json")
IMG_SIZE = (224, 224)

if os.path.exists(CUSTOM_MODEL) and os.path.exists(CUSTOM_LABELS):
    model = load_model(CUSTOM_MODEL)
    with open(CUSTOM_LABELS) as f:
        LABELS = json.load(f)
    USING_CUSTOM = True
else:
    model = MobileNetV2(weights="imagenet")
    LABELS = None
    USING_CUSTOM = False


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Decode bytes with OpenCV, validate, resize, and normalise for MobileNetV2."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("The file could not be read as an image.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    x = np.expand_dims(img.astype("float32"), axis=0)
    # Custom models from train.py already contain preprocess_input as a layer.
    return x if USING_CUSTOM else preprocess_input(x)


def predict(image_bytes: bytes, top_k: int = 5):
    x = preprocess(image_bytes)
    preds = model.predict(x, verbose=0)
    if USING_CUSTOM:
        idx = np.argsort(preds[0])[::-1][:top_k]
        return [{"label": LABELS[i], "confidence": float(preds[0][i])} for i in idx]
    return [
        {"label": name.replace("_", " "), "confidence": float(p)}
        for _, name, p in decode_predictions(preds, top=top_k)[0]
    ]
