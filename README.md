# Image Recognition System

Upload an image in the browser and get the top-5 predicted objects with confidence scores.

**Stack:** TensorFlow/Keras (MobileNetV2) · OpenCV · Flask

## Run
```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000. The first start downloads the ImageNet weights (~14 MB).

## Train on your own classes (optional)
```bash
python train.py --data dataset --epochs 10
```
Put one folder per class inside `dataset/`. Restart `app.py` and it uses `models/custom_model.keras` automatically.

## Structure
```
app.py          Flask routes (/ and POST /predict)
model.py        Model loading, OpenCV preprocessing, prediction
train.py        Transfer-learning script for custom datasets
templates/      index.html
static/         style.css, app.js
```
