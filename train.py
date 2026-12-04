"""Optional: train your own classifier with transfer learning.

Folder layout:   dataset/
                     cats/  img1.jpg ...
                     dogs/  img1.jpg ...
Run:  python train.py --data dataset --epochs 10
Creates models/custom_model.keras and models/labels.json, which app.py picks up automatically.
"""
import argparse
import json
import os

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--epochs", type=int, default=10)
args = ap.parse_args()

common = dict(image_size=(224, 224), batch_size=32, validation_split=0.2, seed=42)
train = tf.keras.utils.image_dataset_from_directory(args.data, subset="training", **common)
val = tf.keras.utils.image_dataset_from_directory(args.data, subset="validation", **common)
classes = train.class_names

aug = tf.keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.1), layers.RandomZoom(0.1)])
base = MobileNetV2(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
base.trainable = False

inputs = layers.Input((224, 224, 3))
x = aug(inputs)
x = preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(classes), activation="softmax")(x)
net = models.Model(inputs, outputs)

net.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
net.fit(train.prefetch(tf.data.AUTOTUNE), validation_data=val.prefetch(tf.data.AUTOTUNE), epochs=args.epochs)

os.makedirs("models", exist_ok=True)
net.save("models/custom_model.keras")
with open("models/labels.json", "w") as f:
    json.dump(classes, f)
print("Saved model with classes:", classes)
