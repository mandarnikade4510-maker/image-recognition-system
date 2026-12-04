import time

from flask import Flask, jsonify, render_template, request

import model

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit
ALLOWED = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


@app.get("/")
def index():
    return render_template("index.html", custom=model.USING_CUSTOM)


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Choose an image to upload."), 400
    if file.mimetype not in ALLOWED:
        return jsonify(error="Use a JPG, PNG, WebP or BMP image."), 400
    try:
        start = time.perf_counter()
        results = model.predict(file.read())
        ms = round((time.perf_counter() - start) * 1000)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(results=results, ms=ms)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is larger than 8 MB. Upload a smaller file."), 413


if __name__ == "__main__":
    app.run(debug=True)
