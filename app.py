import io
import logging
import os

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from model_adapter import ModelUnavailable, predict_image


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify(
        {
            "model_configured": bool(
                os.environ.get("PNEUMONIA_MODEL_MODULE", "").strip()
            )
        }
    )


@app.post("/api/predict")
def predict():
    uploaded_file = request.files.get("image")
    if uploaded_file is None:
        return jsonify({"error": "Choose an image to analyze."}), 400

    image_bytes = uploaded_file.read()
    if not image_bytes:
        return jsonify({"error": "The selected image is empty."}), 400

    try:
        with Image.open(io.BytesIO(image_bytes)) as source_image:
            if source_image.format not in ALLOWED_IMAGE_FORMATS:
                return jsonify({"error": "Use a JPEG, PNG, or WebP image."}), 400
            source_image.verify()

        with Image.open(io.BytesIO(image_bytes)) as source_image:
            image = source_image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify({"error": "The file is not a valid supported image."}), 400

    try:
        result = predict_image(image)
    except ModelUnavailable as error:
        return jsonify({"error": str(error)}), 503
    except Exception:
        logger.exception("Pneumonia model inference failed")
        return jsonify(
            {"error": "Model inference failed. Check the server logs."}
        ), 500

    return jsonify(result)


@app.errorhandler(RequestEntityTooLarge)
def handle_large_upload(_error):
    return jsonify({"error": "Image must be 10 MB or smaller."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
