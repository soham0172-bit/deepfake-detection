import io
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
from model import DeepfakePredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, resources={r"/predict": {"origins": "*"}, r"/health": {"origins": "*"}})

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

predictor = DeepfakePredictor(weights_path=None)


def is_allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.errorhandler(413)
def handle_large_file(e):
    return jsonify({"success": False, "error": "File exceeds 10MB limit."}), 413


@app.errorhandler(404)
def handle_not_found(e):
    return jsonify({"success": False, "error": "Endpoint not found."}), 404


@app.errorhandler(500)
def handle_server_error(e):
    return jsonify({"success": False, "error": "Internal server error."}), 500


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "success": True,
        "status": "healthy",
        "model_ready": predictor.is_ready(),
        "device": str(predictor.device)
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({
            "success": False,
            "error": "No image file provided. Use form field name 'image'."
        }), 400

    uploaded_file = request.files["image"]

    if uploaded_file.filename.strip() == "":
        return jsonify({"success": False, "error": "No file selected."}), 400

    if not is_allowed_file(uploaded_file.filename):
        return jsonify({
            "success": False,
            "error": f"Unsupported file extension. Allowed types: {sorted(ALLOWED_EXTENSIONS)}"
        }), 400

    try:
        image_bytes = uploaded_file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image = image.convert("RGB")
    except UnidentifiedImageError:
        return jsonify({"success": False, "error": "File is not a readable image."}), 400
    except Exception as e:
        logger.exception("Error decoding uploaded image")
        return jsonify({"success": False, "error": "Failed to decode image.", "details": str(e)}), 400

    try:
        result = predictor.predict(image)
    except Exception as e:
        logger.exception("Inference error")
        return jsonify({"success": False, "error": "Model inference failed.", "details": str(e)}), 500

    return jsonify({
        "success": True,
        "filename": uploaded_file.filename,
        "predicted_label": result["predicted_label"],
        "real_confidence": result["real_confidence"],
        "deepfake_confidence": result["deepfake_confidence"],
        "model_weights_loaded": result["model_weights_loaded"]
    }), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)