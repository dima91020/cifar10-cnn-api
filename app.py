import time
import numpy as np
import onnxruntime as ort
from PIL import Image
from flask import Flask, request, jsonify

app = Flask(__name__)

MODEL_PATH = "model.onnx"
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name

CLASS_NAMES = ["bird", "cat", "frog"]
CLASS_NAMES_UA = {"bird": "птах", "cat": "кіт", "frog": "жаба"}


def preprocess_image(file_storage) -> np.ndarray:
    image = Image.open(file_storage).convert("RGB")
    image = image.resize((32, 32))
    img_array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status": "online",
        "service": "CIFAR-10 CNN Classifier (Variant 3)",
        "serialization": "TensorFlow SavedModel -> ONNX",
        "classes": CLASS_NAMES,
        "endpoints": {"predict": "POST /predict"}
    })


@app.route("/predict", methods=["POST"])
def predict():
    start_time = time.perf_counter()

    if "file" in request.files:
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "Файл не обрано"}), 400
        input_tensor = preprocess_image(file)
    elif request.is_json and "image" in request.json:
        arr = np.array(request.json["image"], dtype=np.float32)
        if arr.shape == (32, 32, 3):
            arr = np.expand_dims(arr, axis=0)
        if arr.shape != (1, 32, 32, 3):
            return jsonify({"error": f"Очікується розмірність (32, 32, 3), отримано {arr.shape}"}), 400
        input_tensor = arr
    else:
        return jsonify({"error": "Передайте зображення у полі 'file' (multipart/form-data) або 'image' (JSON)"}), 400

    probs = session.run(None, {INPUT_NAME: input_tensor})[0][0]

    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return jsonify({
        "predicted_class": pred_class,
        "predicted_class_ua": CLASS_NAMES_UA[pred_class],
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": {
            CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(CLASS_NAMES))
        },
        "inference_time_ms": latency_ms
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
