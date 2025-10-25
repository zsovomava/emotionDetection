from flask import Flask, request, jsonify, send_from_directory
import numpy as np
import tensorflow as tf
import os

app = Flask(__name__, static_folder='static', static_url_path='')

# Load model ONCE when the app starts
MODEL_PATH = os.path.join(os.path.dirname(__file__), "emotion.h5")
print(f"Loading model from: {MODEL_PATH}")

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/api/classify', methods=['POST'])
def EmotionClassification():
    if model is None:
        return jsonify({"Error": "Model not loaded"}), 500
    
    if 'files' not in request.files:
        return jsonify({"Error": "There is no file"}), 400
    
    files = request.files.getlist('files')
    images = []
    
    for file in files:
        pixel_data = file.read()
        
        # Debug: print the size
        print(f"Received {len(pixel_data)} bytes")
        
        # Check if we have the right amount of data
        if len(pixel_data) != 48 * 48:
            return jsonify({"Error": f"Invalid image size: {len(pixel_data)} bytes, expected {48*48}"}), 400
        
        img = np.frombuffer(pixel_data, dtype=np.uint8).reshape(48, 48)
        images.append(img)
    
    if len(images) == 0:
        return jsonify({"Error": "No valid images processed"}), 400
    
    results = Classification(images)
    return jsonify({"result": results.tolist()}), 200

def ImagesPreprocessing(images):
    images = np.array(images, dtype='float32')
    images = images / 255.0
    images = images.reshape(images.shape[0], 48, 48, 1)
    return images

def Classification(images):
    processed_images = ImagesPreprocessing(images)
    resultArray = model.predict(processed_images, verbose=1)
    return resultArray

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

if __name__ == "__main__":
    app.run(debug=True)