import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image


# Load model
MODEL_PATH = Path("silage_mold_v1_trained.keras")

model = tf.keras.models.load_model(MODEL_PATH)

print("Silage mold model loaded successfully.")


def predict_silage(image_path):

    image_path = Path(image_path)

    # Open image and convert to RGB
    image = Image.open(image_path).convert("RGB")

    # Resize to the size used by the model
    image = image.resize((224, 224))

    # Convert image to NumPy array
    image_array = np.array(image, dtype=np.float32)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Model output corresponds to NORMAL probability
    normal_probability = float(
        model.predict(image_array, verbose=0)[0][0]
    )

    # Mold probability
    mold_probability = 1.0 - normal_probability

    # Classification
    if normal_probability >= 0.5:
        prediction = "normal"
        confidence = normal_probability
    else:
        prediction = "mold_detected"
        confidence = mold_probability

    return {
        "sample_type": "silage",
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "mold_probability": round(mold_probability, 4),
        "image_model_version": "silage-mold-v1"
    }


# Test from command line
if __name__ == "__main__":

    import sys

    if len(sys.argv) != 2:
        print("Usage:")
        print('python predict_mold.py "path\\to\\silage_image.jpg"')
        sys.exit(1)

    image_path = sys.argv[1]

    if not Path(image_path).exists():
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)

    result = predict_silage(image_path)

    print("\nPrediction Result:")
    print(result)