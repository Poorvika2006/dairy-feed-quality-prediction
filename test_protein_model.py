import tensorflow as tf
import joblib

print("TensorFlow version:", tf.__version__)

# Load Protein GRU model
model = tf.keras.models.load_model(
    "multi_output_gru_scaled_model.keras",
    compile=False
)

# Load all scalers
input_scaler = joblib.load("as7265x_gru_scaler.pkl")
protein_scaler = joblib.load("protein_target_scaler.pkl")
fdn_scaler = joblib.load("fdn_target_scaler.pkl")
fda_scaler = joblib.load("fda_target_scaler.pkl")

print("Protein GRU model loaded successfully!")
print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)

print("All scalers loaded successfully!")