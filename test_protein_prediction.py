import numpy as np
import tensorflow as tf
import joblib

# Load model
model = tf.keras.models.load_model(
    "multi_output_gru_scaled_model.keras",
    compile=False
)

# Load scalers
input_scaler = joblib.load("as7265x_gru_scaler.pkl")
protein_scaler = joblib.load("protein_target_scaler.pkl")
fdn_scaler = joblib.load("fdn_target_scaler.pkl")
fda_scaler = joblib.load("fda_target_scaler.pkl")

# Example 18-channel AS7265X readings
sensor_readings = [
    100, 110, 120, 130, 140, 150,
    160, 170, 180, 190, 200, 210,
    220, 230, 240, 250, 260, 270
]

# Convert to NumPy array
sensor_readings = np.array(sensor_readings, dtype=np.float32)

# Check exactly 18 values
if len(sensor_readings) != 18:
    raise ValueError("Exactly 18 sensor readings are required.")

# Scale input
scaled_readings = input_scaler.transform(
    sensor_readings.reshape(1, 18)
)

# Reshape for GRU: (batch, 18 sensors, 1 channel)
gru_input = scaled_readings.reshape(1, 18, 1)

# Predict
prediction_scaled = model.predict(
    gru_input,
    verbose=0
)[0]

# Convert predictions back to original units
protein = protein_scaler.inverse_transform(
    [[prediction_scaled[0]]]
)[0, 0]

fdn = fdn_scaler.inverse_transform(
    [[prediction_scaled[1]]]
)[0, 0]

fda = fda_scaler.inverse_transform(
    [[prediction_scaled[2]]]
)[0, 0]

print("\n===== FEED QUALITY PREDICTION =====")
print(f"Protein/CP : {protein:.2f}")
print(f"FDN        : {fdn:.2f}")
print(f"FDA        : {fda:.2f}")
print("===================================")