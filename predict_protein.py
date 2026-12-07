import numpy as np
import tensorflow as tf
import joblib


# --------------------------------------------------
# Load model and scalers
# --------------------------------------------------

MODEL_PATH = "multi_output_gru_scaled_model.keras"

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

input_scaler = joblib.load("as7265x_gru_scaler.pkl")
protein_scaler = joblib.load("protein_target_scaler.pkl")
fdn_scaler = joblib.load("fdn_target_scaler.pkl")
fda_scaler = joblib.load("fda_target_scaler.pkl")


# --------------------------------------------------
# Protein / feed quality prediction function
# --------------------------------------------------

def predict_feed_quality(sensor_readings):

    # Convert input to NumPy array
    sensor_readings = np.array(
        sensor_readings,
        dtype=np.float32
    )

    # Make sure exactly 18 sensor values are provided
    if len(sensor_readings) != 18:
        raise ValueError(
            "Exactly 18 AS7265X sensor readings are required."
        )

    # Reshape for scaler
    sensor_readings_2d = sensor_readings.reshape(1, 18)

    # Scale the 18 sensor readings
    scaled_readings = input_scaler.transform(
        sensor_readings_2d
    )

    # GRU expects:
    # (batch size, 18 sensors, 1 feature)
    gru_input = scaled_readings.reshape(
        1, 18, 1
    )

    # Run prediction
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

    # Return clean dictionary
    return {
        "Protein": float(protein),
        "FDN": float(fdn),
        "FDA": float(fda)
    }


# --------------------------------------------------
# Test the function when this file is run directly
# --------------------------------------------------

if __name__ == "__main__":

    test_sensor_readings = [
        100, 110, 120, 130, 140, 150,
        160, 170, 180, 190, 200, 210,
        220, 230, 240, 250, 260, 270
    ]

    result = predict_feed_quality(
        test_sensor_readings
    )

    print("\n===== FEED QUALITY PREDICTION =====")
    print(f"Protein/CP : {result['Protein']:.2f}")
    print(f"FDN        : {result['FDN']:.2f}")
    print(f"FDA        : {result['FDA']:.2f}")
    print("===================================")