from piper import PiperVoice
import wave

from predict_protein import predict_feed_quality


VOICE_PATH = r"voices\hi_IN-pratham-medium.onnx"
OUTPUT_PATH = "prediction_result.wav"


# Load Hindi voice
voice = PiperVoice.load(VOICE_PATH)


# Example sensor readings for now.
# IMPORTANT: later these will come directly from your frontend/sensor.
sensor_readings = [
    0.52, 0.61, 0.48, 0.57, 0.63, 0.55,
    0.49, 0.58, 0.64, 0.53, 0.60, 0.51,
    0.56, 0.62, 0.54, 0.59, 0.50, 0.65
]


# Run the ACTUAL GauSamriddhi ML model
result = predict_feed_quality(sensor_readings)

protein = result["Protein"]
fdn = result["FDN"]
fda = result["FDA"]


# Hindi result
text = (
    f"आपके चारे में प्रोटीन {protein:.1f} प्रतिशत है। "
    f"एफ डी एन {fdn:.1f} प्रतिशत और "
    f"एफ डी ए {fda:.1f} प्रतिशत है।"
)


# Generate Hindi speech
with wave.open(OUTPUT_PATH, "wb") as wav_file:
    voice.synthesize_wav(text, wav_file)


print("Actual ML prediction:")
print(result)
print()
print("Hindi speech:")
print(text)
print()
print(f"Audio saved to: {OUTPUT_PATH}")