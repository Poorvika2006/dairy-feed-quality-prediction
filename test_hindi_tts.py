from piper import PiperVoice
import wave

VOICE_PATH = r"voices\hi_IN-pratham-medium.onnx"
OUTPUT_PATH = "hindi_test.wav"

voice = PiperVoice.load(VOICE_PATH)

text = "नमस्ते किसान जी। आपका चारा परीक्षण पूरा हो गया है।"

with wave.open(OUTPUT_PATH, "wb") as wav_file:
    voice.synthesize_wav(text, wav_file)

print(f"Hindi speech generated successfully: {OUTPUT_PATH}")