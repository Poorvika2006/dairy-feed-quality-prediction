import json
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer

MODEL_PATH = r"models\vosk-model-small-hi-0.22"
MICROPHONE_DEVICE = 1
SAMPLE_RATE = 16000

audio_queue = queue.Queue()

model = Model(MODEL_PATH)
recognizer = KaldiRecognizer(model, SAMPLE_RATE)


def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    audio_queue.put(bytes(indata))


print("Hindi offline speech recognition ready.")
print("Speak in Hindi after the recording starts.")
print("Press Ctrl+C to stop.\n")

with sd.RawInputStream(
    samplerate=SAMPLE_RATE,
    blocksize=8000,
    device=MICROPHONE_DEVICE,
    dtype="int16",
    channels=1,
    callback=audio_callback,
):
    while True:
        data = audio_queue.get()

        if recognizer.AcceptWaveform(data):
            result = json.loads(recognizer.Result())
            text = result.get("text", "")

            if text:
                print("You said:", text)