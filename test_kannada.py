from transformers import VitsModel, AutoTokenizer
import torch
import scipy.io.wavfile

print("Loading Kannada TTS model...")

model = VitsModel.from_pretrained("facebook/mms-tts-kan")
tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-kan")

text = "ನಿಮ್ಮ ಸೈಲೇಜ್ ಗುಣಮಟ್ಟ ಉತ್ತಮವಾಗಿದೆ. ಪ್ರೋಟೀನ್ ಪ್ರಮಾಣ 8.5 ಶೇಕಡಾ ಮತ್ತು ಎಫ್ ಡಿ ಎನ್ ಪ್ರಮಾಣ 42 ಶೇಕಡಾ ಇದೆ."

inputs = tokenizer(text, return_tensors="pt")

print("Generating Kannada speech...")

with torch.no_grad():
    output = model(**inputs).waveform

audio = output.squeeze().numpy()

scipy.io.wavfile.write(
    "kannada_test.wav",
    rate=model.config.sampling_rate,
    data=audio
)

print("Created: kannada_test.wav")