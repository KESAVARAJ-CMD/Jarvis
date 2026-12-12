import winsound

import sounddevice as sd
from openwakeword.model import Model
from openwakeword.utils import download_models

download_models(["hey_jarvis"])
model = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")

try:
    with sd.InputStream(samplerate=16000, channels=1, dtype="int16",
                        blocksize=1280) as mic:
        print('Listening... "Hey Jarvis" nu sollunga (stop: Ctrl+C)', flush=True)
        while True:
            audio, _ = mic.read(1280)
            score = max(model.predict(audio[:, 0]).values())
            if score > 0.5:
                print(f"Wake! score={score:.2f}", flush=True)
                winsound.Beep(1000, 200)
                model.reset()
                queued_frames = mic.read_available
                if queued_frames:
                    mic.read(queued_frames)
except KeyboardInterrupt:
    print("\nStopped.")
