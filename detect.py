import pygame
import threading
from ultralytics import YOLO

# Initialize audio
pygame.mixer.init()

is_playing = False
audio_lock = threading.Lock()


def audio():
    global is_playing

    with audio_lock:
        if is_playing:
            return
        is_playing = True

    try:
        pygame.mixer.music.load("tem-que-respeitar-creu-creu-creu.mp3")
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            pygame.time.wait(100)

    finally:
        with audio_lock:
            is_playing = False


def play_audio():
    audio_thread = threading.Thread(target=audio, daemon=True)
    audio_thread.start()


# Load YOLO model
model = YOLO("yolo26s.pt")

# Start webcam detection
results = model.predict(source=0, classes=[0], show=True, verbose=False, stream=True)

for r in results:
    if r.boxes is not None and len(r.boxes) > 0:
        if not is_playing:
            play_audio()
