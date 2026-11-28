"""
Metni sese çevirir (Text-To-Speech).

1. tercih: gTTS (Google, doğal Türkçe ses, İNTERNET GEREKİR)
2. tercih: pyttsx3 (internetsiz, Windows'un yüklü sesleri; Türkçe ses yoksa
   İngilizce aksanla okur)
Konuşma ayrı bir iş parçacığında (thread) çalışır, böylece kamera donmaz.
"""
import os
import tempfile
import threading

_lock = threading.Lock()
_mixer_ready = False


def _play_mp3(path):
    global _mixer_ready
    import pygame
    if not _mixer_ready:
        pygame.mixer.init()
        _mixer_ready = True
    pygame.mixer.music.load(path)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.wait(50)
    pygame.mixer.music.unload()


def _speak_gtts(text):
    from gtts import gTTS
    fd, path = tempfile.mkstemp(suffix=".mp3")
    os.close(fd)
    try:
        gTTS(text=text, lang="tr").save(path)
        _play_mp3(path)
    finally:
        os.remove(path)


def _speak_offline(text):
    import pyttsx3
    engine = pyttsx3.init()
    for voice in engine.getProperty("voices"):
        if "tr" in (voice.id + voice.name).lower() or "turk" in voice.name.lower():
            engine.setProperty("voice", voice.id)
            break
    engine.say(text)
    engine.runAndWait()


def speak_blocking(text):
    """Sırayla dener; hiçbiri olmazsa False döner."""
    with _lock:                       # aynı anda iki cümle konuşulmasın
        for engine in (_speak_gtts, _speak_offline):
            try:
                engine(text)
                return True
            except Exception as e:
                print(f"[ses] {engine.__name__} çalışmadı: {e}")
    return False


def speak(text):
    """Arka planda konuşur, hemen geri döner."""
    if text:
        threading.Thread(target=speak_blocking, args=(text,), daemon=True).start()


if __name__ == "__main__":
    # python -m src.tts  -> ses testi
    print("Ses başarılı" if speak_blocking("Merhaba, tuvalet nerede?") else "Ses çalışmadı")
