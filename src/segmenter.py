"""
Canlı akışta "bir işaret nerede başlıyor, nerede bitiyor?" sorusunu çözer.
Kameraya bağlı değildir; kare kare özellik verilir, bu yüzden test edilebilir.

Neden kayan pencere yerine bölümleme?
Model Kaggle verisiyle eğitildi. O veride her örnek TEK bir işaret ve biz
eğitimde baştaki/sondaki elsiz kareleri kırpıp 30 kareye yaydık. Canlıda da
aynısını yapıyoruz: ellerin göründüğü kesintisiz bölümü topla, eller inince
o bölümü 30 kareye yay ve modele BİR kez sor. Eğitim ve kullanım aynı olur.

    eller yok ... [eller var: işaret] ... eller yok   -> 1 kelime
    eller yok uzun süre                               -> cümle bitti
"""
import numpy as np

from config import POSE_IDS, N_HAND, SEQ_LEN
from src.kaggle_data import resample_indices

_HANDS = slice(len(POSE_IDS) * 3, None)


def hands_visible(features: np.ndarray) -> bool:
    return bool(np.any(features[_HANDS] != 0))


class Segmenter:
    """
    Her kare için update() çağrılır. Bir işaret bittiğinde (30, 144) dizi döner,
    yoksa None döner.

    min_frames : bundan kısa el görünmesi gürültü sayılır (eli kaşımak vb.)
    gap_frames : eller bu kadar kare görünmezse işaret bitmiş sayılır
                 (MediaPipe eli bir iki kare kaçırabilir, hemen kesmeyelim)
    max_frames : çok uzun bölüm zorla kesilir (eller hiç inmezse)
    """
    def __init__(self, min_frames=6, gap_frames=5, max_frames=90):
        self.min_frames, self.gap_frames, self.max_frames = min_frames, gap_frames, max_frames
        self.frames = []
        self.gap = 0

    @property
    def active(self):
        return bool(self.frames)

    def update(self, features):
        if hands_visible(features):
            self.frames.append(features)
            self.gap = 0
            if len(self.frames) >= self.max_frames:
                return self._finish()
            return None
        if not self.frames:
            return None
        self.gap += 1
        if self.gap >= self.gap_frames:
            return self._finish()
        return None

    def _finish(self):
        frames, self.frames, self.gap = self.frames, [], 0
        if len(frames) < self.min_frames:
            return None
        seq = np.stack(frames)
        return seq[resample_indices(len(seq), SEQ_LEN)]


class SentenceBuilder:
    """Kabul edilen kelimeleri biriktirir. Uzun süre işaret gelmezse cümle biter."""
    def __init__(self, idle_frames=45):
        self.idle_frames = idle_frames
        self.words = []
        self.idle = 0

    def add(self, word):
        if word == "NONE":
            return
        if not self.words or self.words[-1] != word:   # art arda aynı kelimeyi yazma
            self.words.append(word)
        self.idle = 0

    def tick(self, hands_now: bool):
        """Her kare çağrılır. Cümle bittiyse kelime listesini döner."""
        if hands_now or not self.words:
            self.idle = 0
            return None
        self.idle += 1
        if self.idle >= self.idle_frames:
            words, self.words, self.idle = self.words, [], 0
            return words
        return None

    def undo(self):
        if self.words:
            self.words.pop()

    def clear(self):
        self.words, self.idle = [], 0
