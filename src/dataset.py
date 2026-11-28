"""
Kayıtlı veriyle ilgili küçük yardımcılar. Kamera gerektirmez.

Dosya düzeni:  data/raw/<KELIME>/<kisi>_<no>.npy
Her .npy dosyası (30, 144) boyutunda bir dizi: 30 kare x 144 sayı.
"""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import DATA_DIR, SIGNS, SEQ_LEN, POSE_IDS, N_HAND

# Özellik vektöründe ellerin başladığı yer: gövde noktalarından sonra
_HANDS_START = len(POSE_IDS) * 3
_HAND_LEN = N_HAND * 3


def next_index(sign_dir: Path, person: str) -> int:
    """Bu kişinin bu kelime için kullanacağı sıradaki numara.
    Mevcut dosyaların üzerine yazmamak için en büyük numaranın bir fazlası."""
    pattern = re.compile(rf"^{re.escape(person)}_(\d+)\.npy$")
    numbers = [int(m.group(1)) for f in sign_dir.glob("*.npy")
               if (m := pattern.match(f.name))]
    return max(numbers, default=0) + 1


def hand_ratio(sequence: np.ndarray) -> float:
    """Karelerin yüzde kaçında en az bir el görünüyor? (0.0 - 1.0)
    Görünmeyen el sıfırlarla dolu olduğu için 'hepsi sıfır mı' diye bakıyoruz."""
    hands = sequence[:, _HANDS_START:]
    left = np.any(hands[:, :_HAND_LEN] != 0, axis=1)
    right = np.any(hands[:, _HAND_LEN:] != 0, axis=1)
    return float(np.mean(left | right))


def is_good_sample(sign: str, sequence: np.ndarray, min_ratio=0.6) -> bool:
    """Kayıt kullanılabilir mi?
    NONE dışındaki kelimelerde eller karelerin en az %60'ında görünmeli."""
    if sequence.shape != (SEQ_LEN, sequence.shape[1]):
        return False
    if sign == "NONE":
        return True
    return hand_ratio(sequence) >= min_ratio


def save_sample(sign: str, person: str, sequence: np.ndarray,
                data_dir: Path = DATA_DIR) -> Path:
    sign_dir = data_dir / sign
    sign_dir.mkdir(parents=True, exist_ok=True)
    path = sign_dir / f"{person}_{next_index(sign_dir, person):03d}.npy"
    np.save(path, sequence.astype(np.float32))
    return path


def count_samples(data_dir: Path = DATA_DIR):
    """{kelime: {kişi: adet}} sözlüğü döner."""
    counts = {s: defaultdict(int) for s in SIGNS}
    for sign in SIGNS:
        for f in (data_dir / sign).glob("*.npy"):
            person = f.stem.rsplit("_", 1)[0]
            counts[sign][person] += 1
    return counts


def print_counts(data_dir: Path = DATA_DIR, target=30):
    counts = count_samples(data_dir)
    people = sorted({p for c in counts.values() for p in c})
    header = f"{'KELIME':<12}" + "".join(f"{p:>8}" for p in people) + f"{'TOPLAM':>8}"
    print(header)
    print("-" * len(header))
    for sign in SIGNS:
        row = counts[sign]
        cells = "".join(
            f"{row[p]:>7}{'!' if row[p] < target else ' '}" for p in people)
        print(f"{sign:<12}{cells}{sum(row.values()):>8}")
    print(f"\n'!' = kişi başı hedef ({target}) henüz dolmadı.")


if __name__ == "__main__":
    # python -m src.dataset  -> kayıt sayılarını gösterir
    print_counts()
