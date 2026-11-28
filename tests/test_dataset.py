"""
Kamerasız test: kayıt yardımcıları doğru çalışıyor mu?
Gerçek data/ klasörüne dokunmaz, geçici bir klasör kullanır.

Çalıştırma:  python -m tests.test_dataset
"""
import tempfile
from pathlib import Path

import numpy as np

from config import SEQ_LEN, FEATURE_DIM
from src.dataset import (next_index, hand_ratio, is_good_sample,
                         save_sample, count_samples)


def seq_with_hands(n_visible):
    """İlk n_visible karede sağ el görünen sahte bir kayıt."""
    s = np.zeros((SEQ_LEN, FEATURE_DIM), dtype=np.float32)
    s[:n_visible, -5:] = 0.3
    return s


def test_hand_ratio():
    assert hand_ratio(seq_with_hands(0)) == 0.0
    assert hand_ratio(seq_with_hands(15)) == 0.5
    assert hand_ratio(seq_with_hands(30)) == 1.0


def test_is_good_sample():
    assert is_good_sample("WATER", seq_with_hands(30))
    assert not is_good_sample("WATER", seq_with_hands(10))   # el az görünmüş
    assert is_good_sample("NONE", seq_with_hands(0))          # NONE'da el gerekmez
    assert not is_good_sample("WATER", np.zeros((20, FEATURE_DIM)))  # kısa kayıt


def test_kayit_ve_numaralama():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        p1 = save_sample("WATER", "emirhan", seq_with_hands(30), d)
        p2 = save_sample("WATER", "emirhan", seq_with_hands(30), d)
        p3 = save_sample("WATER", "burak", seq_with_hands(30), d)
        assert [p1.name, p2.name, p3.name] == \
            ["emirhan_001.npy", "emirhan_002.npy", "burak_001.npy"]

        # Ortadan biri silinse bile üzerine yazılmamalı
        p1.unlink()
        assert next_index(d / "WATER", "emirhan") == 3

        loaded = np.load(p2)
        assert loaded.shape == (SEQ_LEN, FEATURE_DIM)

        counts = count_samples(d)
        assert counts["WATER"]["emirhan"] == 1
        assert counts["WATER"]["burak"] == 1


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    for t in tests:
        t()
        print(f"GEÇTİ: {t.__name__}")
    print(f"\n{len(tests)} testin hepsi geçti.")
