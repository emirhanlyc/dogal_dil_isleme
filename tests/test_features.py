"""
Kamerasız test: features_from_arrays doğru çalışıyor mu?

Çalıştırma (isaret-dili klasörünün içinden):
    python -m tests.test_features
"""
import numpy as np

from config import FEATURE_DIM, POSE_IDS
from src.features import features_from_arrays
from src.ui_text import put_lines


def fake_pose(cx=0.5, cy=0.5, width=0.2):
    """Omuzları (cx ± width/2, cy) noktasında olan sahte bir vücut üretir."""
    pose = np.zeros((33, 3), dtype=np.float32)
    # Diğer noktalar omuzların biraz altında; mesafe de vücutla birlikte ölçeklenir
    pose[:, 0], pose[:, 1] = cx, cy + 0.1 * (width / 0.2)
    pose[11] = [cx + width / 2, cy, 0]     # sol omuz
    pose[12] = [cx - width / 2, cy, 0]     # sağ omuz
    return pose


def test_bos_kare():
    """Hiçbir şey görünmüyorsa: doğru boyut, hepsi sıfır."""
    v = features_from_arrays(None, None, None)
    assert v.shape == (FEATURE_DIM,)
    assert np.all(v == 0)


def test_omuz_normalizasyonu():
    """Normalize edilince omuzlar her zaman (+0.5, 0) ve (-0.5, 0) olmalı."""
    v = features_from_arrays(fake_pose(), None, None)
    pose_part = v[: len(POSE_IDS) * 3].reshape(-1, 3)
    assert np.allclose(pose_part[0, :2], [0.5, 0.0])    # sol omuz
    assert np.allclose(pose_part[1, :2], [-0.5, 0.0])   # sağ omuz


def test_uzaklik_ve_konumdan_bagimsiz():
    """Aynı hareket: kişi kameraya yakın/uzak, solda/sağda olsa da aynı vektör."""
    hand = np.random.default_rng(0).random((21, 3)).astype(np.float32) * 0.1

    def scene(cx, cy, width):
        p = fake_pose(cx, cy, width)
        # Eli de vücutla birlikte aynı oranda taşı ve büyüt
        h = hand.copy()
        h[:, :2] = h[:, :2] * (width / 0.2) + [cx, cy]
        h[:, 2] *= width / 0.2
        return features_from_arrays(p, h, None)

    a = scene(0.5, 0.5, 0.2)     # ortada, normal uzaklık
    b = scene(0.3, 0.6, 0.4)     # solda, kameraya iki kat yakın
    assert np.allclose(a, b, atol=1e-5)


def test_dikey_yatay_kamera_ayni_sonuc():
    """Aynı sahne dikey (720x1280) ve yatay (1280x720) kamerada aynı özellikleri vermeli.
    Bu hata gerçekten yaşandı: Kaggle dikey, laptop yatay -> dikey hareketler ~3 kat farklı."""
    rng = np.random.default_rng(1)
    px = rng.random((33, 3)) * 400 + 300          # piksel cinsinden sahne
    px[11, :2], px[12, :2] = [600, 500], [400, 500]
    hand = rng.random((21, 3)) * 100 + 450

    def view(w, h):                               # MediaPipe gibi 0-1'e böl
        def to01(p):
            q = p.astype(np.float32).copy(); q[:, 0] /= w; q[:, 1] /= h; q[:, 2] /= w
            return q
        return features_from_arrays(to01(px), to01(hand), None, aspect=h / w)

    assert np.allclose(view(720, 1280), view(1280, 720), atol=1e-4)


def test_eksik_el_sifir():
    """Sağ el yoksa vektörün son 63 sayısı sıfır olmalı."""
    hand = np.full((21, 3), 0.5, dtype=np.float32)
    v = features_from_arrays(fake_pose(), hand, None)
    assert np.all(v[-63:] == 0)
    assert not np.all(v[-126:-63] == 0)


def test_turkce_yazi():
    """Türkçe harfler hatasız çizilebiliyor mu?"""
    frame = np.zeros((120, 400, 3), dtype=np.uint8)
    out = put_lines(frame, ["Ğğ Şş İı Öö Çç Üü"])
    assert out.shape == frame.shape and out.any()


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    for t in tests:
        t()
        print(f"GEÇTİ: {t.__name__}")
    print(f"\n{len(tests)} testin hepsi geçti.")
