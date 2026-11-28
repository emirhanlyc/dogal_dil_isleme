"""
Kamerasız ve internetsiz test: Kaggle formatındaki sahte bir dosya
doğru şekilde (30, 144) dizisine dönüşüyor mu?

Çalıştırma:  python -m tests.test_kaggle
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from config import SEQ_LEN, FEATURE_DIM, KAGGLE_ASPECT
from src.features import features_from_arrays
from src.kaggle_data import resample_indices, convert_file, parquet_to_arrays

PARTS = [("face", 468), ("left_hand", 21), ("pose", 33), ("right_hand", 21)]


def fake_kaggle_df(n_frames=45, left_visible=False, seed=0):
    """Kaggle dosyasıyla aynı sütunlara sahip sahte bir tablo üretir.
    Kaggle'daki gibi her karede 543 satır var; görünmeyen noktalar NaN."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(100, 100 + n_frames):          # kare numaraları 0'dan başlamayabilir
        for part, n in PARTS:
            xyz = rng.random((n, 3)).astype(np.float32)
            if part == "pose":
                xyz[11] = [0.6, 0.4, 0]           # sol omuz
                xyz[12] = [0.4, 0.4, 0]           # sağ omuz
            if part == "left_hand" and not left_visible:
                xyz[:] = np.nan
            for i in range(n):
                rows.append((f, f"{f}-{part}-{i}", part, i, *xyz[i]))
    df = pd.DataFrame(rows, columns=["frame", "row_id", "type",
                                     "landmark_index", "x", "y", "z"])
    return df.sample(frac=1, random_state=seed)   # satır sırası karışık olsa da çalışmalı


def test_resample():
    assert list(resample_indices(30)) == list(range(30))
    assert len(resample_indices(90)) == SEQ_LEN
    assert resample_indices(90)[-1] == 89                  # son kare dahil
    assert len(resample_indices(10)) == SEQ_LEN            # kısa dizi uzatılır


def test_donusum_boyut_ve_eksik_el():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "x.parquet"
        fake_kaggle_df(45).to_parquet(path)
        seq = convert_file(path)
    assert seq.shape == (SEQ_LEN, FEATURE_DIM)
    assert not np.isnan(seq).any()
    left = seq[:, 18:18 + 63]
    right = seq[:, 18 + 63:]
    assert np.all(left == 0)          # sol el NaN'dı -> sıfır
    assert np.any(right != 0)         # sağ el görünüyordu


def test_kamera_ile_ayni_sonuc():
    """Kaggle yolu, kamerada kullandığımız fonksiyonla birebir aynı sayıları üretmeli."""
    df = fake_kaggle_df(30, left_visible=True)
    pose, left, right = parquet_to_arrays(df)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "x.parquet"
        df.to_parquet(path)
        seq = convert_file(path)
    expected = features_from_arrays(pose[7], left[7], right[7], aspect=KAGGLE_ASPECT)
    assert np.allclose(seq[7], expected)


def test_elsiz_bas_ve_son_kirpilir():
    """Başta 10, sonda 10 kare el yoksa: 30 karenin hepsinde el görünmeli."""
    df = fake_kaggle_df(40)
    no_hand = (df["frame"] < 110) | (df["frame"] >= 130)
    df.loc[no_hand & (df["type"] == "right_hand"), ["x", "y", "z"]] = np.nan
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "x.parquet"
        df.to_parquet(path)
        seq = convert_file(path)
    right = seq[:, 18 + 63:]
    assert np.all(np.any(right != 0, axis=1))


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    for t in tests:
        t()
        print(f"GEÇTİ: {t.__name__}")
    print(f"\n{len(tests)} testin hepsi geçti.")
