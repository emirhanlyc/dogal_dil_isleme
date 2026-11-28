"""
İşaret modeli testleri (veri gerektirmez).
Çalıştırma:  python -m tests.test_train_sign
"""
import numpy as np
import torch

from config import SEQ_LEN, FEATURE_DIM, SIGNS
from src.features import features_from_arrays
from src.train_sign import mirror, augment, split_by_person, SignModel


def sample(seed=0, right_hand=True):
    rng = np.random.default_rng(seed)
    pose = rng.random((33, 3)).astype(np.float32)
    pose[11], pose[12] = [0.6, 0.4, 0], [0.4, 0.4, 0]
    left = rng.random((21, 3)).astype(np.float32)
    right = rng.random((21, 3)).astype(np.float32) if right_hand else None
    f = features_from_arrays(pose, left, right)
    return np.tile(f, (SEQ_LEN, 1))


def test_ayna_iki_kez_ayni():
    s = sample()
    assert np.allclose(mirror(mirror(s)), s)


def test_ayna_elleri_degistirir():
    """Sadece sol el varken aynada sadece sağ el olmalı, omuzlar yerinde kalmalı."""
    s = sample(right_hand=False)
    m = mirror(s)
    left, right = m[:, 18:81], m[:, 81:]
    assert np.all(left == 0) and np.any(right != 0)
    shoulders = m[0, :6].reshape(2, 3)
    assert np.allclose(shoulders[:, :2], [[0.5, 0], [-0.5, 0]])


def test_artirma_bos_noktalari_korur():
    s = sample(right_hand=False)
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = augment(s, rng)
        assert a.shape == (SEQ_LEN, FEATURE_DIM)
        # Bir el her zaman tamamen boş kalmalı (hangisi olduğu aynaya bağlı)
        assert np.all(a[:, 18:81] == 0) or np.all(a[:, 81:] == 0)


def test_kisiye_gore_bolme():
    people = np.array([f"p{i % 21}" for i in range(500)])
    tr, va, te = split_by_person(people)
    sets = [set(people[m]) for m in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(sets[2]) == 4 and len(sets[1]) == 3
    assert (tr | va | te).all()


def test_kendi_kayitlarimiz_hep_egitimde():
    """Kendi kaydettiğimiz kişi hep eğitimde olmalı ve Kaggle bölünmesini değiştirmemeli."""
    kaggle = np.array([f"p{i % 21}" for i in range(500)])
    people = np.concatenate([kaggle, ["emirhan"] * 20])
    tr, va, te = split_by_person(people, always_train={"emirhan"})
    assert tr[-20:].all()                                # emirhan hep eğitimde
    tr0, va0, te0 = split_by_person(kaggle)              # emirhan yokken
    assert set(people[te]) == set(kaggle[te0])           # test kişileri aynı


def test_model_cikti_boyutu():
    for arch in ("lstm", "gru"):
        m = SignModel(len(SIGNS), arch)
        out = m(torch.zeros(5, SEQ_LEN, FEATURE_DIM))
        assert out.shape == (5, len(SIGNS))


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    for t in tests:
        t()
        print(f"GEÇTİ: {t.__name__}")
    print(f"\n{len(tests)} testin hepsi geçti.")
