"""
Canlı demo parçalarının kamerasız testleri.
Çalıştırma:  python -m tests.test_live
"""
import numpy as np

from config import FEATURE_DIM, SEQ_LEN
from src.segmenter import Segmenter, SentenceBuilder, hands_visible
from src.nlp.seq2seq import translate


def frame(hand=True):
    f = np.zeros(FEATURE_DIM, dtype=np.float32)
    f[:18] = 0.1                      # gövde hep görünür
    if hand:
        f[-10:] = 0.5
    return f


def feed(seg, pattern):
    """pattern: [(el_var_mı, kare_sayısı), ...] -> dönen bölümlerin listesi"""
    out = []
    for hand, n in pattern:
        for _ in range(n):
            r = seg.update(frame(hand))
            if r is not None:
                out.append(r)
    return out


def test_el_gorunurlugu():
    assert hands_visible(frame(True)) and not hands_visible(frame(False))


def test_bir_isaret_bir_bolum():
    segs = feed(Segmenter(), [(False, 10), (True, 25), (False, 10)])
    assert len(segs) == 1 and segs[0].shape == (SEQ_LEN, FEATURE_DIM)


def test_kisa_gurultu_yok_sayilir():
    assert feed(Segmenter(), [(True, 3), (False, 10)]) == []


def test_bir_iki_kare_kacirma_isareti_bolmez():
    """MediaPipe eli 2 kare kaçırırsa işaret ikiye bölünmemeli."""
    segs = feed(Segmenter(), [(True, 15), (False, 2), (True, 15), (False, 10)])
    assert len(segs) == 1


def test_iki_isaret_iki_bolum():
    segs = feed(Segmenter(), [(True, 20), (False, 10), (True, 20), (False, 10)])
    assert len(segs) == 2


def test_cok_uzun_bolum_kesilir():
    segs = feed(Segmenter(max_frames=90), [(True, 200)])
    assert len(segs) == 2


def test_cumle_kurucu():
    sb = SentenceBuilder(idle_frames=5)
    sb.add("HEAD"); sb.add("HEAD"); sb.add("NONE"); sb.add("HURT")
    assert sb.words == ["HEAD", "HURT"]           # tekrar ve NONE yazılmaz
    assert sb.tick(True) is None                   # eller görünürken bitmez
    results = [sb.tick(False) for _ in range(5)]
    assert results[-1] == ["HEAD", "HURT"] and sb.words == []


def test_ceviri_yedekleri():
    assert translate(["WHERE", "BATHROOM"]) == "Tuvalet nerede?"
    assert translate(["NONE"]) == ""
    assert translate([]) == ""
    # Alan dışı girdi: model uydurmamalı ("Sıcak süt istiyorum." hatası)
    assert translate(["HOT"]) == "Sıcak."
    assert translate(["HEAD", "HURT", "HOT"]) == "Başım ağrıyor. Sıcak."
    # Canlı demoda kelime yutulan birleşimler (eğitimde hiç görülmeyen türler)
    assert translate(["FOOD", "DRINK"]) == "Yemek istiyorum. İçecek istiyorum."
    assert translate(["WATER", "HUNGRY"]) == "Su istiyorum. Açım."
    assert translate(["DRINK", "WATER", "PLEASE"]) == \
        "İçecek istiyorum. Su alabilir miyim lütfen?"
    # Eğitimde görülen birleşimler hâlâ modelden geçmeli
    assert translate(["HUNGRY", "FOOD"]) == "Açım. Yemek istiyorum."
    # 3 niyet: model 2'ye kadar eğitildi, kural devreye girer ve doğru çevirir
    assert translate(["SICK", "HEAD", "HURT", "WATER"]) == \
        "Hastayım. Başım ağrıyor. Su istiyorum."


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    for t in tests:
        t()
        print(f"GEÇTİ: {t.__name__}")
    print(f"\n{len(tests)} testin hepsi geçti.")
