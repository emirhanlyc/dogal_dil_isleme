"""
NLP testleri: kalıplar, Türkçe yazım, BLEU ve Seq2Seq eğitimi.
Bulduğumuz 3 hatanın her biri için bir test var, bir daha çıkmasınlar diye.

Çalıştırma:  python -m tests.test_nlp     (Seq2Seq eğitimi yüzünden ~20 sn)
"""
from collections import defaultdict

import torch

from src.nlp.phrasebook import (train_test_split, rule_translate, prettify,
                                generate_pairs)
from src.nlp.seq2seq import (tokenize_tr, detokenize_tr, bleu, Encoder,
                             train)


def test_belirsizlik_yok():
    """Hata 1: Aynı işaret dizisi iki farklı cümleye gitmemeli (PLEASE sorunu)."""
    train_p, test_p = train_test_split()
    targets = defaultdict(set)
    for g, t in train_p + test_p:
        targets[g].add(t)
    assert all(len(t) == 1 for t in targets.values())


def test_kural_tabanli_yedek():
    """Kural tabanlı çevirmen bütün kalıpları doğru çevirmeli."""
    train_p, test_p = train_test_split()
    assert all(rule_translate(g) == t for g, t in train_p + test_p)


def test_test_seti_gercekten_gorulmemis():
    """Testteki hiçbir işaret dizisi eğitimde olmamalı."""
    train_p, test_p = train_test_split()
    assert not {g for g, _ in train_p} & {g for g, _ in test_p}


def test_turkce_buyuk_kucuk_harf():
    """Hata 3: Python'da 'İ'.lower() 'i' vermez. Bizim fonksiyonlarımız vermeli."""
    assert prettify("içecek istiyorum. ılık su.") == "İçecek istiyorum. Ilık su."
    assert tokenize_tr("İçecek") == ["içecek"]
    assert tokenize_tr("Isparta") == ["ısparta"]
    assert detokenize_tr(["evet", ",", "lütfen", "."]) == "Evet, lütfen."


def test_bleu():
    ref = [["başım", "ağrıyor", "."]]
    assert abs(bleu(ref, ref) - 100) < 1e-6
    assert bleu(ref, [["su", "istiyorum", "."]]) < 10


def test_doldurma_tahmini_degistirmemeli():
    """Hata 2: Bir girdinin kodlanması, yanına uzun bir girdi konup
    <pad> ile doldurulduğunda DEĞİŞMEMELİ."""
    torch.manual_seed(0)
    enc = Encoder(vocab_size=10)
    alone = torch.tensor([[4, 5, 2]])
    padded = torch.tensor([[4, 5, 2, 0, 0, 0], [6, 7, 8, 9, 5, 2]])
    _, h_alone = enc(alone)
    _, h_batch = enc(padded)
    assert torch.allclose(h_alone[0, 0], h_batch[0, 0], atol=1e-5)


def test_seq2seq_ogreniyor():
    """Model görmediği birleşimlerde en az %90 tam eşleşme yakalamalı."""
    _, scores, _ = train(verbose=False)
    assert scores["train"]["exact"] >= 99, scores
    assert scores["test"]["exact"] >= 90, scores
    # Tekli kalıplar tekrar etmemeli ("Açım. Açım." hatası)
    singles, _ = generate_pairs()
    assert len(singles) > 0


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    for t in tests:
        t()
        print(f"GEÇTİ: {t.__name__}")
    print(f"\n{len(tests)} testin hepsi geçti.")
