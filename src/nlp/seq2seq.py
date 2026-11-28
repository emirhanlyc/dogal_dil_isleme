"""
Seq2Seq çevirmen: işaret dizisi (gloss) -> Türkçe cümle.

Mimari: GRU kodlayıcı (encoder) + dikkat mekanizmalı (attention) GRU kod çözücü (decoder)

    girdi:  HEAD  HURT  <eos>
             |     |     |
           [ kodlayıcı GRU ]  -> her kelime için bir vektör (enc_out)
                                  |
    çıktı:  <sos> -> başım -> ağrıyor -> . -> <eos>
           [ kod çözücü GRU ]  her adımda dikkat ile enc_out'a bakar:
                               "şu an girdinin hangi kelimesi önemli?"

Komutlar (isaret-dili klasörünün içinden):
    python -m src.nlp.seq2seq train
    python -m src.nlp.seq2seq demo WHERE BATHROOM
"""
import argparse
import math
import random
import re
import sys
from collections import Counter

import torch
import torch.nn as nn

from config import MODEL_DIR
from src.nlp.phrasebook import (train_test_split, generate_pairs, prettify,
                                rule_translate, in_domain)

MODEL_PATH = MODEL_DIR / "seq2seq.pt"
PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"


# ---------------------------------------------------------------------------
# Sözlük: kelime <-> numara
# ---------------------------------------------------------------------------
def tokenize_tr(text):
    """'başım ağrıyor.' -> ['başım', 'ağrıyor', '.']  (noktalama ayrı kelime)
    Dikkat: Python'da 'İ'.lower() = 'i̇' (i + birleşik nokta), 'i' değil!
    Türkçe küçük harfe çevirmeden önce İ ve I'yı elle düzeltiyoruz."""
    text = text.replace("İ", "i").replace("I", "ı").lower()
    return re.findall(r"\w+|[^\w\s]", text)


def detokenize_tr(tokens):
    """['başım', 'ağrıyor', '.'] -> 'Başım ağrıyor.'"""
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,?!])", r"\1", text)    # noktalamadan önceki boşluğu sil
    return prettify(text)


class Vocab:
    def __init__(self, sequences):
        words = sorted({w for s in sequences for w in s})
        self.itos = [PAD, SOS, EOS, UNK] + words           # numara -> kelime
        self.stoi = {w: i for i, w in enumerate(self.itos)}  # kelime -> numara

    def encode(self, words):
        return [self.stoi.get(w, self.stoi[UNK]) for w in words] + [self.stoi[EOS]]

    def __len__(self):
        return len(self.itos)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, emb=64, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hidden, batch_first=True)

    def forward(self, src):                   # src: (B, S) numaralar
        # Toplu eğitimde kısa girdilerin sonu <pad> ile doldurulur. GRU bu
        # boşlukları okumasın diye "paketliyoruz": her girdi kendi gerçek
        # uzunluğunda biter. Yoksa eğitimde ve tahminde farklı h üretilir.
        lengths = (src != 0).sum(dim=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(src), lengths, batch_first=True, enforce_sorted=False)
        out, h = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            out, batch_first=True, total_length=src.size(1))
        return out, h                         # out: (B, S, H)  h: (1, B, H)


class Decoder(nn.Module):
    """Luong tarzı 'dot' dikkat: kod çözücünün durumu ile kodlayıcının her
    çıktısının iç çarpımı = o girdi kelimesinin şu anki önemi."""
    def __init__(self, vocab_size, emb=64, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden * 2, vocab_size)

    def forward(self, y_prev, h, enc_out, src_mask):
        # y_prev: (B,) bir önceki kelime   h: (1, B, H)
        o, h = self.gru(self.emb(y_prev).unsqueeze(1), h)      # o: (B, 1, H)
        scores = torch.bmm(o, enc_out.transpose(1, 2))          # (B, 1, S)
        scores = scores.masked_fill(~src_mask.unsqueeze(1), -1e9)  # boşluklara bakma
        attn = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn, enc_out)                      # (B, 1, H)
        logits = self.out(torch.cat([o, context], dim=-1).squeeze(1))  # (B, V)
        return logits, h, attn.squeeze(1)


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab):
        super().__init__()
        self.src_vocab, self.tgt_vocab = src_vocab, tgt_vocab
        self.encoder = Encoder(len(src_vocab))
        self.decoder = Decoder(len(tgt_vocab))

    def forward(self, src, tgt):
        """Eğitim: 'teacher forcing' -> her adımda doğru önceki kelimeyi veririz."""
        enc_out, h = self.encoder(src)
        mask = src != 0
        y = torch.full((src.size(0),), self.tgt_vocab.stoi[SOS], dtype=torch.long)
        logits = []
        for t in range(tgt.size(1)):
            step, h, _ = self.decoder(y, h, enc_out, mask)
            logits.append(step)
            y = tgt[:, t]
        return torch.stack(logits, dim=1)                       # (B, T, V)

    @torch.no_grad()
    def translate(self, glosses, max_len=30):
        """Tahmin: her adımda en olası kelimeyi seç (greedy)."""
        self.eval()
        src = torch.tensor([self.src_vocab.encode(list(glosses))]) #kelimeleri sayıya çevir
        enc_out, h = self.encoder(src) #özeti çıkar
        y = torch.tensor([self.tgt_vocab.stoi[SOS]]) #başlama işareti
        words = []
        for _ in range(max_len):
            logits, h, _ = self.decoder(y, h, enc_out, src != 0)
            y = logits.argmax(-1)
            w = self.tgt_vocab.itos[y.item()]
            if w == EOS:
                break
            words.append(w)
        return detokenize_tr(words)


# ---------------------------------------------------------------------------
# Eğitim ve ölçüm
# ---------------------------------------------------------------------------
def _pad(batch):
    n = max(len(x) for x in batch)
    return torch.tensor([x + [0] * (n - len(x)) for x in batch])


def bleu(references, hypotheses, n_max=4):
    """Corpus BLEU-4 (0-100). Çevirinin kelime gruplarının referansla ne kadar
    örtüştüğünü ölçer; makine çevirisinin standart metriği."""
    log_ps = []
    for n in range(1, n_max + 1):
        match = total = 0
        for r, h in zip(references, hypotheses):
            rc = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            hc = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
            match += sum(min(c, rc[g]) for g, c in hc.items())
            total += max(len(h) - n + 1, 0)
        if total == 0:
            # Bu uzunlukta hiç kelime grubu yok (ör. 3 kelimelik cümlede 4'lü grup).
            # 0 sayarsak skor haksız yere 0'a düşer; bu boyutu atlıyoruz.
            continue
        log_ps.append(math.log(max(match, 1e-9) / total))
    log_p = sum(log_ps) / max(len(log_ps), 1)
    ref_len = sum(map(len, references))
    hyp_len = sum(map(len, hypotheses))
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    return 100 * bp * math.exp(log_p)


def evaluate(model, pairs):
    refs, hyps, exact = [], [], 0
    for g, t in pairs:
        out = model.translate(g)
        exact += out == prettify(t)
        refs.append(tokenize_tr(t))
        hyps.append(tokenize_tr(out))
    return {"exact": 100 * exact / len(pairs), "bleu": bleu(refs, hyps)}


def train(epochs=40, batch_size=32, lr=3e-3, seed=0, single_repeat=7, verbose=True):
    random.seed(seed)
    torch.manual_seed(seed)
    train_pairs, test_pairs = train_test_split()
    src_vocab = Vocab([list(g) for g, _ in train_pairs])
    tgt_vocab = Vocab([tokenize_tr(t) for _, t in train_pairs])
    model = Seq2Seq(src_vocab, tgt_vocab)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    # Tekli kalıplar (47) ikili birleşimlerden (~480) çok az. Az gösterilirse model
    # her cümlenin başına bir şey eklemeye alışıyor ("Su istiyorum" yerine
    # "Lütfen bekleyin. Su istiyorum."). Bu yüzden tekli kalıpları 8 kat gösteriyoruz.
    singles, _ = generate_pairs()
    weighted = train_pairs + singles * single_repeat
    data = [(src_vocab.encode(list(g)), tgt_vocab.encode(tokenize_tr(t)))
            for g, t in weighted]
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(data)
        total = 0.0
        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]
            src, tgt = _pad([s for s, _ in batch]), _pad([t for _, t in batch])
            logits = model(src, tgt)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(batch)
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"epoch {epoch:>3}  kayıp {total / len(data):.4f}")

    scores = {"train": evaluate(model, train_pairs), "test": evaluate(model, test_pairs)}
    return model, scores, test_pairs


def save(model):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(),
                "src": model.src_vocab.itos, "tgt": model.tgt_vocab.itos}, MODEL_PATH)


def load():
    ckpt = torch.load(MODEL_PATH)
    src, tgt = Vocab([]), Vocab([])
    src.itos, tgt.itos = ckpt["src"], ckpt["tgt"]
    src.stoi = {w: i for i, w in enumerate(src.itos)}
    tgt.stoi = {w: i for i, w in enumerate(tgt.itos)}
    model = Seq2Seq(src, tgt)
    model.load_state_dict(ckpt["state"])
    return model


_cached_model = None


def translate(glosses):
    """Uygulamanın kullanacağı fonksiyon.
    Model yoksa ya da boş cümle üretirse kural tabanlı yedeğe düşer;
    o da tanımıyorsa kelimeleri olduğu gibi yazar."""
    global _cached_model
    glosses = [g for g in glosses if g != "NONE"]
    if not glosses:
        return ""
    if _cached_model is None and MODEL_PATH.exists():
        _cached_model = load()          # her cümlede diskten yüklemeyelim
    out = ""
    if _cached_model and in_domain(glosses):
        out = _cached_model.translate(glosses)
    return out or prettify(rule_translate(glosses))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    p_demo = sub.add_parser("demo")
    p_demo.add_argument("glosses", nargs="+")
    args = parser.parse_args()

    if args.cmd == "train":
        model, scores, test_pairs = train()
        save(model)
        print(f"\nEğitim : tam eşleşme %{scores['train']['exact']:.1f}  "
              f"BLEU {scores['train']['bleu']:.1f}")
        print(f"Test   : tam eşleşme %{scores['test']['exact']:.1f}  "
              f"BLEU {scores['test']['bleu']:.1f}   "
              f"({len(test_pairs)} örnek, birleşimler eğitimde HİÇ görülmedi)")
        print("\nTestten örnekler:")
        for g, t in random.Random(1).sample(test_pairs, 6):
            out = model.translate(g)
            mark = "✓" if out == prettify(t) else "✗"
            print(f"  {mark} {' '.join(g):<28} -> {out}")
        print(f"\nModel kaydedildi: {MODEL_PATH.relative_to(MODEL_PATH.parents[1])}")
    else:
        print(translate([g.upper() for g in args.glosses]))


if __name__ == "__main__":
    sys.exit(main())
