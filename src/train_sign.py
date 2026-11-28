"""
İşaret tanıma modeli: (30, 144) hareket dizisi -> kelime

Çalıştırma (isaret-dili klasöründen):
    python -m src.train_sign                 # LSTM
    python -m src.train_sign --arch gru      # GRU ile karşılaştırma

Önemli kararlar:
1) KİŞİYE GÖRE BÖLME: Test kişileri eğitimde hiç görülmez. Rastgele bölseydik
   aynı kişinin örnekleri hem eğitimde hem testte olurdu ve sonuç yapay olarak
   yüksek çıkardı. Demoda model sizi ilk kez görecek, test de buna benzemeli.
2) VERİ ARTIRMA: Az veri var; her epoch'ta örneklerin biraz değiştirilmiş
   kopyalarını gösteriyoruz (ayna, ölçek, gürültü, hız).
3) KARŞILAŞTIRMA: Basit bir model (lojistik regresyon) da eğitiyoruz.
   LSTM onu geçemiyorsa zaman bilgisini kullanmıyor demektir.
"""
import argparse
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from config import SIGNS, SEQ_LEN, FEATURE_DIM, POSE_IDS, N_HAND, \
    DATA_DIR, KAGGLE_DIR, MODEL_DIR

MODEL_PATH = MODEL_DIR / "sign_model.pt"


# ---------------------------------------------------------------------------
# 1) Veri yükleme ve kişiye göre bölme
# ---------------------------------------------------------------------------
def load_all():
    """Dönüş: X (N, 30, 144), y (N,) sınıf numarası, people (N,) kişi adı"""
    X, y, people = [], [], []
    for source in (KAGGLE_DIR, DATA_DIR):
        for label, sign in enumerate(SIGNS):
            for f in sorted((source / sign).glob("*.npy")):
                X.append(np.load(f))
                y.append(label)
                people.append(f.stem.rsplit("_", 1)[0])
    if not X:
        raise SystemExit("Veri yok. Önce:  python -m src.kaggle_data convert")
    # int64: Windows'ta numpy varsayılanı int32, PyTorch'un kayıp fonksiyonu int64 ister
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64), np.array(people)


def split_by_person(people, n_val=3, n_test=4, seed=0, always_train=()):
    """Kişileri üç gruba ayırır. Bir kişinin TÜM örnekleri tek grupta olur.

    always_train: her zaman eğitimde kalacak kişiler (kendi kayıtlarımız).
    Neden? NONE gibi SADECE bizim kaydettiğimiz sınıflar test grubuna düşerse
    model onları hiç öğrenemez. Bu kişiler karıştırmaya da girmez, böylece
    Kaggle kişilerinin bölünmesi önceki eğitimlerle aynı kalır (karşılaştırılabilir)."""
    uniq = sorted(set(people) - set(always_train))
    random.Random(seed).shuffle(uniq)
    test_p, val_p = set(uniq[:n_test]), set(uniq[n_test:n_test + n_val])
    test = np.isin(people, list(test_p))
    val = np.isin(people, list(val_p))
    train = ~(test | val)
    return train, val, test


# ---------------------------------------------------------------------------
# 2) Veri artırma
# ---------------------------------------------------------------------------
_P = len(POSE_IDS) * 3                  # gövde kısmının uzunluğu (18)
_H = N_HAND * 3                         # bir elin uzunluğu (63)
# Gövdede sol-sağ çiftleri: (sol omuz, sağ omuz), (sol dirsek, sağ dirsek), ...
_POSE_SWAP = [1, 0, 3, 2, 5, 4]


def mirror(seq):
    """Ayna görüntüsü: x koordinatının işaretini çevir, sol ve sağı yer değiştir.
    Neden? Kaggle verisinde bazı kişiler solak / bazı kayıtlar aynalı olabilir.
    Böylece model hangi elle yapıldığından bağımsız öğrenir."""
    s = seq.reshape(SEQ_LEN, -1, 3).copy()          # (30, 48, 3)
    visible = np.any(s != 0, axis=2, keepdims=True)  # görünmeyen nokta 0 kalmalı
    s[..., 0] *= -1
    s = np.where(visible, s, 0)
    pose = s[:, :len(POSE_IDS)][:, _POSE_SWAP]
    left = s[:, len(POSE_IDS):len(POSE_IDS) + N_HAND]
    right = s[:, len(POSE_IDS) + N_HAND:]
    return np.concatenate([pose, right, left], axis=1).reshape(SEQ_LEN, -1)


def augment(seq, rng):
    if rng.random() < 0.5:
        seq = mirror(seq)
    seq = seq.copy()
    visible = seq != 0
    seq *= rng.uniform(0.9, 1.1)                                   # boyut
    seq += rng.normal(0, 0.02, seq.shape).astype(np.float32)       # titreme
    seq = np.where(visible, seq, 0)                                # boşlar boş kalsın
    # Hız: hareketin rastgele %80-100'lük bir parçasını alıp 30 kareye yay
    keep = rng.integers(int(SEQ_LEN * 0.8), SEQ_LEN + 1)
    start = rng.integers(0, SEQ_LEN - keep + 1)
    idx = np.linspace(start, start + keep - 1, SEQ_LEN).round().astype(int)
    return seq[idx].astype(np.float32)


# ---------------------------------------------------------------------------
# 3) Model
# ---------------------------------------------------------------------------
class SignModel(nn.Module):
    """
    (B, 30, 144) -> Linear (her kareyi 64 sayıya sıkıştır)
                 -> LSTM veya GRU, 2 katman (zaman içindeki değişimi okur)
                 -> son adım + tüm adımların ortalaması
                 -> Linear -> (B, sınıf sayısı)
    """
    def __init__(self, n_classes, arch="lstm", hidden=64):
        super().__init__()
        self.arch = arch
        self.proj = nn.Sequential(nn.Linear(FEATURE_DIM, hidden), nn.ReLU())
        rnn = nn.LSTM if arch == "lstm" else nn.GRU
        self.rnn = rnn(hidden, hidden, num_layers=2, batch_first=True, dropout=0.3)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 2, n_classes))

    def forward(self, x):
        out, _ = self.rnn(self.proj(x))                     # (B, 30, H)
        summary = torch.cat([out[:, -1], out.mean(dim=1)], dim=1)
        return self.head(summary)


# ---------------------------------------------------------------------------
# 4) Eğitim ve ölçüm
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()


def accuracy(probs, y, k=1):
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([t in row for t, row in zip(y, topk)]))


def train_model(X, y, train, val, arch="lstm", epochs=200, patience=40,
                batch_size=32, seed=0, verbose=True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SignModel(len(SIGNS), arch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    Xtr, ytr = X[train], y[train]
    # Az örnekli sınıfları (ör. 20 NONE kaydı vs ~260 Kaggle örneği) eğitimde
    # tekrar ederek ortanca sınıf boyutuna yaklaştır (oversampling). Yoksa model
    # o sınıfı neredeyse hiç tahmin etmemeyi öğrenir.
    counts = np.bincount(ytr, minlength=len(SIGNS))
    target = int(np.median(counts[counts > 0]))
    extra = [np.repeat(np.flatnonzero(ytr == c), target // counts[c] - 1)
             for c in range(len(SIGNS)) if 0 < counts[c] < target // 2]
    if extra:
        idx = np.concatenate([np.arange(len(ytr))] + extra)
        Xtr, ytr = Xtr[idx], ytr[idx]
        if verbose:
            boosted = [SIGNS[c] for c in range(len(SIGNS)) if 0 < counts[c] < target // 2]
            print(f"Az örnekli sınıflar çoğaltıldı ({', '.join(boosted)} → ~{target})")
    best, best_state, wait = -1.0, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(Xtr))
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            xb = torch.from_numpy(np.stack([augment(Xtr[j], rng) for j in b]))
            loss = loss_fn(model(xb), torch.from_numpy(ytr[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()

        val_acc = accuracy(predict(model, X[val]), y[val])
        if val_acc > best:
            best, wait = val_acc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if verbose and epoch % 20 == 0:
            print(f"epoch {epoch:>3}  kayıp {loss.item():.3f}  doğrulama %{val_acc * 100:.1f}")
        if wait >= patience:                      # erken durdurma
            if verbose:
                print(f"epoch {epoch}: {patience} epoch'tur gelişme yok, durduruldu.")
            break

    model.load_state_dict(best_state)
    return model, best


def baseline(X, y, train, test):
    """Zamanı yok sayan basit model: her özelliğin ortalaması ve std'si."""
    from sklearn.linear_model import LogisticRegression

    def stats(a):
        return np.concatenate([a.mean(axis=1), a.std(axis=1)], axis=1)
    clf = LogisticRegression(max_iter=2000, C=0.5).fit(stats(X[train]), y[train])
    return float((clf.predict(stats(X[test])) == y[test]).mean())


def report(probs, y, present):
    pred = probs.argmax(1)
    print("\nKelime bazında test doğruluğu ve en çok karıştığı kelime:")
    for c in present:
        m = y == c
        if not m.any():
            continue
        wrong = Counter(pred[m & (pred != c)])
        conf = f"  (en çok -> {SIGNS[wrong.most_common(1)[0][0]]})" if wrong else ""
        print(f"  {SIGNS[c]:<10} %{np.mean(pred[m] == c) * 100:>5.1f}  ({m.sum()} örnek){conf}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["lstm", "gru"], default="lstm")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    X, y, people = load_all()
    own_people = {f.stem.rsplit("_", 1)[0] for f in DATA_DIR.glob("*/*.npy")}
    train, val, test = split_by_person(people, seed=args.seed, always_train=own_people)
    present = sorted(set(y))
    print(f"{len(X)} örnek, {len(set(people))} kişi, {len(present)} sınıf. "
          f"Eğitim {train.sum()} / doğrulama {val.sum()} / test {test.sum()} örnek")
    missing = [SIGNS[c] for c in range(len(SIGNS)) if c not in present]
    if missing:
        print(f"Uyarı: verisi olmayan sınıflar: {', '.join(missing)}")

    model, best_val = train_model(X, y, train, val, arch=args.arch, seed=args.seed)
    probs = predict(model, X[test])
    chance = 1 / len(present)
    print(f"\n=== {args.arch.upper()} sonuç (test kişileri eğitimde hiç görülmedi) ===")
    print(f"Test doğruluğu : %{accuracy(probs, y[test]) * 100:.1f}")
    print(f"Test top-3     : %{accuracy(probs, y[test], 3) * 100:.1f}")
    print(f"Basit model    : %{baseline(X, y, train, test) * 100:.1f}  (zamanı yok sayan)")
    print(f"Rastgele tahmin: %{chance * 100:.1f}")
    report(probs, y[test], present)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "arch": args.arch, "signs": SIGNS},
               MODEL_PATH)
    print(f"\nModel kaydedildi: models/{MODEL_PATH.name}")


if __name__ == "__main__":
    main()
