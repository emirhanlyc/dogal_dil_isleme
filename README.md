# İşaret Dili → Türkçe Cümle → Ses

Kamerada yapılan işaret dili (ASL) hareketlerini tanır, Türkçe cümleye çevirir ve sesli okur.

Örnek: **WHERE + BATHROOM** → *"Tuvalet nerede?"* 🔊

## Kurulum

1. **Python 3.11** kur. (MediaPipe, Python 3.13'ü desteklemiyor.)
2. Projeyi indir:
   ```
   git clone https://github.com/emirhanlyc/dogal_dil_isleme.git
   cd dogal_dil_isleme
   ```
3. Kütüphaneleri kur:
   ```
   python -m pip install -r requirements.txt
   ```

## Çalıştırma

```
python -m src.app
```

Birden fazla kamera varsa program sorar. Numarayı yaz, Enter'a bas.

**Nasıl kullanılır?**
- Bir işaret yap, sonra **ellerini indir.** Kelime eklenir.
- Cümle bitince ellerini **2 saniye** aşağıda tut. Cümle sesli okunur.
- Belin ve dirseklerin kadrajda görünsün.

**Tuşlar:** `Q` çık · `C` temizle · `Backspace` son kelimeyi sil · `S` tekrar seslendir · `K` kamera değiştir

## Tanınan kelimeler

YES, NO, PLEASE, THANK_YOU, WHERE, WAIT, SICK, HURT, HEAD, BATHROOM, WATER, DRINK, MILK, FOOD, HUNGRY, THIRSTY, HOT

## Test

Kamera gerekmez:
```
python -m tests.test_features
python -m tests.test_live
```

## Nasıl çalışır?

```
Kamera → MediaPipe (el ve vücut noktaları) → LSTM (kelime) → Seq2Seq (Türkçe cümle) → gTTS (ses)
```

| Klasör | İçerik |
|---|---|
| `src/` | Uygulama kodu |
| `src/nlp/` | Türkçe cümle üretimi |
| `models/` | Eğitilmiş modeller |
| `tests/` | Testler |

## Modeli yeniden eğitmek

Veri bu repoda yok (çok büyük). Kaggle'daki **asl-signs** veri seti gerekir.

1. Kaggle'da yarışma kurallarını kabul et: kaggle.com/competitions/asl-signs
2. `train.csv` ve `train_landmark_files.zip` dosyalarını indir. `train.csv` dosyasını `data/kaggle_raw/` klasörüne koy.
3. Sırayla çalıştır:
   ```
   python -m src.kaggle_data extract --zip <zip-dosyasının-yolu>
   python -m src.kaggle_data convert
   python -m src.train_sign
   ```

## Ekip

Burak Şahin Özay · Durmuş Talha İnan · Emirhan Çimen

Doğal Dil İşleme dersi dönem projesi
