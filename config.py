"""
Projenin tüm ayarları burada. Başka dosyalar bu değerleri buradan okur.
Bir ayarı değiştirmek istersen sadece bu dosyayı değiştirmen yeter.
"""
from pathlib import Path

# --- Klasörler -------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"          # kendi kayıtlarımız: data/raw/<KELIME>/<kisi>_<no>.npy
KAGGLE_RAW_DIR = ROOT / "data" / "kaggle_raw"   # Kaggle'dan inen ham dosyalar
KAGGLE_DIR = ROOT / "data" / "kaggle"     # dönüştürülmüş Kaggle verisi, aynı düzen
MODEL_DIR = ROOT / "models"

# --- Kelime listesi (ASL) ---------------------------------------------------
# Sol taraf: bizim etiketimiz. Sağ taraf: Kaggle "asl-signs" veri setindeki adı.
# None = Kaggle'da yok, sadece kendi kayıtlarımızdan gelir.
# Kaggle'daki gerçek listeyi görmek için:  python -m src.kaggle_data list --all
KAGGLE_NAMES = {
    "NONE": None,            # "işaret yok" sınıfı: kendimiz kaydediyoruz
    # ortak
    "YES": "yes", "NO": "no", "PLEASE": "please", "THANK_YOU": "thankyou","HELLO": "hello", "GOODBYE": "bye", 
    "WHERE": "where", "WAIT": "wait",
    # hastane
    "SICK": "sick", "HURT": "owie", "HEAD": "head", "BATHROOM": "potty",
    # kafe
    "WATER": "water", "DRINK": "drink", "MILK": "milk", "FOOD": "food",
    "HUNGRY": "hungry", "THIRSTY": "thirsty", "HOT": "hot",
}
# NONE sınıfı şart: bu sınıf olmazsa model boşta dururken bile
# sürekli bir kelime tahmin eder.
SIGNS = list(KAGGLE_NAMES)

# Kaggle videolarının yükseklik/genişlik oranı. Kaynak bunu belirtmiyor; vücut
# oranlarından tahmin ettik: üst kol / omuz genişliği Kaggle'da 0.52 ölçüldü, gerçekte
# ~0.9 -> dikey telefon (9:16) ile tutarlı. Bu yüzden 16/9.
KAGGLE_ASPECT = 16 / 9

# --- Dizi ayarları ----------------------------------------------------------
SEQ_LEN = 30          # bir örnek = 30 kare (yaklaşık 1-1.5 saniye)

# --- Özellik vektörü --------------------------------------------------------
# Her karede şu noktaları alıyoruz (her nokta x, y, z = 3 sayı):
#   - Üst gövde: 6 nokta (iki omuz, iki dirsek, iki bilek)
#   - Sol el:   21 nokta
#   - Sağ el:   21 nokta
POSE_IDS = [11, 12, 13, 14, 15, 16]   # MediaPipe Pose numaraları
N_HAND = 21
FEATURE_DIM = (len(POSE_IDS) + 2 * N_HAND) * 3   # = 144
