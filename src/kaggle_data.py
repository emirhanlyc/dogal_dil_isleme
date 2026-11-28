"""
Kaggle "asl-signs" (Google - Isolated Sign Language Recognition) verisini
indirir ve bizim formatımıza, yani (30, 144) boyutlu .npy dosyalarına çevirir.

Komutlar (isaret-dili klasörünün içinden):
    python -m src.kaggle_data list              # seçtiğimiz kelimeler Kaggle'da var mı, kaç örnek?
    python -m src.kaggle_data list --all        # Kaggle'daki 250 kelimenin hepsi
    python -m src.kaggle_data download --max-per-sign 300
    python -m src.kaggle_data convert

Kaggle dosya yapısı:
    train.csv                     -> path, participant_id, sequence_id, sign
    train_landmark_files/<pid>/<seq>.parquet
        Her satır = bir karedeki bir nokta:
        frame, row_id, type (face/left_hand/pose/right_hand), landmark_index, x, y, z
        Görünmeyen noktaların x, y, z değeri NaN (boş) olur.
"""
import argparse
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from config import (KAGGLE_NAMES, KAGGLE_RAW_DIR, KAGGLE_DIR, SEQ_LEN, KAGGLE_ASPECT,
                    N_HAND)
from src.features import features_from_arrays

COMPETITION = "asl-signs"
N_POINTS = {"pose": 33, "left_hand": N_HAND, "right_hand": N_HAND}

# Kaggle adı -> bizim etiketimiz (ters sözlük)
LABEL_OF = {k: ours for ours, k in KAGGLE_NAMES.items() if k is not None}


# ---------------------------------------------------------------------------
# 1) Dönüştürme: tek bir parquet dosyası -> (30, 144)
# ---------------------------------------------------------------------------
def resample_indices(n_frames: int, target: int = SEQ_LEN) -> np.ndarray:
    """n_frames kareden eşit aralıklı target kare seç.
    Örnek: 60 kare -> her 2 kareden biri. 15 kare -> her kare iki kez."""
    return np.linspace(0, n_frames - 1, target).round().astype(int)


def parquet_to_arrays(df: pd.DataFrame):
    """Kaggle tablosunu üç diziye ayırır:
    pose (F, 33, 3), left (F, 21, 3), right (F, 21, 3). F = kare sayısı."""
    frames = np.sort(df["frame"].unique())
    out = {}
    for part, n in N_POINTS.items():
        sub = df[df["type"] == part].sort_values(["frame", "landmark_index"])
        out[part] = sub[["x", "y", "z"]].to_numpy(np.float32).reshape(len(frames), n, 3)
    return out["pose"], out["left_hand"], out["right_hand"]


def arrays_to_features(pose, left, right) -> np.ndarray:
    """Her kareyi bizim features_from_arrays fonksiyonumuzdan geçirir.
    Kamera kayıtlarımızla birebir aynı normalizasyon uygulanmış olur."""
    def present(points):
        # Tamamı NaN ise o kare için bu parça görünmüyor demektir
        return None if np.isnan(points).all() else np.nan_to_num(points)

    # Kaggle kayıtlarının başında/sonunda eller henüz kalkmamış oluyor.
    # İlk ve son "el görünen" kare arasını alıyoruz ki 30 karenin hepsi işarete ait olsun.
    hand_seen = ~(np.isnan(left).all(axis=(1, 2)) & np.isnan(right).all(axis=(1, 2)))
    if hand_seen.any():
        first, last = np.flatnonzero(hand_seen)[[0, -1]]
        pose, left, right = (a[first:last + 1] for a in (pose, left, right))

    rows = []
    for i in resample_indices(len(pose)):
        p = pose[i]
        # Omuzlar yoksa normalizasyon yapılamaz: gövdeyi görünmüyor say
        p = None if np.isnan(p[[11, 12]]).any() else np.nan_to_num(p)
        rows.append(features_from_arrays(p, present(left[i]), present(right[i]),
                                         aspect=KAGGLE_ASPECT))
    return np.stack(rows)


def convert_file(parquet_path: Path) -> np.ndarray:
    df = pd.read_parquet(parquet_path, columns=["frame", "type", "landmark_index",
                                                "x", "y", "z"])
    return arrays_to_features(*parquet_to_arrays(df))


# ---------------------------------------------------------------------------
# 2) train.csv'den seçtiğimiz kelimeleri bul
# ---------------------------------------------------------------------------
def load_index() -> pd.DataFrame:
    csv = KAGGLE_RAW_DIR / "train.csv"
    if not csv.exists():
        raise SystemExit("train.csv yok. Önce:  python -m src.kaggle_data download")
    return pd.read_csv(csv)


def selected_rows(index: pd.DataFrame, max_per_sign=None) -> pd.DataFrame:
    rows = index[index["sign"].isin(LABEL_OF)]
    if max_per_sign:
        # Her kelimeden en fazla N örnek; kişiler arasında dengeli olsun diye karıştır
        rows = (rows.sample(frac=1, random_state=0)
                    .groupby("sign", group_keys=False).head(max_per_sign))
    return rows


def cmd_list(show_all: bool):
    index = load_index()
    counts = index["sign"].value_counts()
    print(f"Kaggle'da {len(counts)} kelime, {len(index)} örnek, "
          f"{index['participant_id'].nunique()} kişi var.\n")
    for ours, k in KAGGLE_NAMES.items():
        if k is None:
            print(f"  {ours:<10} -> (kendi kaydımız)")
        elif k in counts:
            print(f"  {ours:<10} -> {k:<12} {counts[k]:>5} örnek")
        else:
            print(f"  {ours:<10} -> {k:<12}  BULUNAMADI, config.py'de değiştir")
    if show_all:
        print("\nTüm Kaggle kelimeleri:")
        print(", ".join(sorted(counts.index)))


# ---------------------------------------------------------------------------
# 3) İndirme (Kaggle API) ve toplu dönüştürme
# ---------------------------------------------------------------------------
def _api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise SystemExit("Kaggle paketi yok. Kur:  python -m pip install kaggle")
    api = KaggleApi()
    try:
        # Kaggle 2.x: önce bir kez  "python -m kaggle auth login"  ile giriş yapılır
        # (ya da token ~/.kaggle/access_token dosyasına yazılır).
        api.authenticate()
    except Exception as e:
        raise SystemExit(f"Kaggle girişi yok ({e}).\n"
                         "Bir kez şunu çalıştır:  python -m kaggle auth login")
    return api


def _unzip_in_place(zipped: Path):
    """x.parquet.zip -> x.parquet (aynı klasöre açar, zip'i siler)."""
    with zipfile.ZipFile(zipped) as z:
        z.extractall(zipped.parent)
    zipped.unlink()


def _download(api, remote: str, retries=6):
    """Tek bir dosyayı indirir.
    - Kaggle dosyayı  path + remote  yoluna kaydeder, bu yüzden path = ana klasör.
    - Bazen .zip olarak gönderir: açarız.
    - 429 (çok fazla istek) gelirse bekleyip tekrar deneriz; her seferinde daha uzun."""
    import requests

    target = KAGGLE_RAW_DIR / remote
    zipped = target.with_name(target.name + ".zip")
    if target.exists():
        return "var"
    if zipped.exists():
        _unzip_in_place(zipped)
        return "var"
    for attempt in range(retries):
        try:
            api.competition_download_file(COMPETITION, remote,
                                          path=str(KAGGLE_RAW_DIR), quiet=True)
            break
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                time.sleep(15 * 2 ** attempt)        # 15, 30, 60, 120... saniye
                continue
            raise
    else:
        raise RuntimeError(f"429 sınırı aşılamadı: {remote}")
    if zipped.exists():
        _unzip_in_place(zipped)
    time.sleep(0.5)          # Kaggle'ı yormamak için dosyalar arasında kısa ara
    return "indi"


def fix_old_layout():
    """İlk sürümdeki hata: dosyalar  .../<pid>/train_landmark_files/<pid>/  altına
    iç içe inmişti. Onları doğru yere taşır ve zip'leri açar."""
    moved = 0
    root = KAGGLE_RAW_DIR / "train_landmark_files"
    for f in list(root.glob("*/train_landmark_files/*/*")):
        dest = root / f.parent.name / f.name
        if not dest.exists():
            f.replace(dest)
            moved += 1
        else:
            f.unlink()
    for d in sorted(root.glob("*/train_landmark_files/*"), reverse=True):
        d.rmdir()
    for d in root.glob("*/train_landmark_files"):
        d.rmdir()
    for z in root.glob("*/*.parquet.zip"):
        _unzip_in_place(z)
    return moved


def _kaggle_ready(api) -> bool:
    """Kaggle şu an indirmeye izin veriyor mu? Küçük bir dosyayla dener."""
    import tempfile
    try:
        api.competition_download_file(COMPETITION, "sign_to_prediction_index_map.json",
                                      path=tempfile.mkdtemp(), quiet=True, force=True)
        return True
    except Exception:
        return False


def wait_until_ready(api, max_hours, every_minutes=15):
    """Hız sınırı engeli kalkana kadar bekler. Sık denemek engeli uzatabilir,
    bu yüzden 15 dakikada bir deniyoruz."""
    deadline = time.time() + max_hours * 3600
    while not _kaggle_ready(api):
        if time.time() > deadline:
            raise SystemExit(f"{max_hours} saat beklendi, Kaggle hâlâ izin vermiyor. Sonra tekrar dene.")
        print(f"  {time.strftime('%H:%M')} Kaggle henüz izin vermiyor, "
              f"{every_minutes} dk sonra tekrar denenecek...", flush=True)
        time.sleep(every_minutes * 60)
    print(f"  {time.strftime('%H:%M')} Kaggle erişimi açık.", flush=True)


def cmd_download(max_per_sign, workers, wait_hours=0):
    api = _api()
    if wait_hours:
        wait_until_ready(api, wait_hours)
    _download(api, "train.csv")
    if (KAGGLE_RAW_DIR / "train_landmark_files").exists():
        fixed = fix_old_layout()
        if fixed:
            print(f"Eski düzendeki {fixed} dosya doğru yere taşındı.")
    rows = selected_rows(load_index(), max_per_sign)
    todo = [p for p in rows["path"] if not (KAGGLE_RAW_DIR / p).exists()]
    print(f"{len(rows)} dosyanın {len(rows) - len(todo)} tanesi zaten var, "
          f"{len(todo)} tane indirilecek...")
    done = failed = streak = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download, api, p) for p in todo]
        for f in as_completed(futures):
            try:
                f.result()
                streak = 0
            except Exception as e:            # bir dosya hata verirse diğerleri devam etsin
                failed += 1
                streak += 1
                if failed <= 5:
                    print(f"  hata: {str(e)[:120]}")
                if streak >= 20:
                    # Üst üste 20 hata = Kaggle yine engelledi. Israr etmek engeli uzatır.
                    pool.shutdown(wait=False, cancel_futures=True)
                    print(f"Üst üste 20 hata: Kaggle yine engelledi. {done} dosya işlendi. "
                          "Sonra tekrar çalıştır, kaldığı yerden devam eder.")
                    return
            done += 1
            if done % 100 == 0 or done == len(futures):
                print(f"  {done}/{len(futures)}  (hatalı: {failed})", flush=True)
    if failed:
        print(f"{failed} dosya inmedi. Komutu tekrar çalıştırırsan sadece eksikleri indirir.")
    print("Bitti. Şimdi:  python -m src.kaggle_data convert")


def cmd_extract(zip_path, max_per_sign=None):
    """Tarayıcıdan indirilen train_landmark_files.zip içinden SADECE bizim
    kelimelerimizin dosyalarını çıkarır. 40 GB'ı açmaya gerek kalmaz.
    Zip içindeki yollar '<kişi>/<dizi>.parquet' biçiminde."""
    zip_path = Path(zip_path).expanduser()
    rows = selected_rows(load_index(), max_per_sign)
    extracted = skipped = missing = 0
    with zipfile.ZipFile(zip_path) as z:
        members = set(z.namelist())
        for i, rel in enumerate(rows["path"], 1):
            target = KAGGLE_RAW_DIR / rel
            if target.exists():
                skipped += 1
                continue
            member = rel.removeprefix("train_landmark_files/")
            if member not in members:
                missing += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted += 1
            if i % 500 == 0:
                print(f"  {i}/{len(rows)}", flush=True)
    print(f"Çıkarılan: {extracted}   zaten vardı: {skipped}   zip'te yok: {missing}")
    print("Şimdi:  python -m src.kaggle_data convert")


def cmd_convert():
    rows = selected_rows(load_index())
    ok = missing = failed = 0
    for r in rows.itertuples():
        src = KAGGLE_RAW_DIR / r.path
        if not src.exists():
            missing += 1
            continue
        out = KAGGLE_DIR / LABEL_OF[r.sign] / f"{r.participant_id}_{r.sequence_id}.npy"
        if out.exists():
            ok += 1
            continue
        try:
            seq = convert_file(src)
        except Exception as e:                       # bozuk dosya olursa atla
            failed += 1
            print(f"  atlandı: {r.path} ({e})")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, seq)
        ok += 1
    print(f"Dönüştürülen: {ok}   indirilmemiş: {missing}   hatalı: {failed}")
    from src.dataset import print_counts
    print_counts(KAGGLE_DIR, target=0)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("--all", action="store_true")
    p_dl = sub.add_parser("download")
    p_dl.add_argument("--max-per-sign", type=int, default=300)
    p_dl.add_argument("--workers", type=int, default=3)   # 8 ile 429 hatası aldık
    p_dl.add_argument("--wait-hours", type=float, default=0,
                      help="Kaggle engelliyse en fazla bu kadar saat bekle (15 dk'da bir dener)")
    p_ex = sub.add_parser("extract", help="Tarayıcıdan inen zip'ten bizim kelimeleri çıkar")
    p_ex.add_argument("--zip", default="~/Downloads/train_landmark_files.zip")
    p_ex.add_argument("--max-per-sign", type=int, default=None,
                      help="Boş bırakılırsa her kelimenin bütün örnekleri")
    sub.add_parser("convert")
    args = parser.parse_args()

    if args.cmd == "list":
        cmd_list(args.all)
    elif args.cmd == "download":
        cmd_download(args.max_per_sign, args.workers, args.wait_hours)
    elif args.cmd == "extract":
        cmd_extract(args.zip, args.max_per_sign)
    else:
        cmd_convert()


if __name__ == "__main__":
    main()
