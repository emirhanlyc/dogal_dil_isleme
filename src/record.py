"""
GÜN 2: Veri kaydı.

Çalıştırma (isaret-dili klasörünün içinden):
    python -m src.record --person emirhan
    python -m src.record --person emirhan --sign WATER        # tek kelime
    python -m src.record --person emirhan --count 30 --camera 0

Tuşlar:
    SPACE : başlat / duraklat (başlayınca örnekler arka arkaya otomatik kaydedilir)
    N / P : sonraki / önceki kelime
    R     : son kaydı sil (yanlış yaptıysan)
    Q/ESC : çık

Mantık (durum makinesi):
    BEKLE  --SPACE-->  HAZIRLAN (1.5 sn)  -->  KAYIT (30 kare)  --> kaydet
       ^                    ^                                         |
       |                    +------ hedef sayıya ulaşılmadıysa -------+
       +---------------- hedef doldu veya SPACE ile duraklatıldı
"""
import argparse
import time

import cv2
import numpy as np

from config import SIGNS, SEQ_LEN, DATA_DIR
from src.cameras import open_camera
from src.features import make_holistic, extract_features, draw_landmarks
from src.ui_text import put_lines
from src.dataset import save_sample, is_good_sample, hand_ratio, print_counts

PREPARE_SECONDS = 1.5

WAIT, PREPARE, RECORD = "BEKLE", "HAZIRLAN", "KAYIT"


def person_count(sign, person):
    return len(list((DATA_DIR / sign).glob(f"{person}_*.npy")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", required=True,
                        help="Kaydı yapan kişinin kısa adı, örn. emirhan")
    parser.add_argument("--sign", choices=SIGNS, help="Sadece bu kelimeyi kaydet")
    parser.add_argument("--count", type=int, default=30,
                        help="Kişi başı kelime başına hedef örnek sayısı")
    parser.add_argument("--camera", default=None,
                        help="Numara (0, 1..) ya da adın bir parçası (ör. camo). Boş bırakılırsa birden fazla kamera varsa sorar")
    args = parser.parse_args()
    person = args.person.lower().replace("_", "-")   # '_' dosya adında ayraç

    signs = [args.sign] if args.sign else SIGNS
    # İlk eksik kelimeden başla
    idx = next((i for i, s in enumerate(signs)
                if person_count(s, person) < args.count), 0)

    cap, cam_index, cam_name = open_camera(args.camera)

    state = WAIT
    state_start = time.time()
    frames = []            # şu anki kaydın kareleri
    last_saved = None      # R tuşu için
    message = ""           # ekranda kısa süreli bilgi

    with make_holistic() as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kameradan görüntü alınamadı.")
                break

            results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            features = extract_features(results, frame.shape[0] / frame.shape[1])
            sign = signs[idx]
            done = person_count(sign, person)

            # --- Durum makinesi -------------------------------------------
            if state == PREPARE and time.time() - state_start >= PREPARE_SECONDS:
                state, frames = RECORD, []

            if state == RECORD:
                frames.append(features)
                if len(frames) == SEQ_LEN:
                    seq = np.stack(frames)                     # (30, 144)
                    if is_good_sample(sign, seq):
                        last_saved = save_sample(sign, person, seq)
                        done += 1
                        message = f"Kaydedildi: {last_saved.name}"
                    else:
                        message = (f"Eller yeterince görünmedi "
                                   f"(%{hand_ratio(seq) * 100:.0f}), kaydedilmedi")
                    if done >= args.count:
                        state = WAIT
                        message = f"{sign} tamamlandı! N ile sonraki kelimeye geç."
                    else:
                        state, state_start = PREPARE, time.time()

            # --- Çizim -----------------------------------------------------
            draw_landmarks(frame, results)
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            if state == RECORD:
                cv2.circle(frame, (w - 40, 40), 18, (0, 0, 255), -1)   # kırmızı nokta
                status = f"KAYIT  {len(frames)}/{SEQ_LEN}"
            elif state == PREPARE:
                left = PREPARE_SECONDS - (time.time() - state_start)
                status = f"Hazırlan... {left:.1f}"
            else:
                status = "BEKLE  (SPACE: başla)"

            frame = put_lines(frame, [
                f"Kelime: {sign}   ({idx + 1}/{len(signs)})",
                f"İlerleme: {done}/{args.count}   Kişi: {person}",
                status,
            ], size=26)
            frame = put_lines(frame, [
                message or " ",
                "SPACE başla/durdur   N/P kelime   R son kaydı sil   Q çık",
            ], origin=(10, h - 70), size=18)

            # Kayıt sırasında ilerleme çubuğu
            if state == RECORD:
                bar = int(w * len(frames) / SEQ_LEN)
                cv2.rectangle(frame, (0, h - 8), (bar, h), (0, 0, 255), -1)

            cv2.imshow("Gun 2 - Veri kaydi", frame)

            # --- Tuşlar ----------------------------------------------------
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                if state == WAIT:
                    state, state_start, message = PREPARE, time.time(), ""
                else:
                    state, message = WAIT, "Duraklatıldı"
            elif key in (ord("n"), ord("p")) and state == WAIT:
                idx = (idx + (1 if key == ord("n") else -1)) % len(signs)
                message = ""
            elif key == ord("r") and last_saved is not None and state != RECORD:
                # Bekleme veya hazırlanma sırasında çalışır; kayıt anında çalışmaz
                if last_saved.exists():
                    last_saved.unlink()
                    message = f"Silindi: {last_saved.name}"
                last_saved = None

    cap.release()
    cv2.destroyAllWindows()
    print()
    print_counts(target=args.count)


if __name__ == "__main__":
    main()
