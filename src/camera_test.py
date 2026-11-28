"""
GÜN 1 TESTİ: Kamerayı aç, iskeleti çiz, özellik vektörünü kontrol et.

Çalıştırma (isaret-dili klasörünün içinden):
    python -m src.camera_test
    python -m src.camera_test --camera 1     # başka bir kamera için

Çıkış: q veya ESC
"""
import argparse
import time
from collections import deque

import cv2

from config import SEQ_LEN, FEATURE_DIM
from src.cameras import open_camera
from src.features import make_holistic, extract_features, draw_landmarks
from src.ui_text import put_lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default=None,
                        help="Numara (0, 1..) ya da adın bir parçası (ör. camo). Boş bırakılırsa birden fazla kamera varsa sorar")
    args = parser.parse_args()

    cap, cam_index, cam_name = open_camera(args.camera)

    # Kayan pencere: son SEQ_LEN karenin özelliklerini tutar.
    # deque(maxlen=30) dolunca yeni eleman eklendiğinde en eskisi kendiliğinden atılır.
    window = deque(maxlen=SEQ_LEN)
    last_time = time.time()
    fps = 0.0

    with make_holistic() as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kameradan görüntü alınamadı.")
                break

            # MediaPipe RGB ister, OpenCV BGR verir.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False          # küçük bir hız kazancı
            results = holistic.process(rgb)

            features = extract_features(results, frame.shape[0] / frame.shape[1])  # (144,)
            window.append(features)

            # Noktaları çiz, sonra ayna görüntüsü yap (kendini ayna gibi gör).
            # Not: İşlemeyi aynalamadan ÖNCE yapıyoruz ki "sol el" gerçekten
            # senin sol elin olsun. Kayıt ve tahminde de aynı sıra kullanılacak.
            draw_landmarks(frame, results)
            frame = cv2.flip(frame, 1)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_time, 1e-6))
            last_time = now

            def var_yok(x):
                return "var" if x is not None else "yok"

            lines = [
                f"FPS: {fps:.0f}",
                f"Vücut: {var_yok(results.pose_landmarks)}   "
                f"Sol el: {var_yok(results.left_hand_landmarks)}   "
                f"Sağ el: {var_yok(results.right_hand_landmarks)}",
                f"Özellik boyutu: {features.shape}  (beklenen: ({FEATURE_DIM},))",
                f"Pencere: {len(window)}/{SEQ_LEN} kare",
                "Çıkış: q",
            ]
            frame = put_lines(frame, lines)
            cv2.imshow("Gun 1 - Kamera testi", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
