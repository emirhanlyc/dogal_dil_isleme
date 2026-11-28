"""
CANLI DEMO: kamera -> işaret -> kelime -> Türkçe cümle -> ses

Çalıştırma (isaret-dili klasöründen):
    python -m src.app
    python -m src.app --model models/sign_model_gru.pt --camera 1

Kullanım:
    - Her işareti yap, sonra ELLERİNİ İNDİR (kadrajdan çıkar). Eller inince
      o işaret tanınır ve kelime listesine eklenir.
    - Cümle bitince ellerini yaklaşık 1,5 sn aşağıda tut: cümle Türkçeye
      çevrilir ve seslendirilir.

Tuşlar:  S tekrar seslendir   BACKSPACE son kelimeyi sil   C temizle
         K sıradaki kameraya geç   Q çık

Kamera: Birden fazla kamera varsa açılışta listeden seçtirir.
        Doğrudan seçmek için:  --camera 0   ya da   --camera camo

Akış:
    kare -> MediaPipe -> (144,) -> Segmenter --işaret bitti--> (30,144) -> model
         -> güven yeterliyse kelime -> SentenceBuilder --cümle bitti--> Seq2Seq -> TTS
"""
import argparse
import time

import cv2
import numpy as np
import torch

from config import MODEL_DIR
from src.cameras import open_camera, next_camera, LatestFrame

DISPLAY_SIZE = (960, 540)     # ekranda gösterilen boyut
PROCESS_SIZE = (640, 360)     # MediaPipe'a verilen boyut (daha küçük = daha hızlı)
from src.features import make_holistic, extract_features, draw_landmarks
from src.ui_text import put_lines
from src.segmenter import Segmenter, SentenceBuilder, hands_visible
from src.train_sign import SignModel
from src.nlp.seq2seq import translate
from src import tts


def load_sign_model(path):
    ckpt = torch.load(path)
    model = SignModel(len(ckpt["signs"]), ckpt["arch"])
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt["signs"], ckpt["arch"]


@torch.no_grad()
def classify(model, seq):
    probs = torch.softmax(model(torch.from_numpy(seq[None].astype(np.float32))), 1)[0]
    return probs.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(MODEL_DIR / "sign_model.pt"))
    parser.add_argument("--camera", default=None,
                        help="Numara (0, 1..) ya da adın bir parçası (ör. camo). Boş bırakılırsa birden fazla kamera varsa sorar")
    parser.add_argument("--threshold", type=float, default=0.45,
                        help="Kelimeyi kabul etmek için en düşük güven (0-1)")
    parser.add_argument("--no-sound", action="store_true")
    args = parser.parse_args()

    model, signs, arch = load_sign_model(args.model)
    print(f"Model: {arch.upper()}, {len(signs)} sınıf. Çeviri modeli yükleniyor...")
    translate(["YES"])                         # ilk çağrı modeli belleğe alır

    cap, cam_index, cam_name = open_camera(args.camera)
    cap = LatestFrame(cap)          # her zaman en son kare: gecikme birikmesin

    segmenter = Segmenter()
    sentence = SentenceBuilder()
    last_top3 = []          # son tahminin ilk 3'ü (ekranda göstermek için)
    last_note = ""          # "kabul edildi" / "emin değilim" gibi kısa not
    last_sentence = ""
    fps, last_t = 0.0, time.time()

    with make_holistic() as holistic:
        while True:
            ok, frame = cap.read() 
            if not ok:
                print("Kameradan görüntü alınamadı.")
                break

            # Hız: ekranda 960x540 göster, MediaPipe'a 640x360 ver. Noktalar 0-1
            # arası (oransal) olduğu için küçültmek özellikleri değiştirmez.
            frame = cv2.resize(frame, DISPLAY_SIZE)
            small = cv2.resize(frame, PROCESS_SIZE)
            results = holistic.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            feats = extract_features(results, PROCESS_SIZE[1] / PROCESS_SIZE[0])
            hands_now = hands_visible(feats)

            # 1) İşaret bitti mi?
            seq = segmenter.update(feats)
            if seq is not None:
                probs = classify(model, seq)
                order = np.argsort(-probs)[:3]
                last_top3 = [(signs[i], probs[i]) for i in order]
                word, p = last_top3[0]
                if p >= args.threshold and word != "NONE":
                    sentence.add(word)
                    last_note = f"Eklendi: {word} (%{p * 100:.0f})"
                else:
                    last_note = f"Emin değilim (%{p * 100:.0f}), eklenmedi"

            # 2) Cümle bitti mi?
            words = sentence.tick(hands_now or segmenter.active)
            if words:
                last_sentence = translate(words)
                print(f"{' '.join(words):<35} -> {last_sentence}")
                if not args.no_sound:
                    tts.speak(last_sentence)

            # 3) Ekran
            draw_landmarks(frame, results)
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
            last_t = now

            if segmenter.active:
                status = f"● İşaret okunuyor... ({len(segmenter.frames)} kare)"
            elif sentence.words:
                left = (sentence.idle_frames - sentence.idle) / max(fps, 1)
                status = f"Sonraki işaret ya da bekle: cümle {left:.1f} sn sonra biter"
            else:
                status = "Hazır: bir işaret yap, sonra ellerini indir"

            top3 = "   ".join(f"{s} %{p * 100:.0f}" for s, p in last_top3) or "-"
            frame = put_lines(frame, [
                status,
                f"Son tahmin: {top3}",
                last_note or " ",
                f"Kelimeler: {' '.join(sentence.words) or '-'}",
            ], size=22)
            frame = put_lines(frame, [
                f"Cümle: {last_sentence or '-'}",
            ], origin=(10, h - 90), size=30, color=(120, 255, 120))
            frame = put_lines(frame, [
                f"S seslendir   BACKSPACE sil   C temizle   K kamera değiştir   Q çık"
                f"      [{cam_index}] {cam_name}   FPS {fps:.0f}",
            ], origin=(10, h - 36), size=16)
            cv2.imshow("Isaret Dili -> Turkce", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                sentence.clear()
                last_sentence, last_note, last_top3 = "", "", []
            elif key == 8:                                   # Backspace
                sentence.undo()
            elif key == ord("s") and last_sentence and not args.no_sound:
                tts.speak(last_sentence)
            elif key == ord("k"):
                # Sıradaki görüntü veren kameraya geç. Yarım kalan işaret atılır,
                # çünkü iki farklı kameranın kareleri tek işarette karışmamalı.
                cap.release()
                switched = next_camera(cam_index)
                if switched:
                    cap, cam_index, cam_name = switched
                    last_note = f"Kamera değişti: {cam_name}"
                else:
                    cap, cam_index, cam_name = open_camera(str(cam_index))
                    last_note = "Görüntü veren başka kamera yok"
                cap = LatestFrame(cap)
                segmenter = Segmenter()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
