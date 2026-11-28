"""
OpenCV'nin cv2.putText fonksiyonu Türkçe harfleri (ğ, ş, ı, ö, ç, ü) yazamaz.
Bu yüzden yazıları Pillow (PIL) kütüphanesiyle çiziyoruz.

Hız notu: İlk sürüm her çağrıda BÜTÜN görüntüyü PIL'e çevirip geri alıyordu
(720p'de ~8 ms, 3 çağrıyla ~23 ms/kare = FPS'in yarısı). Artık sadece yazı
kutusunun kapladığı küçük bölgeyi çeviriyoruz.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_PATHS = ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"]
_font_cache = {}
_measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))


def _font(size):
    if size not in _font_cache:
        for path in _FONT_PATHS:
            try:
                _font_cache[size] = ImageFont.truetype(path, size)
                break
            except OSError:
                continue
        else:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


def put_lines(frame, lines, origin=(10, 10), size=22, color=(255, 255, 255)):
    """
    frame : OpenCV görüntüsü (BGR renk sırası)
    lines : yazılacak satırların listesi
    Satırları yarı saydam siyah bir kutunun üzerine yazar ve kareyi döner.
    """
    font = _font(size)
    x, y = origin
    line_h = int(size * 1.35)
    width = int(max(_measure.textlength(t, font=font) for t in lines)) + 16
    h, w = frame.shape[:2]
    # Kutunun kapladığı bölge (görüntü sınırları içinde)
    x0, y0 = max(x - 8, 0), max(y - 6, 0)
    x1, y1 = min(x + width, w), min(y + line_h * len(lines) + 4, h)
    if x1 <= x0 or y1 <= y0:
        return frame

    region = frame[y0:y1, x0:x1]
    # Yarı saydam siyah kutu: bölgeyi karart
    region = (region * 0.4).astype(np.uint8)
    img = Image.fromarray(region[:, :, ::-1])               # BGR -> RGB
    draw = ImageDraw.Draw(img)
    for i, text in enumerate(lines):
        draw.text((x - x0, y - y0 + i * line_h), text, font=font, fill=color)
    frame[y0:y1, x0:x1] = np.asarray(img)[:, :, ::-1]       # RGB -> BGR
    return frame
