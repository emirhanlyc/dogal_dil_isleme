"""
MediaPipe çıktısını modelin anlayacağı sayı dizisine çevirir.

Akış:  kamera karesi -> MediaPipe Holistic -> noktalar -> normalize -> (144,) dizi

Bu dosyadaki en önemli fonksiyon `features_from_arrays`. Kameraya veya
MediaPipe'a bağlı değildir, sadece sayı dizileriyle çalışır. Bu yüzden
kamerasız da test edilebilir (tests/test_features.py).
"""
import numpy as np
import mediapipe as mp

from config import POSE_IDS, N_HAND, FEATURE_DIM

_holistic = mp.solutions.holistic
_drawing = mp.solutions.drawing_utils

# Omuz noktalarının numaraları (MediaPipe Pose'da 11 = sol omuz, 12 = sağ omuz)
L_SHOULDER, R_SHOULDER = 11, 12

# Kişi kadrajda ama omuzlar bulunamazsa kullanılacak yaklaşık değerler.
# Görüntü koordinatları 0-1 arasında; ekranın ortası (0.5, 0.5).
_FALLBACK_CENTER = np.array([0.5, 0.5])
_FALLBACK_SCALE = 0.3


def make_holistic():
    """MediaPipe Holistic nesnesi oluşturur (vücut + iki el + yüz)."""
    return _holistic.Holistic(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def _to_array(landmark_list, n):
    """MediaPipe nokta listesini (n, 3) boyutunda numpy dizisine çevirir.
    Nokta listesi yoksa (el görünmüyorsa) None döner."""
    if landmark_list is None:
        return None
    return np.array([[p.x, p.y, p.z] for p in landmark_list.landmark[:n]],
                    dtype=np.float32)


def features_from_arrays(pose, left_hand, right_hand, aspect=1.0):
    """
    Girdi:
        pose       : (33, 3) dizi veya None
        left_hand  : (21, 3) dizi veya None
        right_hand : (21, 3) dizi veya None
        aspect     : görüntünün yükseklik / genişlik oranı (yatay 16:9 -> 0.5625)
    Çıktı:
        (144,) dizi = 6 gövde noktası + 21 sol el + 21 sağ el, her biri x,y,z

    En-boy düzeltmesi: MediaPipe x'i genişliğe, y'yi yüksekliğe bölerek 0-1
    arasına getirir. Yatay ve dikey kamerada bu "birimler" farklıdır; Kaggle
    (dikey telefon) ile laptop (yatay) arasında dikey hareketler ~3 kat farklı
    görünüyordu. y'yi aspect ile çarpınca iki eksen de "genişlik" birimine geçer.

    Normalizasyon: Tüm noktaları omuzların ortasına göre kaydırıp omuz
    genişliğine bölüyoruz. Böylece kişi kameraya yakın/uzak ya da ekranın
    solunda/sağında dursa da aynı hareket aynı sayıları üretir.
    """
    def fix_aspect(points):
        if points is None:
            return None
        points = points.copy()
        points[:, 1] *= aspect
        return points

    pose, left_hand, right_hand = map(fix_aspect, (pose, left_hand, right_hand))
    if pose is not None:
        center = (pose[L_SHOULDER, :2] + pose[R_SHOULDER, :2]) / 2
        scale = np.linalg.norm(pose[L_SHOULDER, :2] - pose[R_SHOULDER, :2])
        if scale < 1e-6:                 # omuzlar üst üste: bölme hatası olmasın
            scale = _FALLBACK_SCALE
    else:
        center, scale = _FALLBACK_CENTER, _FALLBACK_SCALE

    def norm(points):
        out = points.copy()
        out[:, :2] = (out[:, :2] - center) / scale   # x, y: kaydır ve ölçekle
        out[:, 2] = out[:, 2] / scale                # z: sadece ölçekle
        return out

    parts = []
    # Gövde: sadece seçtiğimiz 6 nokta
    if pose is not None:
        parts.append(norm(pose[POSE_IDS]))
    else:
        parts.append(np.zeros((len(POSE_IDS), 3), dtype=np.float32))
    # Eller: görünmeyen el sıfırlarla doldurulur
    for hand in (left_hand, right_hand):
        if hand is not None:
            parts.append(norm(hand))
        else:
            parts.append(np.zeros((N_HAND, 3), dtype=np.float32))

    vec = np.concatenate(parts).flatten().astype(np.float32)
    assert vec.shape == (FEATURE_DIM,), vec.shape
    return vec


def extract_features(results, aspect):
    """MediaPipe Holistic sonucundan (144,) özellik vektörü üretir.
    aspect: MediaPipe'a verilen görüntünün yükseklik / genişlik oranı."""
    return features_from_arrays(
        _to_array(results.pose_landmarks, 33),
        _to_array(results.left_hand_landmarks, N_HAND),
        _to_array(results.right_hand_landmarks, N_HAND),
        aspect=aspect,
    )


def draw_landmarks(frame, results):
    """Bulunan noktaları ve aralarındaki çizgileri kare üzerine çizer."""
    _drawing.draw_landmarks(frame, results.pose_landmarks,
                            _holistic.POSE_CONNECTIONS)
    _drawing.draw_landmarks(frame, results.left_hand_landmarks,
                            _holistic.HAND_CONNECTIONS)
    _drawing.draw_landmarks(frame, results.right_hand_landmarks,
                            _holistic.HAND_CONNECTIONS) 