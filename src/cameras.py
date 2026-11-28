"""
Kamera bulma ve açma (Windows).

OpenCV kameraları sadece numarayla açar (0, 1, 2...), adlarını bilmez.
Bu dosya Windows'a kameraların ADLARINI sorar, numarayla eşleştirir ve
iki farklı Windows kamera sistemini (MSMF ve DirectShow) dener.

    python -m src.cameras          -> tüm kameraları listeler ve test eder

Diğer programlarda:
    --camera 0          numarayla
    --camera iphone     adın bir parçasıyla (büyük/küçük harf fark etmez)
"""
import subprocess
import sys
import time

import cv2

# Windows'un yeni kamera sistemi (Media Foundation) hangi sırayla listeliyorsa
# OpenCV'nin MSMF numaraları da o sırayla gelir.
_PS_LIST = r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
[Windows.Devices.Enumeration.DeviceInformation, Windows.Devices.Enumeration, ContentType = WindowsRuntime] | Out-Null
$op = [Windows.Devices.Enumeration.DeviceInformation]::FindAllAsync([Windows.Devices.Enumeration.DeviceClass]::VideoCapture)
$t = $asTask.MakeGenericMethod([Windows.Devices.Enumeration.DeviceInformationCollection]).Invoke($null, @($op))
$t.Wait()
[Console]::OutputEncoding = [Text.Encoding]::UTF8
foreach ($d in $t.Result) { $d.Name }
"""


def camera_names():
    """Windows'un gördüğü kamera adları, MSMF numara sırasıyla."""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", _PS_LIST],
                             capture_output=True, timeout=20)
        return [l.strip() for l in out.stdout.decode("utf-8", "replace").splitlines()
                if l.strip()]
    except Exception:
        return []


def _has_image(cap, tries=20):
    """Gerçek görüntü geliyor mu? (Bazı kameralar açılır ama siyah verir.)"""
    for _ in range(tries):
        ok, frame = cap.read()
        if ok and frame is not None and frame.mean() > 3:
            return True
        time.sleep(0.05)
    return False


def _try_open(index, apis=(cv2.CAP_MSMF, cv2.CAP_DSHOW), width=1280, height=720):
    """Kamerayı açar ve gerçek görüntü veriyorsa döner; yoksa None."""
    for api in apis:
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # eski kareler birikmesin: daha az gecikme
        if _has_image(cap):
            return cap
        cap.release()
    return None


def list_cameras():
    """[(numara, ad, görüntü_var_mı), ...]"""
    out = []
    for i, name in enumerate(camera_names()):
        cap = _try_open(i, apis=(cv2.CAP_MSMF,))
        out.append((i, name, cap is not None))
        if cap is not None:
            cap.release()
    return out


def _label(index):
    names = camera_names()
    return names[index] if index < len(names) else f"Kamera {index}"


def _menu():
    """Konsolda kameraları listeler, kullanıcıya seçtirir. Seçilen numarayı döner."""
    cams = list_cameras()
    if not cams:
        return 0
    working = [i for i, _, ok in cams if ok]
    if len(cams) == 1 or not sys.stdin.isatty():
        return working[0] if working else 0
    print("\nKameralar:")
    for i, name, ok in cams:
        print(f"  [{i}] {name:<45} {'görüntü VAR' if ok else 'görüntü yok'}")
    default = working[0] if working else 0
    while True:
        try:
            choice = input(f"Kamera numarası (Enter = {default}): ").strip()
        except EOFError:                 # klavye yok (arka planda çalışıyor): varsayılan
            print(default)
            return default
        if not choice:
            return default
        if choice.isdigit() and int(choice) < len(cams):
            if not cams[int(choice)][2]:
                print("  Bu kameradan şu an görüntü gelmiyor. Yine de denenecek.")
            return int(choice)
        print("  Listeden bir numara yaz.")


def open_camera(camera=None):
    """camera:
         None / 'sec'  -> birden fazla kamera varsa menüden seçtirir
         '0', '1'...   -> numarayla
         'iphone'...   -> adın bir parçasıyla (büyük/küçük harf fark etmez)
    Dönüş: (cv2.VideoCapture, numara, ad). Görüntü yoksa SystemExit."""
    camera = None if camera in (None, "", "sec") else str(camera)
    if camera is None:
        index = _menu()
    elif camera.isdigit():
        index = int(camera)
    else:
        names = camera_names()
        hits = [i for i, n in enumerate(names) if camera.lower() in n.lower()]
        if not hits:
            raise SystemExit(f"'{camera}' adında kamera yok. Görünen kameralar: "
                             f"{names or 'hiç'}\nListe için:  python -m src.cameras")
        index = hits[0]

    cap = _try_open(index)
    label = _label(index)
    if cap is None:
        raise SystemExit(f"{label} açıldı ama görüntü gelmiyor. Kamera başka bir programda "
                         "kullanılıyor olabilir ya da telefon görüntü göndermiyor "
                         "(Camo'da telefon görüntüsü seçili mi?).")
    print(f"Kamera açıldı: [{index}] {label}")
    return cap, index, label


def next_camera(current):
    """Sıradaki GÖRÜNTÜ VEREN kameraya geçer (demo içinde K tuşu).
    Dönüş: (cap, numara, ad) ya da başka çalışan kamera yoksa None."""
    n = max(len(camera_names()), 1)
    for step in range(1, n + 1):
        index = (current + step) % n
        if index == current:
            break
        cap = _try_open(index)
        if cap is not None:
            return cap, index, _label(index)
    return None


class LatestFrame:
    """Kamerayı ayrı bir iş parçacığında (thread) sürekli okur, her zaman EN SON
    kareyi verir. Neden? İşleme (MediaPipe) kamera hızının gerisinde kalırsa
    kareler kuyrukta birikir ve görüntü saniyelerce geriden gelir (gecikme).
    Bu sınıf eski kareleri atar: ekrandaki hareket hep 'şimdi'yi gösterir.

    Kullanım cv2.VideoCapture ile aynı:  ok, frame = cam.read() ... cam.release()
    """
    def __init__(self, cap):
        import threading
        self.cap = cap
        self._frame, self._seq, self._read_seq = None, 0, 0
        self._cond = threading.Condition()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._cond:
                self._frame, self._seq = frame, self._seq + 1
                self._cond.notify_all()

    def read(self, timeout=2.0):
        """Bir önceki okumadan sonra gelen yeni kareyi bekler ve döner."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._read_seq, timeout):
                return False, None
            self._read_seq = self._seq
            return True, self._frame.copy()

    def release(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


def main():
    cams = list_cameras()
    print("Windows'un gördüğü kameralar:")
    for i, name, ok in cams:
        print(f"  [{i}] {name:<45} {'görüntü VAR' if ok else 'görüntü yok'}")
    if not cams:
        print("  (hiç)")
    print("\nKullanım:  python -m src.app            (birden fazla kamera varsa sorar)"
          "\n           python -m src.app --camera camo")


if __name__ == "__main__":
    main()
