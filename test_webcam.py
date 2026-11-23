
from pathlib import Path
import cv2
from ultralytics import YOLO

# =====================================
# 1. MEMUAT MODEL YOLOv8
# =====================================
MODEL_PATH = Path(__file__).resolve().parent / "best.pt"
print("Memuat model YOLOv8 Nano (best.pt)...")

model = YOLO(str(MODEL_PATH))

print("Model berhasil dimuat!")

# =====================================
# 2. MENGHUBUNGKAN WEBCAM WEB-01
# =====================================
CAMERA_INDEX = 0

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("WEB-01 tidak berhasil dibuka!")
    exit()

# Mengatur resolusi kamera
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("WEB-01 berhasil terhubung!")
print("Sistem deteksi kendaraan aktif.")
print("Tekan Q untuk keluar.")

# =====================================
# 3. PROSES DETEKSI KENDARAAN
# =====================================
while True:

    ret, frame = cap.read()

    if not ret:
        print("Gagal mengambil gambar dari webcam!")
        break

    # Deteksi kendaraan kelas car (class 0 pada best.pt)
    results = model.predict(
        source=frame,
        conf=0.25,
        classes=[0],
        verbose=False
    )

    # Menggambar bounding box hasil deteksi
    output = results[0].plot()

    # Menampilkan hasil
    cv2.imshow(
        "Smart Parking - YOLOv8 WEB-01",
        output
    )

    # Tekan Q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =====================================
# 4. MENUTUP WEBCAM
# =====================================
cap.release()
cv2.destroyAllWindows()

print("Program selesai.")
