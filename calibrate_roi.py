"""Alat kalibrasi ROI 4-sudut (homografi perspektif) untuk prototipe Smart Parking."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from roi_utils import (
    BLOCKS,
    ROI_CONFIG_PATH,
    SLOT_NAMES,
    auto_detect_board_corners,
    denormalize_polygon,
    generate_rois_from_outer_corners,
    get_profile_for_resolution,
    load_roi_config,
    order_quad_points,
    project_quad_to_4_slots,
    save_roi_config,
)

WINDOW_NAME = "Kalibrasi ROI 4-Sudut - Smart Parking"

MODE_LABELS = {
    "outer": ("0: KOTAK LUAR (Area Pemantauan + 16 Slot)", None),
    "top_left": ("1: BLOK KIRI-ATAS (A1 - A4)", "top_left"),
    "bottom_left": ("2: BLOK KIRI-BAWAH (A5 - A8)", "bottom_left"),
    "top_right": ("3: BLOK KANAN-ATAS (B1 - B4)", "top_right"),
    "bottom_right": ("4: BLOK KANAN-BAWAH (B5 - B8)", "bottom_right"),
}


def _draw_calibration_preview(
    frame: np.ndarray,
    config: dict,
    pending_points: list[list[float]],
    active_mode: str,
    frozen: bool,
    status_note: str,
) -> np.ndarray:
    """Menggambar preview ROI yang aktif beserta titik klik dan panduan tombol."""
    h, w = frame.shape[:2]
    vis = frame.copy()

    # Gambar ROI area pemantauan (kuning-cyan) dan seluruh 16 slot (hijau).
    area_pts = denormalize_polygon(config["monitoring_area"], w, h).astype(np.int32)
    cv2.polylines(vis, [area_pts.reshape((-1, 1, 2))], True, (255, 200, 0), 2)

    for name in SLOT_NAMES:
        pts = denormalize_polygon(config["slots"][name], w, h).astype(np.int32)
        cv2.polylines(vis, [pts.reshape((-1, 1, 2))], True, (0, 220, 120), 2)
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        cv2.putText(
            vis,
            name,
            (cx - 12, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Gambar titik-titik klik yang sedang dikumpulkan.
    for idx, (nx, ny) in enumerate(pending_points):
        px, py = int(nx * w), int(ny * h)
        cv2.circle(vis, (px, py), 7, (0, 0, 255), -1)
        cv2.circle(vis, (px, py), 9, (255, 255, 255), 2)
        cv2.putText(
            vis,
            f"P{idx + 1}",
            (px + 10, py - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Panel instruksi di pojok kiri atas.
    cv2.rectangle(vis, (10, 10), (min(w - 10, 790), 132), (18, 22, 30), -1)
    mode_title = MODE_LABELS[active_mode][0]
    freeze_txt = "FROZEN" if frozen else "LIVE"
    lines = [
        f"Mode: {mode_title} | Klik: {len(pending_points)}/4 | Frame: {freeze_txt}",
        "A: Auto-Deteksi | 0: Klik 4 Sudut Luar | 1-4: Klik Ulang Blok",
        "F: Freeze | Klik Kanan/R: Ulang Titik | S/Enter: SIMPAN | Q/Esc: Batal",
        status_note,
    ]
    for i, text in enumerate(lines):
        color = (120, 255, 160) if i == 3 else (240, 244, 248)
        cv2.putText(
            vis,
            text,
            (20, 36 + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1 if i > 0 else 2,
            cv2.LINE_AA,
        )
    return vis


def _open_calibration_camera(
    camera_index: int, width: int, height: int
) -> tuple[cv2.VideoCapture | None, np.ndarray | None]:
    """Membuka kamera kalibrasi dengan fallback backend + frame warm-up."""
    backends = (
        [cv2.CAP_DSHOW, cv2.CAP_ANY]
        if sys.platform.startswith("win")
        else [cv2.CAP_ANY]
    )
    for attempt in range(2):
        for backend in backends:
            cap = cv2.VideoCapture(int(camera_index), backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(15):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    return cap, frame
                time.sleep(0.03)
            cap.release()
        if attempt == 0:
            time.sleep(0.35)
    return None, None


def run_calibration(
    camera_index: int = 1,
    image_path: str | None = None,
    width: int = 1280,
    height: int = 720,
) -> bool:
    """Menjalankan window kalibrasi interaktif OpenCV. Return True jika disimpan."""
    raw_cfg = load_roi_config(ROI_CONFIG_PATH)
    config, _ = get_profile_for_resolution(raw_cfg, width, height)
    pending_points: list[list[float]] = []
    active_mode = "outer"
    frozen = False
    saved = False
    status_note = "Siap kalibrasi: klik 4 sudut kotak batas luar area parkir."

    cap = None
    current_frame = None
    if image_path:
        static_frame = cv2.imread(image_path)
        if static_frame is None:
            print(f"Gagal membaca gambar: {image_path}")
            return False
        current_frame = static_frame.copy()
    else:
        cap, current_frame = _open_calibration_camera(camera_index, width, height)
        if cap is None or current_frame is None:
            print(
                f"Kamera (index {camera_index}) tidak berhasil dibuka. "
                "Pastikan kamera tidak sedang dipakai tab browser/aplikasi lain."
            )
            return False

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal config, pending_points, status_note
        if current_frame is None:
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            if pending_points:
                pending_points.pop()
                status_note = f"Titik terakhir dihapus ({len(pending_points)}/4). Lanjutkan klik."
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        fh, fw = current_frame.shape[:2]
        nx = float(np.clip(x / max(1, fw), 0.0, 1.0))
        ny = float(np.clip(y / max(1, fh), 0.0, 1.0))

        # Jika sebelumnya sudah 4/4 lalu user klik lagi, mulai ulang pilihan 4 sudut dari P1
        if len(pending_points) >= 4:
            pending_points = []

        # Cegah double-click tak sengaja di titik yang sama persis
        if pending_points:
            px_prev, py_prev = pending_points[-1]
            if float(np.hypot(nx - px_prev, ny - py_prev)) < 0.008:
                return

        pending_points.append([nx, ny])

        if len(pending_points) == 4:
            try:
                if active_mode == "outer":
                    config = generate_rois_from_outer_corners(
                        pending_points, config.get("board_layout")
                    )
                    status_note = "4/4 SELESAI! Cek garis hijau lalu tekan [S] untuk SIMPAN (atau klik lagi / R untuk ulang)."
                else:
                    block_key = MODE_LABELS[active_mode][1]
                    assert block_key is not None
                    updated_slots = project_quad_to_4_slots(pending_points, BLOCKS[block_key])
                    config["slots"].update(updated_slots)
                    config["calibrated"] = True
                    status_note = f"Blok {block_key} diperbarui (4/4)! Tekan [S] untuk SIMPAN atau pilih mode lain."
            except cv2.error:
                pending_points = []
                status_note = "Posisi 4 titik tidak membentuk segiempat valid — silakan klik ulang."
        else:
            status_note = f"Titik P{len(pending_points)}/4 tercatat. Lanjut klik sudut berikutnya."

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    try:
        while True:
            if cap is not None and not frozen:
                ret, frame = cap.read()
                if ret:
                    current_frame = frame

            if current_frame is None:
                break

            preview = _draw_calibration_preview(
                current_frame, config, pending_points, active_mode, frozen, status_note
            )
            cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(20) & 0xFF
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                pass
            if key in (ord("q"), ord("Q"), 27):  # Q atau Esc
                break
            if key in (ord("s"), ord("S"), 13):  # S atau Enter
                fh, fw = current_frame.shape[:2]
                config["calibrated"] = True
                config["outer_corners"] = [
                    [round(float(x), 5), round(float(y), 5)]
                    for x, y in order_quad_points(config["monitoring_area"])
                ]
                save_roi_config(config, ROI_CONFIG_PATH, frame_size=(fw, fh))
                saved = True
                print(f"ROI ({fw}x{fh}) disimpan ke: {ROI_CONFIG_PATH}")
                break
            if key in (ord("f"), ord("F")):
                frozen = not frozen
                status_note = "Frame dibekukan (FROZEN)." if frozen else "Frame aktif (LIVE)."
            elif key in (ord("a"), ord("A")):
                detected = auto_detect_board_corners(
                    current_frame, config.get("board_layout")
                )
                if detected is not None:
                    config = generate_rois_from_outer_corners(detected, config.get("board_layout"))
                    pending_points = []
                    status_note = "Auto-deteksi berhasil! Cek garis hijau lalu tekan S untuk simpan."
                else:
                    status_note = "Auto-deteksi tidak menemukan kotak jelas. Silakan klik 4 sudut manual."
            elif key in (ord("r"), ord("R")):
                pending_points = []
                status_note = "Klik diulang. Silakan klik 4 sudut kembali."
            elif key == ord("0"):
                active_mode = "outer"
                pending_points = []
                status_note = "Mode Kotak Luar: klik 4 sudut batas area pemantauan."
            elif key == ord("1"):
                active_mode = "top_left"
                pending_points = []
                status_note = "Mode Blok 1 (A1-A4): klik 4 sudut blok kiri-atas."
            elif key == ord("2"):
                active_mode = "bottom_left"
                pending_points = []
                status_note = "Mode Blok 2 (A5-A8): klik 4 sudut blok kiri-bawah."
            elif key == ord("3"):
                active_mode = "top_right"
                pending_points = []
                status_note = "Mode Blok 3 (B1-B4): klik 4 sudut blok kanan-atas."
            elif key == ord("4"):
                active_mode = "bottom_right"
                pending_points = []
                status_note = "Mode Blok 4 (B5-B8): klik 4 sudut blok kanan-bawah."
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    if not saved:
        print("Kalibrasi dibatalkan (perubahan tidak disimpan).")
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Kalibrasi ROI 4-Sudut Smart Parking")
    parser.add_argument("--camera", type=int, default=1, help="Index webcam OpenCV (default: 1)")
    parser.add_argument("--image", type=str, default=None, help="Opsional path gambar untuk kalibrasi offline")
    parser.add_argument("--width", type=int, default=1280, help="Lebar resolusi kamera")
    parser.add_argument("--height", type=int, default=720, help="Tinggi resolusi kamera")
    args = parser.parse_args()

    ok = run_calibration(
        camera_index=args.camera,
        image_path=args.image,
        width=args.width,
        height=args.height,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
