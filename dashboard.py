"""Dashboard Streamlit Live Monitoring Smart Parking Open-Space (YOLOv8 + ROI Poligon)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

from roi_utils import (
    BLOCKS,
    DEFAULT_BOARD_LAYOUT,
    DEFAULT_OUTER_CORNERS,
    ROI_CONFIG_PATH,
    SLOT_NAMES,
    ParkingTemporalSmoother,
    auto_detect_board_corners,
    convert_corners_between_aspects,
    draw_parking_overlay,
    evaluate_parking_frame,
    extract_yolo_boxes,
    generate_rois_from_outer_corners,
    get_profile_for_resolution,
    load_roi_config,
    merge_yolo_boxes_nms,
    prepare_roi_geometry,
    save_roi_config,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
CALIBRATE_SCRIPT = BASE_DIR / "calibrate_roi.py"


def _compact_html(raw_html: str) -> str:
    """Menghapus indentasi awal agar Streamlit markdown tidak merender HTML sebagai blok kode."""
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


# ==========================================
# 1. KONFIGURASI HALAMAN & RESOURCE
# ==========================================

st.set_page_config(
    page_title="Smart Parking Monitoring",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model() -> YOLO:
    return YOLO(str(MODEL_PATH))


@st.cache_resource
def _get_camera_holder() -> dict[str, Any]:
    return {"cap": None}


def release_held_camera() -> None:
    """Melepas handle webcam sebelumnya agar tidak bentrok saat rerun Streamlit."""
    holder = _get_camera_holder()
    old_cap = holder.get("cap")
    if old_cap is not None:
        try:
            old_cap.release()
        except Exception:
            pass
        holder["cap"] = None
        time.sleep(0.1)


def _is_cloud_headless() -> bool:
    """Mendeteksi lingkungan server Linux cloud tanpa perangkat kamera fisik."""
    if sys.platform.startswith("linux"):
        return not any(Path("/dev").glob("video*"))
    return False


CAMERA_SOURCES: dict[str, dict[str, Any]] = {
    "Webcam Eksternal": {"type": "opencv", "index": 1},
    "Kamera Bawaan Laptop": {"type": "opencv", "index": 0},
    "Kamera Handphone / Virtual": {"type": "opencv", "index": 2},
    "Kamera Browser / HP (Online)": {"type": "browser_cam", "index": None},
    "Upload Foto / Video": {"type": "upload", "index": None},
}


def open_camera(camera_index: int, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """Membuka perangkat kamera lokal (otomatis DirectShow di Windows + fallback umum)."""
    release_held_camera()
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(int(camera_index), backend)
    if not cap.isOpened() and backend != cv2.CAP_ANY:
        cap.release()
        cap = cv2.VideoCapture(int(camera_index), cv2.CAP_ANY)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        _get_camera_holder()["cap"] = cap
    return cap


def _safe_save_roi_config(
    config: dict[str, Any],
    frame_size: tuple[int, int],
) -> dict[str, Any]:
    """Menyimpan konfigurasi ROI ke disk secara aman meski storage cloud terbatas."""
    try:
        return save_roi_config(config, ROI_CONFIG_PATH, frame_size=frame_size)
    except OSError:
        saved = dict(config)
        saved["frame_size"] = [int(frame_size[0]), int(frame_size[1])]
        return saved


def _detect_frame_boxes(
    frame: np.ndarray,
    prepared_roi: dict[str, Any],
    conf_threshold: float,
    scan_block_zoom: bool,
    block_key: str | None = None,
    scan_all_blocks: bool = False,
) -> tuple[Any, list[tuple[float, float, float, float, float]]]:
    """Menjalankan inferensi penuh dan opsional pemindaian zoom blok ROI."""
    results = model.predict(
        source=frame,
        conf=conf_threshold,
        classes=[0],
        verbose=False,
    )
    all_boxes = extract_yolo_boxes(results)

    keys_to_scan: list[str] = []
    if scan_block_zoom:
        if scan_all_blocks:
            keys_to_scan = list(BLOCKS.keys())
        elif block_key is not None:
            keys_to_scan = [block_key]

    for b_key in keys_to_scan:
        crop_info = prepared_roi.get("block_crops", {}).get(b_key)
        if crop_info is None:
            continue
        cx1, cy1, cx2, cy2 = crop_info["crop_xyxy"]
        crop_img = frame[cy1:cy2, cx1:cx2]
        if crop_img.size <= 0:
            continue
        crop_res = model.predict(
            source=crop_img,
            conf=conf_threshold,
            classes=[0],
            imgsz=640,
            verbose=False,
        )
        all_boxes.extend(
            extract_yolo_boxes(
                crop_res,
                offset_xy=(cx1, cy1),
                valid_xyxy=crop_info["valid_xyxy"],
                max_wh=crop_info["max_wh"],
            )
        )

    return results, merge_yolo_boxes_nms(all_boxes, iou_threshold=0.45)


def _auto_calibrate_single_frame(
    frame: np.ndarray,
    roi_cfg: dict[str, Any],
    fw: int,
    fh: int,
    allow_auto: bool,
) -> dict[str, Any]:
    """Menyesuaikan ROI untuk satu gambar (browser/upload) bila diperlukan."""
    if allow_auto:
        detected = auto_detect_board_corners(frame, roi_cfg.get("board_layout"))
        if detected is not None:
            new_cfg = generate_rois_from_outer_corners(detected, roi_cfg.get("board_layout"))
            saved_cfg = _safe_save_roi_config(new_cfg, frame_size=(fw, fh))
            st.session_state.roi_config = saved_cfg
            st.session_state.pending_auto_detect = False
            return new_cfg

    if roi_cfg.get("calibrated") and roi_cfg.get("frame_size") and list(roi_cfg["frame_size"]) != [fw, fh]:
        converted = convert_corners_between_aspects(
            roi_cfg["outer_corners"], roi_cfg["frame_size"], (fw, fh)
        )
        return generate_rois_from_outer_corners(converted, roi_cfg.get("board_layout"))

    return roi_cfg


if not MODEL_PATH.exists():
    st.error(f"Model `best.pt` tidak ditemukan di: {MODEL_PATH}")
    st.stop()

model = load_model()


# ==========================================
# 2. CSS CUSTOM (DENAH HORIZONTAL SEPERTI KARTON)
# ==========================================

st.markdown(
    _compact_html("""
<style>
    header[data-testid="stHeader"] {
        background-color: transparent;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.16);
    }

    .brand {
        font-size: 22px;
        font-weight: 800;
        color: #10b981;
        padding: 6px 0 14px 0;
        letter-spacing: -0.3px;
    }

    .main-title {
        font-size: 28px;
        font-weight: 800;
        color: var(--text-color);
        margin-bottom: 4px;
        letter-spacing: -0.4px;
    }

    .sub-title {
        font-size: 13.5px;
        color: var(--text-color);
        opacity: 0.68;
        margin-bottom: 20px;
    }

    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 20px;
    }

    .metric-card {
        background: var(--secondary-background-color);
        padding: 18px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.18);
        min-height: 112px;
    }

    .metric-label {
        color: var(--text-color);
        opacity: 0.68;
        font-size: 13px;
        margin-bottom: 8px;
    }

    .metric-value {
        color: var(--text-color);
        font-size: 29px;
        font-weight: 800;
        line-height: 1.1;
    }

    .metric-icon {
        font-size: 20px;
        margin-bottom: 5px;
    }

    .panel-title {
        font-size: 17px;
        font-weight: 750;
        color: var(--text-color);
        margin-bottom: 4px;
    }

    .panel-subtitle {
        color: var(--text-color);
        opacity: 0.68;
        font-size: 12.5px;
        margin-bottom: 14px;
    }

    .legend {
        display: flex;
        gap: 18px;
        flex-wrap: wrap;
        font-size: 12px;
        color: var(--text-color);
        opacity: 0.8;
        margin-bottom: 14px;
    }

    .legend-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 3px;
        margin-right: 5px;
    }

    .parking-area {
        background: #131a26;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.25);
        margin-bottom: 18px;
    }

    .parking-layout {
        display: grid;
        grid-template-columns: minmax(0, 1fr) 52px minmax(0, 1fr);
        grid-template-rows: auto 50px auto;
        gap: 10px;
        align-items: stretch;
    }

    .slot-bank {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 8px;
        min-width: 0;
    }

    .slot-bank.top-left { grid-column: 1; grid-row: 1; }
    .slot-bank.top-right { grid-column: 3; grid-row: 1; }
    .slot-bank.bottom-left { grid-column: 1; grid-row: 3; }
    .slot-bank.bottom-right { grid-column: 3; grid-row: 3; }

    .parking-slot {
        min-height: 112px;
        border: 1.5px solid rgba(148, 163, 184, 0.25);
        border-radius: 8px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        gap: 4px;
        padding: 8px 4px;
        text-align: center;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }

    .parking-slot.empty {
        background: rgba(16, 185, 129, 0.14);
        color: #34d399;
        border-color: rgba(52, 211, 153, 0.48);
    }

    .parking-slot.occupied {
        background: rgba(239, 68, 68, 0.16);
        color: #fca5a5;
        border-color: rgba(248, 113, 113, 0.50);
    }

    .car-icon {
        font-size: 26px;
        line-height: 1.1;
    }

    .slot-name {
        font-size: 13px;
        font-weight: 800;
    }

    .slot-status {
        font-size: 11px;
        font-weight: 600;
    }

    .vertical-lane {
        grid-column: 2;
        grid-row: 1 / 4;
        background: #232c3d;
        border-left: 2.5px dashed #eab308;
        border-right: 2.5px dashed #eab308;
        border-radius: 4px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        align-items: center;
        padding: 36px 0;
        color: #cbd5e1;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        z-index: 1;
    }

    .vertical-lane span {
        writing-mode: vertical-rl;
        text-orientation: mixed;
    }

    .horizontal-lane {
        grid-column: 1 / 4;
        grid-row: 2;
        background: #232c3d;
        border-top: 2.5px dashed #eab308;
        border-bottom: 2.5px dashed #eab308;
        border-radius: 4px;
        display: flex;
        justify-content: center;
        align-items: center;
        color: #cbd5e1;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        z-index: 2;
    }

    .summary-grid {
        display: grid;
        grid-template-columns: 1.25fr 1fr;
        gap: 16px;
        margin-bottom: 14px;
    }

    .summary-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 18px 20px;
        color: var(--text-color);
    }

    .summary-title {
        font-size: 16px;
        font-weight: 700;
        color: var(--text-color);
        margin-bottom: 10px;
    }

    .progress-track {
        width: 100%;
        height: 11px;
        background: rgba(148, 163, 184, 0.22);
        border-radius: 999px;
        overflow: hidden;
        margin-bottom: 10px;
    }

    .progress-fill {
        height: 100%;
        background: linear-gradient(90deg, #059669, #10b981);
        border-radius: 999px;
    }

    .outside-value {
        font-size: 36px;
        font-weight: 800;
        color: var(--text-color);
        line-height: 1.1;
        margin-bottom: 6px;
    }

    .outside-value.warning {
        color: #fbbf24;
    }

    .summary-note {
        color: var(--text-color);
        opacity: 0.72;
        font-size: 12.5px;
        margin-top: 4px;
    }

    .status-pill {
        display: inline-block;
        background: rgba(16, 185, 129, 0.16);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.35);
        border-radius: 20px;
        padding: 5px 11px;
        font-size: 11px;
        font-weight: 700;
    }

    .status-pill.standby {
        background: rgba(148, 163, 184, 0.14);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.25);
    }

    .footer-note {
        color: var(--text-color);
        opacity: 0.55;
        font-size: 11px;
        text-align: center;
        padding: 20px 0;
    }

    @media (max-width: 768px) {
        .metrics-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }

        .summary-grid {
            grid-template-columns: 1fr;
        }

        .parking-area {
            padding: 8px;
        }

        .parking-layout {
            grid-template-columns: minmax(0, 1fr) 28px minmax(0, 1fr);
            grid-template-rows: auto 34px auto;
            gap: 6px;
        }

        .slot-bank {
            gap: 4px;
        }

        .parking-slot {
            min-height: 76px;
            padding: 4px 2px;
        }

        .car-icon { font-size: 18px; }
        .slot-name { font-size: 10px; }
        .slot-status { font-size: 8.5px; }
        .vertical-lane { font-size: 8px; letter-spacing: 0.5px; padding: 20px 0; }
        .horizontal-lane { font-size: 9px; letter-spacing: 1px; }
    }
</style>
"""),
    unsafe_allow_html=True,
)


# ==========================================
# 3. STATE INISIALISASI
# ==========================================

def _make_empty_eval_state() -> dict[str, Any]:
    return {
        "slot_statuses": {
            name: {"name": name, "status": "empty", "overlap": 0.0}
            for name in SLOT_NAMES
        },
        "total_slots": len(SLOT_NAMES),
        "occupied_count": 0,
        "empty_count": len(SLOT_NAMES),
        "occupancy_rate": 0.0,
        "outside_cars": 0,
        "in_slot_cars": 0,
        "cars_in_area": 0,
    }


if "camera_running" not in st.session_state:
    st.session_state.camera_running = False

if "roi_config" not in st.session_state:
    st.session_state.roi_config = load_roi_config(ROI_CONFIG_PATH)

if "last_eval" not in st.session_state:
    st.session_state.last_eval = _make_empty_eval_state()

if "calib_snapshot" not in st.session_state:
    st.session_state.calib_snapshot = None

if "auto_detect_on_start" not in st.session_state:
    st.session_state.auto_detect_on_start = not bool(
        st.session_state.roi_config.get("calibrated", False)
    )

if "calib_feedback" not in st.session_state:
    st.session_state.calib_feedback = None

if "temporal_smoother" not in st.session_state:
    st.session_state.temporal_smoother = ParkingTemporalSmoother()

if "smoother_stream_key" not in st.session_state:
    st.session_state.smoother_stream_key = None

if "last_source_label" not in st.session_state:
    st.session_state.last_source_label = None


# ==========================================
# 4. SIDEBAR KONFIGURASI
# ==========================================

IS_CLOUD_HEADLESS = _is_cloud_headless()

with st.sidebar:
    st.markdown('<div class="brand">🚗 Smart Parking</div>', unsafe_allow_html=True)

    source_options = list(CAMERA_SOURCES.keys())
    default_source_idx = 3 if IS_CLOUD_HEADLESS else 0
    cam_source_label = st.selectbox(
        "Sumber Kamera",
        options=source_options,
        index=default_source_idx,
        help="Pilih kamera yang digunakan: Webcam Eksternal, Kamera Bawaan Laptop, Kamera HP/Browser Online, atau Upload Foto/Video.",
    )
    if st.session_state.last_source_label != cam_source_label:
        if st.session_state.camera_running:
            st.session_state.camera_running = False
            release_held_camera()
        st.session_state.temporal_smoother.reset()
        st.session_state.last_source_label = cam_source_label

    source_info = CAMERA_SOURCES[cam_source_label]
    source_type = source_info["type"]
    camera_index = source_info["index"]

    res_choice_cur = st.session_state.get("cam_resolution_choice", "1280x720 (HD 16:9)")
    cam_width, cam_height = (1280, 720) if res_choice_cur.startswith("1280") else (640, 480)
    stream_key = (cam_source_label, cam_width, cam_height)
    if st.session_state.smoother_stream_key != stream_key:
        st.session_state.temporal_smoother.reset()
        st.session_state.smoother_stream_key = stream_key

    st.divider()

    st.markdown("### AREA PARKIR")
    roi_cfg, has_res_profile = get_profile_for_resolution(
        st.session_state.roi_config, cam_width, cam_height
    )
    if has_res_profile:
        st.success(f"Area parkir siap ({cam_width}x{cam_height})")
    elif st.session_state.roi_config.get("calibrated"):
        st.info("Menyesuaikan ukuran area parkir secara otomatis.")
    else:
        st.warning("Area parkir belum dikalibrasi.")

    if st.session_state.calib_feedback:
        kind, msg = st.session_state.calib_feedback
        if kind == "success":
            st.success(msg)
        else:
            st.warning(msg)
        st.session_state.calib_feedback = None

    if "pending_auto_detect" in st.session_state:
        st.session_state.auto_detect_on_start = st.session_state.pop("pending_auto_detect")

    auto_detect_on_start = st.checkbox(
        "⚡ Auto-Deteksi Area saat Mulai",
        key="auto_detect_on_start",
        help="Otomatis mengenali garis batas kotak parkir tanpa atur manual saat kamera dinyalakan.",
    )

    if st.session_state.camera_running:
        st.info("Pemantauan sedang berjalan — tekan **■ Stop** untuk kalibrasi ulang.")

    if st.button(
        "⚡ Auto-Deteksi Area (1 Klik)",
        width="stretch",
        type="primary",
        disabled=st.session_state.camera_running,
        help="Deteksi otomatis batas luar papan parkir beserta ke-16 slotnya.",
    ):
        detected = None
        last_frame = None
        cam_open_failed = False

        if source_type == "opencv" and camera_index is not None and not IS_CLOUD_HEADLESS:
            snap_cap = open_camera(camera_index, cam_width, cam_height)
            if snap_cap.isOpened():
                for _ in range(5):
                    ok, frm = snap_cap.read()
                    if ok:
                        last_frame = frm
                        detected = auto_detect_board_corners(
                            frm, st.session_state.roi_config.get("board_layout")
                        )
                        if detected is not None:
                            break
                release_held_camera()
            else:
                cam_open_failed = True
        elif st.session_state.calib_snapshot is not None:
            last_frame = st.session_state.calib_snapshot
            detected = auto_detect_board_corners(
                last_frame, st.session_state.roi_config.get("board_layout")
            )
        else:
            cam_open_failed = True

        if last_frame is not None:
            st.session_state.calib_snapshot = last_frame

        if cam_open_failed:
            hint = (
                "Ambil foto atau unggah gambar area parkir dulu."
                if source_type != "opencv" or IS_CLOUD_HEADLESS
                else f"Kamera '{cam_source_label}' belum terbaca. Coba pilih sumber kamera lain."
            )
            st.session_state.calib_feedback = ("warning", hint)
        elif detected is not None:
            snap_h, snap_w = last_frame.shape[:2] if last_frame is not None else (cam_height, cam_width)
            new_cfg = generate_rois_from_outer_corners(
                detected, roi_cfg.get("board_layout")
            )
            saved_cfg = _safe_save_roi_config(new_cfg, frame_size=(snap_w, snap_h))
            st.session_state.roi_config = saved_cfg
            st.session_state.pending_auto_detect = False
            st.session_state.calib_feedback = (
                "success",
                "Kalibrasi otomatis area parkir berhasil disimpan.",
            )
        else:
            st.session_state.calib_feedback = (
                "warning",
                "Garis kotak parkir belum terbaca jelas. Pastikan pencahayaan merata.",
            )
        st.rerun()

    if st.button(
        "🎯 Kalibrasi Manual 4-Klik",
        width="stretch",
        disabled=st.session_state.camera_running or IS_CLOUD_HEADLESS or source_type != "opencv",
        help="Kalibrasi manual di desktop lokal dengan memilih 4 sudut batas terluar area parkir.",
    ):
        release_held_camera()
        with st.spinner("Menunggu kalibrasi 4-klik (tekan S untuk simpan)..."):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CALIBRATE_SCRIPT),
                    "--camera",
                    str(camera_index if camera_index is not None else 1),
                    "--width",
                    str(cam_width),
                    "--height",
                    str(cam_height),
                ],
                check=False,
            )
        st.session_state.roi_config = load_roi_config(ROI_CONFIG_PATH)
        if proc.returncode == 0:
            st.session_state.pending_auto_detect = False
            st.session_state.calib_feedback = (
                "success",
                "Kalibrasi manual 4-klik berhasil disimpan.",
            )
        st.rerun()

    if st.button(
        "🔄 Reset Status Deteksi",
        width="stretch",
        help="Menghapus status sementara agar pembacaan diulang dari nol.",
    ):
        st.session_state.temporal_smoother.reset()
        st.session_state.last_eval = _make_empty_eval_state()
        st.rerun()

    st.divider()

    with st.expander("⚙️ Pengaturan Lanjutan", expanded=False):
        st.selectbox(
            "Resolusi Kamera",
            options=["1280x720 (HD 16:9)", "640x480 (Cepat 4:3)"],
            index=0,
            key="cam_resolution_choice",
            help="Pilih 640x480 jika ingin pemrosesan video lebih ringan.",
        )
        conf_threshold = st.slider(
            "Confidence Threshold", min_value=0.10, max_value=0.90, value=0.25, step=0.05
        )
        overlap_threshold = st.slider(
            "Overlap Ratio Threshold", min_value=0.10, max_value=0.80, value=0.35, step=0.05
        )
        detect_interval = st.slider(
            "Interval Deteksi (tiap N frame)",
            min_value=1,
            max_value=4,
            value=1,
            step=1,
            help="Naikkan ke 2 atau 3 jika video terasa berat.",
        )
        visual_lock_enabled = st.checkbox(
            "🔒 Kunci Visual Mobil Diam",
            value=True,
            help="Menahan status mobil tetap stabil selama mobil belum berpindah.",
        )
        scan_block_zoom = st.checkbox(
            "🔍 Scan Zoom per Blok",
            value=True,
            help="Memindai blok slot secara bergiliran agar mobil yang parkir berdempetan lebih mudah terbaca.",
        )
        anti_flicker_frames = st.slider(
            "Stabilitas Anti-Kedip (frame)",
            min_value=1,
            max_value=15,
            value=5,
            step=1,
            help="Menentukan toleransi perubahan antar-frame.",
        )
        show_monitoring_roi = st.checkbox("Tampilkan Area Pemantauan", value=True)
        show_overlap_ratio = st.checkbox("Tampilkan Nilai Overlap", value=True)
        if st.button(
            "🔄 Muat Ulang Konfigurasi",
            width="stretch",
            disabled=st.session_state.camera_running,
        ):
            st.session_state.roi_config = load_roi_config(ROI_CONFIG_PATH)
            st.rerun()

    st.divider()

    if st.session_state.camera_running:
        st.markdown(
            '<span class="status-pill">● Live Monitoring</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill standby">● Standby</span>',
            unsafe_allow_html=True,
        )


# ==========================================
# 5. FUNGSI RENDER UI LIVE
# ==========================================

def render_metrics(placeholder: Any, data: dict[str, Any]) -> None:
    cards = [
        ("Total Parking Slots", data["total_slots"], "🅿️"),
        ("Occupied Slots", data["occupied_count"], "🚗"),
        ("Available Slots", data["empty_count"], "🟢"),
        ("Occupancy Rate", f"{data['occupancy_rate']:.1f}%", "📊"),
    ]
    cards_html = "".join(
        f'<div class="metric-card">'
        f'<div class="metric-icon">{icon}</div>'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f"</div>"
        for label, value, icon in cards
    )
    placeholder.markdown(
        f'<div class="metrics-grid">{cards_html}</div>',
        unsafe_allow_html=True,
    )


def _create_slot_html(slot_info: dict[str, Any]) -> str:
    is_occ = slot_info["status"] == "occupied"
    css_class = "occupied" if is_occ else "empty"
    status_text = "Occupied" if is_occ else "Available"
    car_icon = "🚗" if is_occ else "🅿️"
    return (
        f'<div class="parking-slot {css_class}">'
        f'<div class="car-icon">{car_icon}</div>'
        f'<div class="slot-name">{slot_info["name"]}</div>'
        f'<div class="slot-status">{status_text}</div>'
        f"</div>"
    )


def render_floor_plan(placeholder: Any, slot_statuses: dict[str, dict[str, Any]]) -> None:
    left_top = "".join(_create_slot_html(slot_statuses[f"A{i}"]) for i in range(1, 5))
    left_bottom = "".join(_create_slot_html(slot_statuses[f"A{i}"]) for i in range(5, 9))
    right_top = "".join(_create_slot_html(slot_statuses[f"B{i}"]) for i in range(1, 5))
    right_bottom = "".join(_create_slot_html(slot_statuses[f"B{i}"]) for i in range(5, 9))

    html = (
        '<div class="parking-area">'
        '<div class="parking-layout">'
        f'<div class="slot-bank top-left">{left_top}</div>'
        f'<div class="slot-bank top-right">{right_top}</div>'
        '<div class="vertical-lane"><span>LANE</span><span>LANE</span></div>'
        '<div class="horizontal-lane">PARKING LANE</div>'
        f'<div class="slot-bank bottom-left">{left_bottom}</div>'
        f'<div class="slot-bank bottom-right">{right_bottom}</div>'
        "</div>"
        "</div>"
    )
    placeholder.markdown(html, unsafe_allow_html=True)


def render_summary(placeholder: Any, data: dict[str, Any]) -> None:
    occ_pct = float(data["occupancy_rate"])
    occ_count = int(data["occupied_count"])
    total = int(data["total_slots"])
    outside = int(data["outside_cars"])
    in_area = int(data["cars_in_area"])
    in_slot = int(data["in_slot_cars"])
    outside_cls = "outside-value warning" if outside > 0 else "outside-value"

    html = (
        '<div class="summary-grid">'
        '<div class="summary-card">'
        '<div class="summary-title">Parking Occupancy</div>'
        '<div class="progress-track">'
        f'<div class="progress-fill" style="width: {min(100.0, max(0.0, occ_pct)):.1f}%;"></div>'
        "</div>"
        f"<div><strong>{occ_pct:.1f}%</strong> of parking slots are occupied.</div>"
        f'<div class="summary-note">{occ_count} occupied slots out of {total} total slots.</div>'
        "</div>"
        '<div class="summary-card">'
        '<div class="summary-title">Out-of-Slot Vehicles</div>'
        f'<div class="{outside_cls}">{outside}</div>'
        '<div class="summary-note">Kendaraan terdeteksi di dalam area pemantauan tetapi belum masuk slot.</div>'
        f'<div class="summary-note">Total di area parkir: <strong>{in_area}</strong> mobil ({in_slot} di slot, {outside} di luar slot)</div>'
        "</div>"
        "</div>"
    )
    placeholder.markdown(html, unsafe_allow_html=True)


# ==========================================
# 6. HEADER & PLACEHOLDER UTAMA
# ==========================================

st.markdown('<div class="main-title">Parking Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Sistem Pemantauan Ketersediaan Slot Parkir Secara Real-Time</div>',
    unsafe_allow_html=True,
)

metrics_placeholder = st.empty()

st.markdown('<div class="panel-title">Parking Floor Plan</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="panel-subtitle">Denah horizontal kondisi slot parkir secara langsung</div>',
    unsafe_allow_html=True,
)
st.markdown(
    _compact_html("""
<div class="legend">
    <span><span class="legend-dot" style="background:#10b981"></span>Available</span>
    <span><span class="legend-dot" style="background:#ef4444"></span>Occupied</span>
    <span><span class="legend-dot" style="background:#334155"></span>Parking Lane</span>
</div>
"""),
    unsafe_allow_html=True,
)

floor_plan_placeholder = st.empty()
summary_placeholder = st.empty()

# Render kondisi awal / terakhir sebelum kamera aktif.
render_metrics(metrics_placeholder, st.session_state.last_eval)
render_floor_plan(floor_plan_placeholder, st.session_state.last_eval["slot_statuses"])
render_summary(summary_placeholder, st.session_state.last_eval)


# ==========================================
# 7. CAMERA MONITORING (LOKAL & ONLINE)
# ==========================================

def _run_stream_loop(
    cap: cv2.VideoCapture,
    initial_cfg: dict[str, Any],
    initial_has_profile: bool,
    cam_width: int,
    cam_height: int,
    is_video_file: bool = False,
) -> None:
    """Memproses stream OpenCV (kamera lokal maupun file video) dan memperbarui UI."""
    roi_cfg = initial_cfg
    last_ui_signature: tuple[Any, ...] | None = None
    prepared_roi: dict[str, Any] | None = None
    cached_eval: dict[str, Any] | None = None
    smoother = st.session_state.temporal_smoother
    smoother.hold_frames = max(1, int(anti_flicker_frames))
    smoother.visual_lock = bool(visual_lock_enabled)
    block_scan_keys = list(BLOCKS.keys())
    block_scan_idx = 0
    frame_count = 0
    auto_locked = (not auto_detect_on_start) and initial_has_profile
    auto_attempts = 0
    auto_status_text = (
        f"Area aktif ({cam_width}x{cam_height})"
        if initial_has_profile
        else "Menyesuaikan ukuran area..."
    )
    perf_window_start = time.perf_counter()
    perf_window_frames = 0
    infer_ms_acc = 0.0
    infer_runs = 0

    try:
        while st.session_state.camera_running:
            ret, frame = cap.read()
            if not ret:
                if not is_video_file:
                    st.session_state.camera_error = (
                        "Koneksi kamera terputus. Coba periksa kabel atau pilih sumber kamera lain."
                    )
                st.session_state.camera_running = False
                break

            fh, fw = frame.shape[:2]

            if not auto_locked and auto_attempts < 15:
                detected_corners = auto_detect_board_corners(
                    frame, roi_cfg.get("board_layout")
                )
                auto_attempts += 1
                if detected_corners is not None:
                    new_cfg = generate_rois_from_outer_corners(
                        detected_corners, roi_cfg.get("board_layout")
                    )
                    saved_cfg = _safe_save_roi_config(new_cfg, frame_size=(fw, fh))
                    roi_cfg = new_cfg
                    st.session_state.roi_config = saved_cfg
                    st.session_state.pending_auto_detect = False
                    prepared_roi = prepare_roi_geometry(roi_cfg, fw, fh)
                    auto_locked = True
                    auto_status_text = f"Auto-ROI ({fw}x{fh}): Aktif"
                elif auto_attempts >= 15:
                    if (
                        roi_cfg.get("calibrated")
                        and roi_cfg.get("frame_size")
                        and list(roi_cfg["frame_size"]) != [fw, fh]
                    ):
                        converted = convert_corners_between_aspects(
                            roi_cfg["outer_corners"], roi_cfg["frame_size"], (fw, fh)
                        )
                        roi_cfg = generate_rois_from_outer_corners(
                            converted, roi_cfg.get("board_layout")
                        )
                        prepared_roi = prepare_roi_geometry(roi_cfg, fw, fh)
                        auto_status_text = f"ROI menyesuaikan aspek ({fw}x{fh})"
                    else:
                        auto_status_text = "Memakai konfigurasi area tersimpan"

            if prepared_roi is None or prepared_roi["frame_size"] != (fw, fh):
                prepared_roi = prepare_roi_geometry(roi_cfg, fw, fh)

            if cached_eval is None or frame_count % detect_interval == 0:
                t_inf = time.perf_counter()
                b_key = (
                    block_scan_keys[block_scan_idx % len(block_scan_keys)]
                    if (scan_block_zoom and block_scan_keys)
                    else None
                )
                block_scan_idx += 1
                results, merged_boxes = _detect_frame_boxes(
                    frame=frame,
                    prepared_roi=prepared_roi,
                    conf_threshold=conf_threshold,
                    scan_block_zoom=scan_block_zoom,
                    block_key=b_key,
                    scan_all_blocks=False,
                )
                infer_ms_acc += (time.perf_counter() - t_inf) * 1000.0
                infer_runs += 1

                raw_eval = evaluate_parking_frame(
                    results=results,
                    roi_config=roi_cfg,
                    frame_width=fw,
                    frame_height=fh,
                    overlap_threshold=overlap_threshold,
                    prepared_geometry=prepared_roi,
                    premerged_boxes=merged_boxes,
                )
                cached_eval = smoother.update(raw_eval, fw, frame=frame)
                st.session_state.last_eval = cached_eval

            eval_result = cached_eval
            frame_count += 1

            output = draw_parking_overlay(
                frame,
                eval_result,
                show_monitoring_roi=show_monitoring_roi,
                show_overlap_ratio=show_overlap_ratio,
            )
            ok_jpg, jpg_buf = cv2.imencode(
                ".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 75]
            )
            if ok_jpg:
                video_placeholder.image(jpg_buf.tobytes(), width="stretch")

            ui_signature = (
                tuple(
                    eval_result["slot_statuses"][name]["status"]
                    for name in SLOT_NAMES
                ),
                eval_result["outside_cars"],
                eval_result["cars_in_area"],
            )
            if ui_signature != last_ui_signature:
                render_metrics(metrics_placeholder, eval_result)
                render_floor_plan(floor_plan_placeholder, eval_result["slot_statuses"])
                render_summary(summary_placeholder, eval_result)
                last_ui_signature = ui_signature

            perf_window_frames += 1
            now = time.perf_counter()
            elapsed_window = now - perf_window_start
            if elapsed_window >= 0.5:
                avg_fps = perf_window_frames / elapsed_window
                avg_frame_ms = (elapsed_window / perf_window_frames) * 1000.0
                avg_infer_ms = (infer_ms_acc / infer_runs) if infer_runs else 0.0
                perf_placeholder.caption(
                    f"Resolusi: {fw}x{fh} | FPS: {avg_fps:.1f} | "
                    f"Latency: {avg_infer_ms:.1f} ms (Loop: {avg_frame_ms:.1f} ms) | "
                    f"{auto_status_text}"
                )
                perf_window_start = now
                perf_window_frames = 0
                infer_ms_acc = 0.0
                infer_runs = 0
    finally:
        holder = _get_camera_holder()
        if holder.get("cap") is cap:
            cap.release()
            holder["cap"] = None
        else:
            cap.release()


def _evaluate_and_render_single_image(frame: np.ndarray) -> None:
    """Menjalankan deteksi penuh + 4 blok zoom pada satu gambar (kamera browser / upload)."""
    fh, fw = frame.shape[:2]
    st.session_state.calib_snapshot = frame.copy()
    cur_cfg, has_prof = get_profile_for_resolution(st.session_state.roi_config, fw, fh)
    eff_cfg = _auto_calibrate_single_frame(
        frame=frame,
        roi_cfg=cur_cfg,
        fw=fw,
        fh=fh,
        allow_auto=bool(auto_detect_on_start or not has_prof),
    )
    prepared_roi = prepare_roi_geometry(eff_cfg, fw, fh)
    t0 = time.perf_counter()
    results, merged_boxes = _detect_frame_boxes(
        frame=frame,
        prepared_roi=prepared_roi,
        conf_threshold=conf_threshold,
        scan_block_zoom=scan_block_zoom,
        scan_all_blocks=True,
    )
    inf_ms = (time.perf_counter() - t0) * 1000.0
    eval_result = evaluate_parking_frame(
        results=results,
        roi_config=eff_cfg,
        frame_width=fw,
        frame_height=fh,
        overlap_threshold=overlap_threshold,
        prepared_geometry=prepared_roi,
        premerged_boxes=merged_boxes,
    )
    st.session_state.last_eval = eval_result
    render_metrics(metrics_placeholder, eval_result)
    render_floor_plan(floor_plan_placeholder, eval_result["slot_statuses"])
    render_summary(summary_placeholder, eval_result)

    output = draw_parking_overlay(
        frame,
        eval_result,
        show_monitoring_roi=show_monitoring_roi,
        show_overlap_ratio=show_overlap_ratio,
    )
    ok_jpg, jpg_buf = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok_jpg:
        video_placeholder.image(jpg_buf.tobytes(), width="stretch")
    perf_placeholder.caption(f"Resolusi: {fw}x{fh} | Waktu proses: {inf_ms:.1f} ms")


st.markdown("### Camera Monitoring")
if source_type == "opencv":
    st.caption(f"Pantauan kamera langsung melalui {cam_source_label}")
elif source_type == "browser_cam":
    st.caption("Kamera langsung dari browser atau handphone Anda")
else:
    st.caption("Deteksi area parkir menggunakan foto atau rekaman video")

if st.session_state.get("camera_error"):
    st.error(st.session_state.pop("camera_error"))

if source_type == "browser_cam":
    browser_photo = st.camera_input(
        "Arahkan kamera ke area parkir lalu tekan tombol ambil gambar",
        key="browser_cam_input",
    )
    video_placeholder = st.empty()
    perf_placeholder = st.empty()
    if browser_photo is not None:
        raw_bytes = np.frombuffer(browser_photo.getvalue(), dtype=np.uint8)
        decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if decoded is not None:
            _evaluate_and_render_single_image(decoded)
        else:
            st.error("Gagal membaca gambar dari kamera browser.")

elif source_type == "upload":
    uploaded_media = st.file_uploader(
        "Unggah foto (JPG/PNG) atau video (MP4/AVI/MOV)",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
    )
    col_start, col_stop = st.columns(2)
    is_video_upload = (
        uploaded_media is not None
        and Path(uploaded_media.name).suffix.lower() in {".mp4", ".avi", ".mov"}
    )
    if is_video_upload:
        with col_start:
            if st.button(
                "▶ Putar Video",
                width="stretch",
                type="primary",
                disabled=st.session_state.camera_running,
            ):
                st.session_state.temporal_smoother.reset()
                st.session_state.camera_running = True
                st.rerun()
        with col_stop:
            if st.button(
                "■ Stop Video",
                width="stretch",
                disabled=not st.session_state.camera_running,
            ):
                st.session_state.camera_running = False
                st.session_state.temporal_smoother.reset()
                st.rerun()

    video_placeholder = st.empty()
    perf_placeholder = st.empty()

    if uploaded_media is not None:
        ext = Path(uploaded_media.name).suffix.lower()
        if ext in {".jpg", ".jpeg", ".png"}:
            raw_bytes = np.frombuffer(uploaded_media.getvalue(), dtype=np.uint8)
            decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if decoded is not None:
                _evaluate_and_render_single_image(decoded)
            else:
                st.error("Format gambar tidak dapat dibaca.")
        elif st.session_state.camera_running:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_vid:
                tmp_vid.write(uploaded_media.getvalue())
                tmp_path = Path(tmp_vid.name)
            try:
                vid_cap = cv2.VideoCapture(str(tmp_path))
                if vid_cap.isOpened():
                    raw_loaded_cfg = load_roi_config(ROI_CONFIG_PATH)
                    vid_cfg, vid_prof = get_profile_for_resolution(
                        raw_loaded_cfg, cam_width, cam_height
                    )
                    _run_stream_loop(
                        cap=vid_cap,
                        initial_cfg=vid_cfg,
                        initial_has_profile=vid_prof,
                        cam_width=cam_width,
                        cam_height=cam_height,
                        is_video_file=True,
                    )
                else:
                    st.error("File video tidak dapat dibuka.")
                    st.session_state.camera_running = False
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            if not st.session_state.camera_running:
                st.rerun()

else:
    if IS_CLOUD_HEADLESS:
        st.info(
            "Kamera USB/bawaan laptop hanya dapat diakses saat dashboard dijalankan langsung di laptop. "
            "Untuk penggunaan online lewat internet, pilih **Kamera Browser / HP (Online)** atau **Upload Foto / Video** pada menu **Sumber Kamera** di sidebar."
        )

    col_start, col_stop = st.columns(2)
    with col_start:
        if st.button(
            "▶ Start Camera",
            width="stretch",
            type="primary",
            disabled=st.session_state.camera_running or IS_CLOUD_HEADLESS,
        ):
            st.session_state.temporal_smoother.reset()
            st.session_state.camera_running = True
            st.rerun()

    with col_stop:
        if st.button(
            "■ Stop Camera",
            width="stretch",
            disabled=not st.session_state.camera_running,
        ):
            st.session_state.camera_running = False
            st.session_state.temporal_smoother.reset()
            release_held_camera()
            st.rerun()

    video_placeholder = st.empty()
    perf_placeholder = st.empty()

if not st.session_state.camera_running:
    with st.expander("🛠️ Penyesuaian Halus Area Parkir (Opsional)", expanded=False):
        st.caption(
            "Gunakan panel ini hanya jika ingin mengecek preview atau menggeser garis area secara manual."
        )
        if source_type == "opencv" and camera_index is not None and not IS_CLOUD_HEADLESS:
            if st.button("📸 Ambil Snapshot Kamera"):
                snap_cap = open_camera(camera_index, cam_width, cam_height)
                if snap_cap.isOpened():
                    ok, snap_frame = snap_cap.read()
                    release_held_camera()
                    if ok:
                        st.session_state.calib_snapshot = snap_frame
                    else:
                        st.error("Gagal mengambil gambar dari kamera.")
                else:
                    st.error(f"Kamera '{cam_source_label}' belum dapat dibuka.")

        cfg = roi_cfg
        corners = cfg.get("outer_corners", DEFAULT_OUTER_CORNERS)
        if not has_res_profile and cfg.get("calibrated") and cfg.get("frame_size"):
            corners = convert_corners_between_aspects(
                corners, cfg["frame_size"], (cam_width, cam_height)
            )
        layout = cfg.get("board_layout", DEFAULT_BOARD_LAYOUT)

        def _clamp_val(val: float, lo: float, hi: float) -> float:
            return float(max(lo, min(hi, float(val))))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**4 Sudut Kotak Luar (-0.5 – 1.5)**")
            tl_x = st.slider("Kiri-Atas X", -0.5, 1.5, _clamp_val(corners[0][0], -0.5, 1.5), 0.005)
            tl_y = st.slider("Kiri-Atas Y", -0.5, 1.5, _clamp_val(corners[0][1], -0.5, 1.5), 0.005)
            tr_x = st.slider("Kanan-Atas X", -0.5, 1.5, _clamp_val(corners[1][0], -0.5, 1.5), 0.005)
            tr_y = st.slider("Kanan-Atas Y", -0.5, 1.5, _clamp_val(corners[1][1], -0.5, 1.5), 0.005)
            br_x = st.slider("Kanan-Bawah X", -0.5, 1.5, _clamp_val(corners[2][0], -0.5, 1.5), 0.005)
            br_y = st.slider("Kanan-Bawah Y", -0.5, 1.5, _clamp_val(corners[2][1], -0.5, 1.5), 0.005)
            bl_x = st.slider("Kiri-Bawah X", -0.5, 1.5, _clamp_val(corners[3][0], -0.5, 1.5), 0.005)
            bl_y = st.slider("Kiri-Bawah Y", -0.5, 1.5, _clamp_val(corners[3][1], -0.5, 1.5), 0.005)
        with c2:
            st.markdown("**Proporsi Margin Blok di Dalam Kotak Luar**")
            left_m = st.slider("Margin Kiri", 0.0, 0.35, _clamp_val(layout["left_margin"], 0.0, 0.35), 0.01)
            right_m = st.slider("Margin Kanan", 0.0, 0.45, _clamp_val(layout["right_margin"], 0.0, 0.45), 0.01)
            top_m = st.slider("Margin Atas", 0.0, 0.35, _clamp_val(layout["top_margin"], 0.0, 0.35), 0.01)
            bottom_m = st.slider("Margin Bawah", 0.0, 0.35, _clamp_val(layout["bottom_margin"], 0.0, 0.35), 0.01)
            gap_x = st.slider("Lebar Gang Tengah Vertikal", 0.02, 0.30, _clamp_val(layout["gap_x"], 0.02, 0.30), 0.01)
            gap_y = st.slider("Lebar Gang Tengah Horizontal", 0.02, 0.30, _clamp_val(layout["gap_y"], 0.02, 0.30), 0.01)

        preview_corners = [[tl_x, tl_y], [tr_x, tr_y], [br_x, br_y], [bl_x, bl_y]]
        preview_layout = {
            "left_margin": left_m,
            "right_margin": right_m,
            "top_margin": top_m,
            "bottom_margin": bottom_m,
            "gap_x": gap_x,
            "gap_y": gap_y,
        }
        preview_cfg = generate_rois_from_outer_corners(preview_corners, preview_layout)

        if st.session_state.calib_snapshot is not None:
            snap = st.session_state.calib_snapshot
            sh, sw = snap.shape[:2]
            dummy_eval = evaluate_parking_frame(None, preview_cfg, sw, sh, overlap_threshold)
            preview_img = draw_parking_overlay(
                snap, dummy_eval, show_monitoring_roi=True, show_overlap_ratio=False
            )
            st.image(
                cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB),
                caption="Preview Area Parkir pada Snapshot",
                width="stretch",
            )
        else:
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            blank[:] = (22, 28, 38)
            dummy_eval = evaluate_parking_frame(None, preview_cfg, 640, 360, overlap_threshold)
            preview_img = draw_parking_overlay(
                blank, dummy_eval, show_monitoring_roi=True, show_overlap_ratio=False
            )
            st.image(
                cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB),
                caption="Skema Preview Area Parkir",
                width="stretch",
            )

        if st.button("💾 Simpan Pengaturan Area", type="primary"):
            saved_cfg = _safe_save_roi_config(preview_cfg, frame_size=(cam_width, cam_height))
            st.session_state.roi_config = saved_cfg
            st.session_state.pending_auto_detect = False
            st.success("Pengaturan area parkir berhasil disimpan.")
            st.rerun()

if st.session_state.camera_running and source_type == "opencv" and camera_index is not None:
    cap = open_camera(camera_index, cam_width, cam_height)

    if not cap.isOpened():
        st.session_state.camera_error = (
            f"Kamera '{cam_source_label}' tidak dapat diakses. Pastikan perangkat terhubung, "
            "atau pilih sumber kamera lain (mis. Kamera Bawaan Laptop / Kamera Browser / HP Online)."
        )
        st.session_state.camera_running = False
        st.rerun()
    else:
        raw_loaded_cfg = load_roi_config(ROI_CONFIG_PATH)
        roi_cfg, has_res_profile = get_profile_for_resolution(
            raw_loaded_cfg, cam_width, cam_height
        )
        st.session_state.roi_config = raw_loaded_cfg
        _run_stream_loop(
            cap=cap,
            initial_cfg=roi_cfg,
            initial_has_profile=has_res_profile,
            cam_width=cam_width,
            cam_height=cam_height,
            is_video_file=False,
        )
        if not st.session_state.camera_running:
            st.rerun()


# ==========================================
# 8. FOOTER
# ==========================================

st.markdown(
    '<div class="footer-note">Smart Parking Monitoring System</div>',
    unsafe_allow_html=True,
)
