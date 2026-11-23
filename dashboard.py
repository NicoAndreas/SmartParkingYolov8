"""Dashboard Streamlit Live Monitoring Smart Parking Open-Space (YOLOv8 + ROI Poligon)."""

from __future__ import annotations

import subprocess
import sys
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


def open_camera(camera_index: int, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    """Membuka webcam WEB-01 dengan format MJPG agar FPS tetap lancar di DirectShow."""
    release_held_camera()
    cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        _get_camera_holder()["cap"] = cap
    return cap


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
    .stApp {
        background-color: #f4f6f9;
    }

    header[data-testid="stHeader"] {
        background-color: transparent;
    }

    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e5e7eb;
    }

    .brand {
        font-size: 23px;
        font-weight: 800;
        color: #087f5b;
        padding: 10px 0 20px 0;
    }

    .main-title {
        font-size: 27px;
        font-weight: 800;
        color: #202938;
        margin-bottom: 3px;
    }

    .sub-title {
        font-size: 13px;
        color: #7b8494;
        margin-bottom: 18px;
    }

    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 18px;
    }

    .metric-card {
        background: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e8ebef;
        min-height: 112px;
    }

    .metric-label {
        color: #7b8494;
        font-size: 13px;
        margin-bottom: 8px;
    }

    .metric-value {
        color: #202938;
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
        color: #202938;
        margin-bottom: 4px;
    }

    .panel-subtitle {
        color: #8a93a1;
        font-size: 12px;
        margin-bottom: 14px;
    }

    .legend {
        display: flex;
        gap: 18px;
        flex-wrap: wrap;
        font-size: 12px;
        color: #626d7c;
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
        background: #1e293b;
        padding: 16px;
        border-radius: 12px;
        border: 2px solid #cbd5e1;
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
        border: 2px solid #e2e8f0;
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
        background: #d1fae5;
        color: #059669;
        border-color: #6ee7b7;
    }

    .parking-slot.occupied {
        background: #fee2e2;
        color: #dc2626;
        border-color: #fca5a5;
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
        background: #334155;
        border-left: 3px dashed #facc15;
        border-right: 3px dashed #facc15;
        border-radius: 4px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        align-items: center;
        padding: 36px 0;
        color: #e2e8f0;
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
        background: #334155;
        border-top: 3px dashed #facc15;
        border-bottom: 3px dashed #facc15;
        border-radius: 4px;
        display: flex;
        justify-content: center;
        align-items: center;
        color: #e2e8f0;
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
        background: white;
        border: 1px solid #e8ebef;
        border-radius: 12px;
        padding: 18px 20px;
    }

    .summary-title {
        font-size: 16px;
        font-weight: 700;
        color: #202938;
        margin-bottom: 10px;
    }

    .progress-track {
        width: 100%;
        height: 11px;
        background: #e5e7eb;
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
        color: #202938;
        line-height: 1.1;
        margin-bottom: 6px;
    }

    .outside-value.warning {
        color: #d97706;
    }

    .summary-note {
        color: #64748b;
        font-size: 12.5px;
        margin-top: 4px;
    }

    .status-pill {
        display: inline-block;
        background: #d1fae5;
        color: #047857;
        border-radius: 20px;
        padding: 5px 11px;
        font-size: 11px;
        font-weight: 700;
    }

    .status-pill.standby {
        background: #e2e8f0;
        color: #475569;
    }

    .footer-note {
        color: #929baa;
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


# ==========================================
# 4. SIDEBAR KONFIGURASI
# ==========================================

with st.sidebar:
    st.markdown('<div class="brand">🚗 Smart Parking</div>', unsafe_allow_html=True)

    st.markdown("### SYSTEM INFORMATION")
    st.caption("Model: YOLOv8n (`best.pt`, class 0)")
    st.caption("Camera: WEB-01 USB Webcam (Index 1)")
    st.caption("Metode: ROI Poligon + Overlap Ratio")

    camera_index = 1
    res_choice_cur = st.session_state.get("cam_resolution_choice", "1280x720 (HD 16:9)")
    cam_width, cam_height = (1280, 720) if res_choice_cur.startswith("1280") else (640, 480)
    stream_key = (camera_index, cam_width, cam_height)
    if st.session_state.smoother_stream_key != stream_key:
        st.session_state.temporal_smoother.reset()
        st.session_state.smoother_stream_key = stream_key

    st.divider()

    st.markdown("### KALIBRASI AREA PARKIR (ROI)")
    roi_cfg, has_res_profile = get_profile_for_resolution(
        st.session_state.roi_config, cam_width, cam_height
    )
    if has_res_profile:
        st.success(f"ROI Terkalibrasi ({cam_width}x{cam_height})")
    elif st.session_state.roi_config.get("calibrated"):
        st.info(
            f"Profil ROI {cam_width}x{cam_height} belum ada — akan menyesuaikan otomatis saat kamera aktif."
        )
    else:
        st.warning("ROI belum dikalibrasi. Aktifkan Auto-Deteksi atau klik tombol di bawah.")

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
        "⚡ Auto-Deteksi Kotak saat Start Camera",
        key="auto_detect_on_start",
        help="Saat Start Camera ditekan, sistem otomatis mencari kotak batas luar karton dan memasang 16 ROI tanpa geser manual.",
    )

    if st.session_state.camera_running:
        st.info("Kamera sedang aktif — tekan **■ Stop Camera** untuk kalibrasi ulang.")

    if st.button(
        "⚡ Auto-Deteksi ROI (1 Klik)",
        width="stretch",
        type="primary",
        disabled=st.session_state.camera_running,
        help="Ambil 1 gambar webcam lalu pasang otomatis 16 ROI sesuai garis kotak karton.",
    ):
        snap_cap = open_camera(camera_index, cam_width, cam_height)
        if snap_cap.isOpened():
            detected = None
            last_frame = None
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
            if last_frame is not None:
                st.session_state.calib_snapshot = last_frame
            if detected is not None:
                snap_h, snap_w = last_frame.shape[:2] if last_frame is not None else (cam_height, cam_width)
                new_cfg = generate_rois_from_outer_corners(
                    detected, roi_cfg.get("board_layout")
                )
                saved_cfg = save_roi_config(new_cfg, ROI_CONFIG_PATH, frame_size=(snap_w, snap_h))
                st.session_state.roi_config = saved_cfg
                st.session_state.pending_auto_detect = False
                st.session_state.calib_feedback = (
                    "success",
                    f"Auto-deteksi berhasil ({snap_w}x{snap_h})! 16 ROI slot sudah terkunci.",
                )
            else:
                st.session_state.calib_feedback = (
                    "warning",
                    "Garis kotak luar belum terbaca jelas. Coba nyalakan lampu merata atau pakai 'Kalibrasi Manual 4-Klik'.",
                )
        else:
            st.session_state.calib_feedback = (
                "warning",
                f"WEB-01 (index {camera_index}) tidak berhasil dibuka!",
            )
        st.rerun()

    if st.button(
        "🎯 Kalibrasi Manual 4-Klik (OpenCV)",
        width="stretch",
        disabled=st.session_state.camera_running,
        help="Alternatif jika auto-deteksi gagal: cukup klik 4 sudut kotak terluar lalu tekan S.",
    ):
        release_held_camera()
        with st.spinner("Menunggu kalibrasi 4-klik pada jendela OpenCV (tekan S untuk simpan)..."):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CALIBRATE_SCRIPT),
                    "--camera",
                    str(camera_index),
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
                "Kalibrasi manual 4-klik disimpan (Auto-Deteksi saat Start dimatikan agar tidak menimpa).",
            )
        st.rerun()

    if st.button(
        "🔄 Reset Status Deteksi",
        width="stretch",
        help="Menghapus cache deteksi sementara agar pembacaan diulang dari awal.",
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
            help="Jika webcam USB terasa berat di 720p, pilih 640x480 lalu kalibrasi ulang.",
        )
        conf_threshold = st.slider(
            "Confidence Threshold", min_value=0.10, max_value=0.90, value=0.25, step=0.05
        )
        overlap_threshold = st.slider(
            "Overlap Ratio Threshold", min_value=0.10, max_value=0.80, value=0.35, step=0.05
        )
        detect_interval = st.slider(
            "Interval Deteksi YOLO (tiap N frame)",
            min_value=1,
            max_value=4,
            value=1,
            step=1,
            help="Naikkan ke 2 atau 3 jika ingin video kamera lebih mulus di CPU.",
        )
        visual_lock_enabled = st.checkbox(
            "🔒 Kunci Visual Mobil Diam",
            value=True,
            help="Menahan status mobil tetap stabil selama mobil secara visual belum berpindah.",
        )
        scan_block_zoom = st.checkbox(
            "🔍 Scan Zoom per Blok ROI",
            value=True,
            help="Memindai blok slot A1–B8 secara bergiliran pada resolusi fokus 640px agar mobil yang parkir berdempetan tetap terbaca.",
        )
        anti_flicker_frames = st.slider(
            "Stabilitas Anti-Kedip (frame)",
            min_value=1,
            max_value=15,
            value=5,
            step=1,
            help="Menentukan berapa frame perubahan sebelum status dilepas.",
        )
        show_monitoring_roi = st.checkbox("Tampilkan ROI Area Pemantauan", value=True)
        show_overlap_ratio = st.checkbox("Tampilkan Nilai Overlap Ratio", value=True)
        if st.button(
            "🔄 Muat Ulang roi_config.json",
            width="stretch",
            disabled=st.session_state.camera_running,
        ):
            st.session_state.roi_config = load_roi_config(ROI_CONFIG_PATH)
            st.rerun()

    st.divider()

    st.markdown("### STATUS")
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
    '<div class="sub-title">Open-Space Parking Monitoring System (YOLOv8n + Polygon ROI)</div>',
    unsafe_allow_html=True,
)

metrics_placeholder = st.empty()

st.markdown('<div class="panel-title">Parking Floor Plan</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="panel-subtitle">Denah horizontal sesuai susunan blok pada papan prototipe</div>',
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
# 7. CAMERA MONITORING - LIVE OPENCV LOOP
# ==========================================

st.markdown("### Camera Monitoring")
st.caption("Live video feed dari WEB-01 USB Webcam dengan overlay ROI & deteksi kendaraan")

if st.session_state.get("camera_error"):
    st.error(st.session_state.pop("camera_error"))

col_start, col_stop = st.columns(2)

with col_start:
    if st.button(
        "▶ Start Camera",
        width="stretch",
        type="primary",
        disabled=st.session_state.camera_running,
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
    with st.expander("🛠️ Preview & Penyesuaian Halus ROI (Opsional)", expanded=False):
        st.caption(
            "Opsional: Anda tidak perlu menggeser slider ini saat demo jika Auto-Deteksi / 4-Klik sudah pas. "
            "Slider di bawah hanya untuk cek preview atau penyesuaian halus jika diperlukan."
        )
        if st.button("📸 Ambil Snapshot Webcam WEB-01"):
            snap_cap = open_camera(camera_index, cam_width, cam_height)
            if snap_cap.isOpened():
                ok, snap_frame = snap_cap.read()
                release_held_camera()
                if ok:
                    st.session_state.calib_snapshot = snap_frame
                else:
                    st.error("Gagal mengambil snapshot dari webcam.")
            else:
                st.error(f"WEB-01 (index {camera_index}) tidak berhasil dibuka!")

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
                caption="Preview ROI pada Snapshot WEB-01",
                width="stretch",
            )
        else:
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            blank[:] = (30, 35, 44)
            dummy_eval = evaluate_parking_frame(None, preview_cfg, 640, 360, overlap_threshold)
            preview_img = draw_parking_overlay(
                blank, dummy_eval, show_monitoring_roi=True, show_overlap_ratio=False
            )
            st.image(
                cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB),
                caption="Skema Preview ROI (klik 'Ambil Snapshot Webcam' untuk melihat di gambar asli)",
                width="stretch",
            )

        if st.button("💾 Simpan Konfigurasi ROI", type="primary"):
            saved_cfg = save_roi_config(
                preview_cfg, ROI_CONFIG_PATH, frame_size=(cam_width, cam_height)
            )
            st.session_state.roi_config = saved_cfg
            st.session_state.pending_auto_detect = False
            st.success(f"Konfigurasi ROI ({cam_width}x{cam_height}) berhasil disimpan!")
            st.rerun()

if st.session_state.camera_running:
    cap = open_camera(camera_index, cam_width, cam_height)

    if not cap.isOpened():
        st.session_state.camera_error = f"WEB-01 (index {camera_index}) tidak berhasil dibuka!"
        st.session_state.camera_running = False
        st.rerun()
    else:
        raw_loaded_cfg = load_roi_config(ROI_CONFIG_PATH)
        roi_cfg, has_res_profile = get_profile_for_resolution(
            raw_loaded_cfg, cam_width, cam_height
        )
        st.session_state.roi_config = raw_loaded_cfg
        last_ui_signature: tuple[Any, ...] | None = None
        prepared_roi: dict[str, Any] | None = None
        cached_eval: dict[str, Any] | None = None
        smoother = st.session_state.temporal_smoother
        smoother.hold_frames = max(1, int(anti_flicker_frames))
        smoother.visual_lock = bool(visual_lock_enabled)
        block_scan_keys = list(BLOCKS.keys())
        block_scan_idx = 0
        frame_count = 0
        # Jika resolusi berubah dan belum punya profil tersimpan, otomatis cari ulang ROI!
        auto_locked = (not auto_detect_on_start) and has_res_profile
        auto_attempts = 0
        auto_status_text = (
            f"ROI: Tersimpan ({cam_width}x{cam_height})"
            if has_res_profile
            else "ROI: Menyesuaikan resolusi..."
        )
        perf_window_start = time.perf_counter()
        perf_window_frames = 0
        infer_ms_acc = 0.0
        infer_runs = 0

        try:
            while st.session_state.camera_running:
                t_start = time.perf_counter()
                ret, frame = cap.read()

                if not ret:
                    st.session_state.camera_error = "Gagal mengambil gambar dari webcam."
                    st.session_state.camera_running = False
                    break

                fh, fw = frame.shape[:2]

                # Jika Auto-Deteksi aktif atau resolusi belum punya profil, deteksi otomatis.
                if not auto_locked and auto_attempts < 15:
                    detected_corners = auto_detect_board_corners(
                        frame, roi_cfg.get("board_layout")
                    )
                    auto_attempts += 1
                    if detected_corners is not None:
                        new_cfg = generate_rois_from_outer_corners(
                            detected_corners, roi_cfg.get("board_layout")
                        )
                        saved_cfg = save_roi_config(
                            new_cfg, ROI_CONFIG_PATH, frame_size=(fw, fh)
                        )
                        roi_cfg = new_cfg
                        st.session_state.roi_config = saved_cfg
                        st.session_state.pending_auto_detect = False
                        prepared_roi = prepare_roi_geometry(roi_cfg, fw, fh)
                        auto_locked = True
                        auto_status_text = f"Auto-ROI ({fw}x{fh}): Terkunci otomatis"
                    elif auto_attempts >= 15:
                        if roi_cfg.get("calibrated") and roi_cfg.get("frame_size") and list(roi_cfg["frame_size"]) != [fw, fh]:
                            converted = convert_corners_between_aspects(
                                roi_cfg["outer_corners"], roi_cfg["frame_size"], (fw, fh)
                            )
                            roi_cfg = generate_rois_from_outer_corners(
                                converted, roi_cfg.get("board_layout")
                            )
                            prepared_roi = prepare_roi_geometry(roi_cfg, fw, fh)
                            auto_status_text = f"ROI disesuaikan dari rasio sebelumnya ({fw}x{fh})"
                        else:
                            auto_status_text = "Auto-ROI tidak terbaca, pakai roi_config.json"

                if prepared_roi is None or prepared_roi["frame_size"] != (fw, fh):
                    prepared_roi = prepare_roi_geometry(roi_cfg, fw, fh)

                if cached_eval is None or frame_count % detect_interval == 0:
                    t_inf = time.perf_counter()
                    results = model.predict(
                        source=frame,
                        conf=conf_threshold,
                        classes=[0],
                        verbose=False,
                    )
                    all_boxes = extract_yolo_boxes(results)

                    if scan_block_zoom and block_scan_keys:
                        b_key = block_scan_keys[block_scan_idx % len(block_scan_keys)]
                        block_scan_idx += 1
                        crop_info = prepared_roi.get("block_crops", {}).get(b_key)
                        if crop_info is not None:
                            cx1, cy1, cx2, cy2 = crop_info["crop_xyxy"]
                            crop_img = frame[cy1:cy2, cx1:cx2]
                            if crop_img.size > 0:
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

                    merged_boxes = merge_yolo_boxes_nms(all_boxes, iou_threshold=0.45)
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
                # Kirim JPEG terkompresi (jauh lebih ringan daripada PNG raw via WebSocket).
                ok_jpg, jpg_buf = cv2.imencode(
                    ".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 75]
                )
                if ok_jpg:
                    video_placeholder.image(jpg_buf.tobytes(), width="stretch")

                # Perbarui metrik & denah hanya saat status berubah agar tidak berkedip.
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
                        f"Total Latency: {avg_frame_ms:.1f} ms (YOLO: {avg_infer_ms:.1f} ms) | "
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

        if not st.session_state.camera_running:
            st.rerun()


# ==========================================
# 8. FOOTER
# ==========================================

st.markdown(
    '<div class="footer-note">Smart Parking Monitoring System | YOLOv8n + Polygon ROI</div>',
    unsafe_allow_html=True,
)
