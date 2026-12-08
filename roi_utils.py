"""Utilitas ROI poligon, kalibrasi homografi 4-sudut, overlap ratio, dan overlay visual."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
ROI_CONFIG_PATH = BASE_DIR / "roi_config.json"

SLOT_NAMES: list[str] = [f"A{i}" for i in range(1, 9)] + [f"B{i}" for i in range(1, 9)]

BLOCKS: dict[str, list[str]] = {
    "top_left": ["A1", "A2", "A3", "A4"],
    "bottom_left": ["A5", "A6", "A7", "A8"],
    "top_right": ["B1", "B2", "B3", "B4"],
    "bottom_right": ["B5", "B6", "B7", "B8"],
}

DEFAULT_BOARD_LAYOUT: dict[str, float] = {
    "left_margin": 0.005,
    "right_margin": 0.308,
    "top_margin": 0.168,
    "bottom_margin": 0.164,
    "gap_x": 0.093,
    "gap_y": 0.144,
}

DEFAULT_OUTER_CORNERS: list[list[float]] = [
    [0.2334, 0.1680],
    [0.8440, 0.1900],
    [0.9805, 0.8305],
    [0.1940, 0.8990],
]


def order_quad_points(points: np.ndarray | list[list[float]]) -> np.ndarray:
    """Mengurutkan 4 titik sudut menjadi [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    ordered = pts[np.argsort(angles)]
    # Geser agar titik paling kiri-atas (x + y terkecil) berada di indeks 0.
    tl_idx = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    return np.roll(ordered, -tl_idx, axis=0)


def _ransac_refine_quad_edges(bw_mask: np.ndarray, quad_px: np.ndarray) -> np.ndarray:
    """Menghaluskan 4 sisi batas luar memakai RANSAC agar tidak ketarik objek di sekitar sudut."""
    h, w = bw_mask.shape[:2]
    tol = max(12.0, 0.045 * max(w, h))
    inlier_thresh = max(3.5, 0.004 * max(w, h))
    ys, xs = np.where(bw_mask > 0)
    if len(xs) < 20:
        return quad_px

    pts_all = np.column_stack([xs, ys]).astype(np.float32)
    rng = np.random.default_rng(42)
    lines: list[tuple[float, float, float, float]] = []

    for i in range(4):
        p1 = quad_px[i]
        p2 = quad_px[(i + 1) % 4]
        vec = p2 - p1
        seg_len = float(np.linalg.norm(vec))
        if seg_len < 20.0:
            return quad_px
        u = vec / seg_len
        rel = pts_all - p1
        proj = rel @ u
        perp = np.abs(rel[:, 0] * (-u[1]) + rel[:, 1] * u[0])
        mask = (proj >= 0.10 * seg_len) & (proj <= 0.90 * seg_len) & (perp <= tol)
        seg_pts = pts_all[mask]
        if len(seg_pts) < 20:
            lines.append((float(u[0]), float(u[1]), float(p1[0]), float(p1[1])))
            continue

        if len(seg_pts) > 400:
            sub = seg_pts[np.linspace(0, len(seg_pts) - 1, 400, dtype=int)]
        else:
            sub = seg_pts

        best_inliers = None
        best_count = -1
        n_sub = len(sub)
        for _ in range(80):
            i1, i2 = rng.integers(0, n_sub, size=2)
            a, b = sub[i1], sub[i2]
            dv = b - a
            dn = float(np.linalg.norm(dv))
            if dn < seg_len * 0.15:
                continue
            du = dv / dn
            if abs(float(du @ u)) < 0.95:
                continue
            d_perp = np.abs((sub[:, 0] - a[0]) * (-du[1]) + (sub[:, 1] - a[1]) * du[0])
            inliers = d_perp <= inlier_thresh
            cnt = int(inliers.sum())
            if cnt > best_count:
                best_count = cnt
                best_inliers = inliers

        if best_inliers is None or best_count < 10:
            lines.append((float(u[0]), float(u[1]), float(p1[0]), float(p1[1])))
        else:
            vx, vy, x0, y0 = cv2.fitLine(
                sub[best_inliers], cv2.DIST_L2, 0, 0.01, 0.01
            ).flatten()
            lines.append((float(vx), float(vy), float(x0), float(y0)))

    def _intersect(
        l1: tuple[float, float, float, float],
        l2: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        vx1, vy1, x1, y1 = l1
        vx2, vy2, x2, y2 = l2
        det = vx1 * (-vy2) - vy1 * (-vx2)
        if abs(det) < 1e-6:
            return None
        dx, dy = x2 - x1, y2 - y1
        t = (dx * (-vy2) - dy * (-vx2)) / det
        return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)

    tl = _intersect(lines[3], lines[0])
    tr = _intersect(lines[0], lines[1])
    br = _intersect(lines[1], lines[2])
    bl = _intersect(lines[2], lines[3])
    if any(p is None for p in (tl, tr, br, bl)):
        return quad_px
    refined = order_quad_points(np.array([tl, tr, br, bl], dtype=np.float32))
    area_ratio = float(cv2.contourArea(refined)) / float(w * h)
    if not (0.15 <= area_ratio <= 0.96):
        return quad_px
    return refined


def auto_detect_board_corners(
    frame: np.ndarray,
    layout: dict[str, float] | None = None,
) -> list[list[float]] | None:
    """Mendeteksi 4 sudut kotak terluar karton otomatis (karton hitam+putih & putih+hitam)."""
    if frame is None or frame.size == 0:
        return None

    merged_layout = {**DEFAULT_BOARD_LAYOUT, **(layout or {})}
    h, w = frame.shape[:2]
    frame_area = float(w * h)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ------------------------------------------------------------------
    # Tier 1 & 2: Top-Hat untuk garis spidol putih di atas karton hitam
    # ------------------------------------------------------------------
    med_k = 3 if w <= 700 else 5
    top_k = 11 if w <= 700 else 15
    close_k = 3 if w <= 700 else 5
    med = cv2.medianBlur(gray, med_k)
    tophat = cv2.morphologyEx(med, cv2.MORPH_TOPHAT, np.ones((top_k, top_k), np.uint8))

    # Tier 1: Deteksi 16 kotak slot -> proyeksi keluar ke kotak batas luar
    # (Akurat baik di 16:9 maupun 4:3 meski garis kanan agak terpotong tepi kamera)
    best_slot_pts: list[np.ndarray] = []
    for thr in (35, 25, 45, 20):
        _, bw = cv2.threshold(tophat, thr, 255, cv2.THRESH_BINARY)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        slot_pts: list[np.ndarray] = []
        for cnt in cnts:
            ratio = cv2.contourArea(cnt) / frame_area
            if 0.006 <= ratio <= 0.048:
                approx = cv2.approxPolyDP(cnt, 0.045 * cv2.arcLength(cnt, True), True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    _, _, bw_w, bw_h = cv2.boundingRect(approx)
                    if bw_h > bw_w * 0.85:
                        slot_pts.append(approx.reshape(4, 2))
        if len(slot_pts) > len(best_slot_pts):
            best_slot_pts = slot_pts
        if len(best_slot_pts) >= 16:
            break

    if len(best_slot_pts) >= 15:
        all_pts = np.vstack(best_slot_pts).astype(np.float32)
        s = all_pts[:, 0] + all_pts[:, 1]
        d = all_pts[:, 0] - all_pts[:, 1]
        pad = 1.5 if w <= 700 else 2.0
        tl = all_pts[int(np.argmin(s))] + np.array([-pad, -pad], dtype=np.float32)
        tr = all_pts[int(np.argmax(d))] + np.array([pad, -pad], dtype=np.float32)
        br = all_pts[int(np.argmax(s))] + np.array([pad, pad], dtype=np.float32)
        bl = all_pts[int(np.argmin(d))] + np.array([-pad, pad], dtype=np.float32)
        grid_norm = np.array([tl, tr, br, bl], dtype=np.float32) / np.array([w, h], dtype=np.float32)

        gx1 = float(merged_layout["left_margin"])
        gx2 = 1.0 - float(merged_layout["right_margin"])
        gy1 = float(merged_layout["top_margin"])
        gy2 = 1.0 - float(merged_layout["bottom_margin"])
        src_grid = np.array([[gx1, gy1], [gx2, gy1], [gx2, gy2], [gx1, gy2]], dtype=np.float32)
        homography = cv2.getPerspectiveTransform(src_grid, grid_norm)
        outer_board = np.array([[[0.0, 0.0]], [[1.0, 0.0]], [[1.0, 1.0]], [[0.0, 1.0]]], dtype=np.float32)
        outer_frame = cv2.perspectiveTransform(outer_board, homography).reshape(4, 2)
        outer_frame = np.clip(outer_frame, -0.5, 1.5)
        return [[round(float(x), 5), round(float(y), 5)] for x, y in outer_frame]

    # Tier 2: ConvexHull jaringan garis putih terluar (tetap bekerja saat sebagian slot terisi mobil)
    for thr in (55, 45, 35, 25):
        _, bw = cv2.threshold(tophat, thr, 255, cv2.THRESH_BINARY)
        # Close tipis 3x3 1 iterasi + buang serpihan kecil agar objek luar papan (mis. mainan di lantai) tidak ikut tersambung
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
        filtered_bw = np.zeros_like(bw)
        min_comp = max(80, int(frame_area * 0.0005))
        for lid in range(1, n_lbl):
            if stats[lid, cv2.CC_STAT_AREA] >= min_comp:
                filtered_bw[labels == lid] = 255

        cnts_ext, _ = cv2.findContours(filtered_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts_ext:
            continue
        largest = max(cnts_ext, key=cv2.contourArea)
        hull = cv2.convexHull(largest)
        hull_ratio = cv2.contourArea(hull) / frame_area
        if 0.25 <= hull_ratio <= 0.94:
            approx = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
            if len(approx) == 4:
                ordered = order_quad_points(approx.reshape(4, 2))
                # Pastikan di dalamnya memang terdapat minimal 2 kotak slot/blok
                cnts_in, _ = cv2.findContours(filtered_bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                inner_hits = 0
                for ci in cnts_in:
                    ir = cv2.contourArea(ci) / frame_area
                    if 0.006 <= ir <= 0.14:
                        ia = cv2.approxPolyDP(ci, 0.04 * cv2.arcLength(ci, True), True)
                        if len(ia) == 4:
                            cx = float(ia[:, 0, 0].mean())
                            cy = float(ia[:, 0, 1].mean())
                            if cv2.pointPolygonTest(ordered, (cx, cy), False) >= 0:
                                inner_hits += 1
                if inner_hits >= 2:
                    refined = _ransac_refine_quad_edges(bw, ordered)
                    pts_norm = np.clip(refined / np.array([w, h], dtype=np.float32), -0.5, 1.5)
                    return [[round(float(x), 5), round(float(y), 5)] for x, y in pts_norm]

    # ------------------------------------------------------------------
    # Tier 3: Fallback Canny + AdaptiveThreshold (karton putih + spidol hitam)
    # ------------------------------------------------------------------
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (5, 5), 0)
    k5 = np.ones((5, 5), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    binary_maps: list[np.ndarray] = []
    for lo, hi in ((25, 80), (40, 120), (60, 160)):
        edges = cv2.Canny(blur, lo, hi)
        binary_maps.append(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k5, iterations=1))

    th_dark = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 5
    )
    th_light = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, -5
    )
    binary_maps.append(cv2.morphologyEx(th_dark, cv2.MORPH_CLOSE, k3, iterations=1))
    binary_maps.append(cv2.morphologyEx(th_light, cv2.MORPH_CLOSE, k3, iterations=1))

    all_cands: list[tuple[int, float, np.ndarray]] = []
    for bmap in binary_maps:
        cnts, _ = cv2.findContours(bmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        outer_cands: list[tuple[float, np.ndarray]] = []
        inner_centers: list[tuple[float, float]] = []

        for cnt in cnts:
            area = cv2.contourArea(cnt)
            ratio = area / frame_area
            if ratio < 0.006 or ratio > 0.88:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue

            pts = order_quad_points(approx.reshape(4, 2))
            if ratio <= 0.14:
                inner_centers.append((float(pts[:, 0].mean()), float(pts[:, 1].mean())))
            elif ratio >= 0.22:
                margin_ok = (
                    pts[:, 0].min() > w * 0.01
                    and pts[:, 0].max() < w * 0.99
                    and pts[:, 1].min() > h * 0.01
                    and pts[:, 1].max() < h * 0.99
                )
                if margin_ok:
                    outer_cands.append((ratio, pts))

        for ratio, pts in outer_cands:
            inside = sum(
                1 for cx, cy in inner_centers if cv2.pointPolygonTest(pts, (cx, cy), False) >= 0
            )
            if inside >= 2:
                all_cands.append((inside, ratio, pts))

    if not all_cands:
        return None

    max_inside = max(c[0] for c in all_cands)
    min_req = max(2, int(max_inside * 0.65))
    strong = [c for c in all_cands if c[0] >= min_req]
    strong.sort(key=lambda c: (c[1], -c[0]))

    best_pts = np.clip(strong[0][2] / np.array([w, h], dtype=np.float32), 0.0, 1.0)
    return [[round(float(x), 5), round(float(y), 5)] for x, y in best_pts]


def _compute_block_rects(layout: dict[str, float]) -> dict[str, tuple[float, float, float, float]]:
    """Menghitung batas relatif tiap blok (x1, y1, x2, y2) pada bidang papan [0..1]."""
    left_m = float(layout.get("left_margin", DEFAULT_BOARD_LAYOUT["left_margin"]))
    right_m = float(layout.get("right_margin", DEFAULT_BOARD_LAYOUT["right_margin"]))
    top_m = float(layout.get("top_margin", DEFAULT_BOARD_LAYOUT["top_margin"]))
    bottom_m = float(layout.get("bottom_margin", DEFAULT_BOARD_LAYOUT["bottom_margin"]))
    gap_x = float(layout.get("gap_x", DEFAULT_BOARD_LAYOUT["gap_x"]))
    gap_y = float(layout.get("gap_y", DEFAULT_BOARD_LAYOUT["gap_y"]))

    usable_w = max(0.10, 1.0 - left_m - right_m - gap_x)
    block_w = usable_w / 2.0
    left_x1 = left_m
    left_x2 = left_x1 + block_w
    right_x1 = left_x2 + gap_x
    right_x2 = right_x1 + block_w

    usable_h = max(0.10, 1.0 - top_m - bottom_m - gap_y)
    block_h = usable_h / 2.0
    top_y1 = top_m
    top_y2 = top_y1 + block_h
    bottom_y1 = top_y2 + gap_y
    bottom_y2 = bottom_y1 + block_h

    return {
        "top_left": (left_x1, top_y1, left_x2, top_y2),
        "bottom_left": (left_x1, bottom_y1, left_x2, bottom_y2),
        "top_right": (right_x1, top_y1, right_x2, top_y2),
        "bottom_right": (right_x1, bottom_y1, right_x2, bottom_y2),
    }


def project_quad_to_4_slots(
    quad_corners: np.ndarray | list[list[float]],
    slot_names: list[str],
) -> dict[str, list[list[float]]]:
    """Membagi 1 poligon blok (4 sudut) menjadi 4 slot berjejer mendatar via homografi."""
    dst = order_quad_points(quad_corners)
    src = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(src, dst)

    slots: dict[str, list[list[float]]] = {}
    count = len(slot_names)
    for idx, name in enumerate(slot_names):
        sx1 = idx / count
        sx2 = (idx + 1) / count
        local_quad = np.array(
            [[[sx1, 0.0]], [[sx2, 0.0]], [[sx2, 1.0]], [[sx1, 1.0]]],
            dtype=np.float32,
        )
        projected = cv2.perspectiveTransform(local_quad, homography).reshape(4, 2)
        projected = np.clip(projected, 0.0, 1.0)
        slots[name] = [[round(float(x), 5), round(float(y), 5)] for x, y in projected]
    return slots


def generate_rois_from_outer_corners(
    outer_corners: np.ndarray | list[list[float]],
    layout: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Membuat ROI area pemantauan dan 16 ROI slot dari 4 sudut kotak terluar."""
    merged_layout = {**DEFAULT_BOARD_LAYOUT, **(layout or {})}
    ordered_outer = order_quad_points(outer_corners)
    ordered_outer = np.clip(ordered_outer, -0.5, 1.5)

    src = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(src, ordered_outer)

    block_rects = _compute_block_rects(merged_layout)
    slots: dict[str, list[list[float]]] = {}

    for block_key, slot_names in BLOCKS.items():
        bx1, by1, bx2, by2 = block_rects[block_key]
        block_local = np.array(
            [[[bx1, by1]], [[bx2, by1]], [[bx2, by2]], [[bx1, by2]]],
            dtype=np.float32,
        )
        block_frame = cv2.perspectiveTransform(block_local, homography).reshape(4, 2)
        slots.update(project_quad_to_4_slots(block_frame, slot_names))

    return {
        "calibrated": True,
        "outer_corners": [[round(float(x), 5), round(float(y), 5)] for x, y in ordered_outer],
        "monitoring_area": [[round(float(x), 5), round(float(y), 5)] for x, y in ordered_outer],
        "board_layout": {k: round(float(v), 4) for k, v in merged_layout.items()},
        "slots": slots,
    }


def resolution_key(width: int, height: int) -> str:
    """Kunci profil resolusi standar (mis. '1280x720' atau '640x480')."""
    return f"{int(width)}x{int(height)}"


def convert_corners_between_aspects(
    corners: list[list[float]] | np.ndarray,
    src_size: tuple[int, int] | list[int],
    dst_size: tuple[int, int] | list[int],
) -> list[list[float]]:
    """Mengonversi perkiraan sudut 4:3 <-> 16:9 saat kamera berpindah resolusi."""
    sw, sh = float(src_size[0]), float(src_size[1])
    dw, dh = float(dst_size[0]), float(dst_size[1])
    src_aspect = sw / max(1.0, sh)
    dst_aspect = dw / max(1.0, dh)
    pts = np.asarray(corners, dtype=np.float32).copy()

    if abs(src_aspect - dst_aspect) > 0.05:
        if dst_aspect > src_aspect:
            # 4:3 -> 16:9 (bidang kamera melebar secara horizontal)
            scale_x = src_aspect / dst_aspect
            offset_x = (1.0 - scale_x) * 0.5
            pts[:, 0] = offset_x + pts[:, 0] * scale_x
        else:
            # 16:9 -> 4:3 (bidang kamera terpotong di kiri dan kanan)
            scale_x = dst_aspect / src_aspect
            offset_x = (1.0 - scale_x) * 0.5
            pts[:, 0] = (pts[:, 0] - offset_x) / max(1e-4, scale_x)

    pts = np.clip(pts, -0.5, 1.5)
    return [[round(float(x), 5), round(float(y), 5)] for x, y in pts]


def get_profile_for_resolution(
    config: dict[str, Any],
    width: int,
    height: int,
) -> tuple[dict[str, Any], bool]:
    """Mengambil konfigurasi ROI yang cocok untuk resolusi (width, height)."""
    key = resolution_key(width, height)
    profiles = config.get("profiles", {})
    if isinstance(profiles, dict) and key in profiles:
        prof = profiles[key]
        if isinstance(prof, dict) and prof.get("calibrated") and len(prof.get("slots", {})) == len(SLOT_NAMES):
            merged = dict(prof)
            merged["frame_size"] = [int(width), int(height)]
            merged["profiles"] = profiles
            return merged, True

    saved_size = config.get("frame_size")
    if (
        config.get("calibrated")
        and isinstance(saved_size, (list, tuple))
        and len(saved_size) == 2
        and int(saved_size[0]) == int(width)
        and int(saved_size[1]) == int(height)
    ):
        return config, True

    return config, False


def get_default_roi_config() -> dict[str, Any]:
    """Mengembalikan konfigurasi ROI bawaan sebelum kalibrasi dilakukan."""
    cfg = generate_rois_from_outer_corners(DEFAULT_OUTER_CORNERS, DEFAULT_BOARD_LAYOUT)
    cfg["calibrated"] = False
    cfg["frame_size"] = None
    cfg["profiles"] = {}
    return cfg


def load_roi_config(path: Path = ROI_CONFIG_PATH) -> dict[str, Any]:
    """Memuat konfigurasi ROI dari JSON, atau membuat fallback default jika belum ada."""
    if not path.exists():
        return get_default_roi_config()

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        slots = data.get("slots", {})
        if not all(name in slots and len(slots[name]) >= 3 for name in SLOT_NAMES):
            return get_default_roi_config()
        if len(data.get("monitoring_area", [])) < 3:
            data["monitoring_area"] = data.get("outer_corners", DEFAULT_OUTER_CORNERS)
        if "board_layout" not in data:
            data["board_layout"] = dict(DEFAULT_BOARD_LAYOUT)
        if "outer_corners" not in data:
            data["outer_corners"] = data["monitoring_area"]
        if not isinstance(data.get("profiles"), dict):
            data["profiles"] = {}
        data.setdefault("frame_size", None)
        data.setdefault("calibrated", True)
        return data
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return get_default_roi_config()


def save_roi_config(
    config: dict[str, Any],
    path: Path = ROI_CONFIG_PATH,
    frame_size: tuple[int, int] | list[int] | None = None,
) -> dict[str, Any]:
    """Menyimpan konfigurasi ROI ke file JSON beserta profil per-resolusi."""
    profiles: dict[str, Any] = {}
    if isinstance(config.get("profiles"), dict):
        profiles.update(config["profiles"])
    elif path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(old.get("profiles"), dict):
                profiles.update(old["profiles"])
        except Exception:
            pass

    target_size = frame_size or config.get("frame_size")
    size_list = (
        [int(target_size[0]), int(target_size[1])]
        if isinstance(target_size, (list, tuple)) and len(target_size) == 2
        else None
    )

    core = {
        "calibrated": bool(config.get("calibrated", True)),
        "outer_corners": config["outer_corners"],
        "monitoring_area": config["monitoring_area"],
        "board_layout": config.get("board_layout", DEFAULT_BOARD_LAYOUT),
        "slots": config["slots"],
        "frame_size": size_list,
    }
    if size_list is not None and core["calibrated"]:
        profiles[resolution_key(size_list[0], size_list[1])] = dict(core)

    payload = {**core, "profiles": profiles}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def denormalize_polygon(
    norm_points: list[list[float]] | np.ndarray,
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    """Mengubah poligon ternormalisasi (0..1) menjadi koordinat piksel float32."""
    pts = np.asarray(norm_points, dtype=np.float32).copy()
    pts[:, 0] *= float(frame_width)
    pts[:, 1] *= float(frame_height)
    return pts


def prepare_roi_geometry(
    roi_config: dict[str, Any],
    frame_width: int,
    frame_height: int,
) -> dict[str, Any]:
    """Menghitung ulang poligon piksel & luas ROI sekali per ukuran frame."""
    slot_polys: dict[str, np.ndarray] = {}
    slot_polys_i32: dict[str, np.ndarray] = {}
    slot_areas: dict[str, float] = {}
    slot_convex: dict[str, bool] = {}

    for name in SLOT_NAMES:
        poly = denormalize_polygon(roi_config["slots"][name], frame_width, frame_height)
        poly_i32 = poly.astype(np.int32)
        slot_polys[name] = poly
        slot_polys_i32[name] = poly_i32
        slot_areas[name] = float(cv2.contourArea(poly))
        slot_convex[name] = bool(cv2.isContourConvex(poly_i32))

    monitoring_poly = denormalize_polygon(
        roi_config["monitoring_area"], frame_width, frame_height
    )
    monitoring_poly_i32 = monitoring_poly.astype(np.int32)

    block_crops: dict[str, dict[str, Any]] = {}
    for block_key, s_names in BLOCKS.items():
        pts = np.vstack([slot_polys[s] for s in s_names])
        bx1, by1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        bx2, by2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        bw = max(16.0, bx2 - bx1)
        bh = max(16.0, by2 - by1)
        pad_x = max(16, int(round(bw * 0.14)))
        pad_y = max(20, int(round(bh * 0.45)))
        cx1 = max(0, int(np.floor(bx1)) - pad_x)
        cy1 = max(0, int(np.floor(by1)) - pad_y)
        cx2 = min(int(frame_width), int(np.ceil(bx2)) + pad_x)
        cy2 = min(int(frame_height), int(np.ceil(by2)) + pad_y)
        if cx2 - cx1 >= 24 and cy2 - cy1 >= 24:
            block_crops[block_key] = {
                "crop_xyxy": (cx1, cy1, cx2, cy2),
                "valid_xyxy": (
                    max(0.0, bx1 - bw * 0.08),
                    max(0.0, by1 - bh * 0.22),
                    min(float(frame_width), bx2 + bw * 0.08),
                    min(float(frame_height), by2 + bh * 0.22),
                ),
                "max_wh": (bw * 0.52, bh * 1.45),
            }

    return {
        "frame_size": (frame_width, frame_height),
        "slot_polys": slot_polys,
        "slot_polys_i32": slot_polys_i32,
        "slot_areas": slot_areas,
        "slot_convex": slot_convex,
        "monitoring_poly": monitoring_poly,
        "monitoring_poly_i32": monitoring_poly_i32,
        "block_crops": block_crops,
    }


def extract_yolo_boxes(
    results: Any,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    valid_xyxy: tuple[float, float, float, float] | None = None,
    max_wh: tuple[float, float] | None = None,
) -> list[tuple[float, float, float, float, float]]:
    """Mengekstrak daftar (x1, y1, x2, y2, conf) dari output YOLO dengan opsional offset/filter."""
    extracted: list[tuple[float, float, float, float, float]] = []
    if not results or len(results) == 0 or results[0].boxes is None:
        return extracted

    ox, oy = float(offset_xy[0]), float(offset_xy[1])
    boxes = results[0].boxes
    xyxy_list = boxes.xyxy.cpu().numpy()
    conf_list = boxes.conf.cpu().numpy()
    for xyxy, conf in zip(xyxy_list, conf_list):
        x1, y1, x2, y2 = (
            float(xyxy[0]) + ox,
            float(xyxy[1]) + oy,
            float(xyxy[2]) + ox,
            float(xyxy[3]) + oy,
        )
        if x2 <= x1 or y2 <= y1:
            continue
        if max_wh is not None:
            if (x2 - x1) > max_wh[0] or (y2 - y1) > max_wh[1]:
                continue
        if valid_xyxy is not None:
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            if not (
                valid_xyxy[0] <= cx <= valid_xyxy[2]
                and valid_xyxy[1] <= cy <= valid_xyxy[3]
            ):
                continue
        extracted.append((x1, y1, x2, y2, float(conf)))
    return extracted


def merge_yolo_boxes_nms(
    boxes: list[tuple[float, float, float, float, float]],
    iou_threshold: float = 0.45,
) -> list[tuple[float, float, float, float, float]]:
    """Menggabungkan hasil deteksi multi-skala (full frame + zoom blok) tanpa duplikasi kotak."""
    if len(boxes) <= 1:
        return list(boxes)

    sorted_boxes = sorted(boxes, key=lambda item: item[4], reverse=True)
    kept: list[tuple[float, float, float, float, float]] = []
    for cand in sorted_boxes:
        cx1, cy1, cx2, cy2, _ = cand
        c_area = max(1e-6, (cx2 - cx1) * (cy2 - cy1))
        duplicate = False
        for k in kept:
            kx1, ky1, kx2, ky2, _ = k
            ix1 = max(cx1, kx1)
            iy1 = max(cy1, ky1)
            ix2 = min(cx2, kx2)
            iy2 = min(cy2, ky2)
            iw = max(0.0, ix2 - ix1)
            ih = max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0.0:
                continue
            k_area = max(1e-6, (kx2 - kx1) * (ky2 - ky1))
            union = c_area + k_area - inter
            iou = inter / union if union > 0.0 else 0.0
            io_min = inter / min(c_area, k_area)
            if iou >= iou_threshold or io_min >= 0.65:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def calculate_overlap_ratio(
    bbox: tuple[float, float, float, float],
    slot_poly: np.ndarray,
    precomputed_roi_area: float | None = None,
    is_convex: bool | None = None,
) -> float:
    """Menghitung Overlap Ratio = Area(BBox ∩ ROI_Slot) / Area(ROI_Slot) (Bab 2.1.9)."""
    roi_area = (
        precomputed_roi_area
        if precomputed_roi_area is not None
        else float(cv2.contourArea(slot_poly.astype(np.float32)))
    )
    if roi_area <= 1e-6:
        return 0.0

    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return 0.0

    bbox_poly = np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    )

    poly_f32 = slot_poly.astype(np.float32)
    convex = (
        is_convex
        if is_convex is not None
        else bool(cv2.isContourConvex(poly_f32.astype(np.int32)))
    )
    if convex:
        inter_area, _ = cv2.intersectConvexConvex(bbox_poly, poly_f32)
        return float(np.clip(inter_area / roi_area, 0.0, 1.0))

    # Fallback mask lokal jika poligon non-konveks.
    all_pts = np.vstack([bbox_poly, poly_f32])
    min_x = max(0, int(np.floor(all_pts[:, 0].min())))
    min_y = max(0, int(np.floor(all_pts[:, 1].min())))
    max_x = int(np.ceil(all_pts[:, 0].max())) + 1
    max_y = int(np.ceil(all_pts[:, 1].max())) + 1
    w = max(1, max_x - min_x)
    h = max(1, max_y - min_y)

    mask_bbox = np.zeros((h, w), dtype=np.uint8)
    mask_slot = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask_bbox, [(bbox_poly - [min_x, min_y]).astype(np.int32)], 1)
    cv2.fillPoly(mask_slot, [(poly_f32 - [min_x, min_y]).astype(np.int32)], 1)
    slot_pixels = int(mask_slot.sum())
    if slot_pixels == 0:
        return 0.0
    inter_pixels = int(np.logical_and(mask_bbox, mask_slot).sum())
    return float(np.clip(inter_pixels / slot_pixels, 0.0, 1.0))


def evaluate_parking_frame(
    results: Any,
    roi_config: dict[str, Any],
    frame_width: int,
    frame_height: int,
    overlap_threshold: float = 0.35,
    prepared_geometry: dict[str, Any] | None = None,
    premerged_boxes: list[tuple[float, float, float, float, float]] | None = None,
) -> dict[str, Any]:
    """Mengevaluasi status 16 slot dan menghitung kendaraan di luar slot dari deteksi YOLO."""
    geom = prepared_geometry or prepare_roi_geometry(roi_config, frame_width, frame_height)
    slot_polys = geom["slot_polys"]
    slot_polys_i32 = geom["slot_polys_i32"]
    slot_areas = geom["slot_areas"]
    slot_convex = geom["slot_convex"]
    monitoring_poly = geom["monitoring_poly"]
    monitoring_poly_i32 = geom["monitoring_poly_i32"]

    raw_boxes = (
        premerged_boxes
        if premerged_boxes is not None
        else extract_yolo_boxes(results)
    )

    detections: list[dict[str, Any]] = []
    for x1, y1, x2, y2, conf in raw_boxes:
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        detections.append(
            {
                "bbox": (x1, y1, x2, y2),
                "center": (cx, cy),
                "conf": float(conf),
                "in_area": cv2.pointPolygonTest(monitoring_poly, (cx, cy), False) >= 0,
                "matched_slots": [],
                "best_overlap": 0.0,
                "category": "outside_area",
            }
        )

    slot_statuses: dict[str, dict[str, Any]] = {}
    for name in SLOT_NAMES:
        poly = slot_polys[name]
        best_overlap = 0.0
        for det in detections:
            ratio = calculate_overlap_ratio(
                det["bbox"],
                poly,
                precomputed_roi_area=slot_areas[name],
                is_convex=slot_convex[name],
            )
            if ratio > best_overlap:
                best_overlap = ratio
            if ratio > det["best_overlap"]:
                det["best_overlap"] = ratio
            if ratio >= overlap_threshold:
                det["matched_slots"].append(name)

        slot_statuses[name] = {
            "name": name,
            "status": "occupied" if best_overlap >= overlap_threshold else "empty",
            "overlap": best_overlap,
            "polygon": poly,
            "polygon_i32": slot_polys_i32[name],
        }

    outside_cars = 0
    in_slot_cars = 0
    for det in detections:
        if det["matched_slots"]:
            det["category"] = "in_slot"
            in_slot_cars += 1
        elif det["in_area"]:
            det["category"] = "outside_slot"
            outside_cars += 1
        else:
            det["category"] = "outside_area"

    occupied_count = sum(1 for item in slot_statuses.values() if item["status"] == "occupied")
    total_slots = len(SLOT_NAMES)
    empty_count = total_slots - occupied_count
    occupancy_rate = (occupied_count / total_slots) * 100.0 if total_slots else 0.0

    return {
        "slot_statuses": slot_statuses,
        "monitoring_poly": monitoring_poly,
        "monitoring_poly_i32": monitoring_poly_i32,
        "detections": detections,
        "total_slots": total_slots,
        "occupied_count": occupied_count,
        "empty_count": empty_count,
        "occupancy_rate": occupancy_rate,
        "outside_cars": outside_cars,
        "in_slot_cars": in_slot_cars,
        "cars_in_area": in_slot_cars + outside_cars,
    }


def draw_parking_overlay(
    frame: np.ndarray,
    eval_result: dict[str, Any],
    show_monitoring_roi: bool = True,
    show_overlap_ratio: bool = True,
) -> np.ndarray:
    """Menggambar ROI pemantauan, poligon 16 slot, dan bounding box kendaraan pada frame."""
    annotated = frame.copy()

    if show_monitoring_roi:
        area_pts = eval_result.get(
            "monitoring_poly_i32", eval_result["monitoring_poly"].astype(np.int32)
        ).reshape((-1, 1, 2))
        cv2.polylines(annotated, [area_pts], isClosed=True, color=(255, 200, 0), thickness=2)
        top_pt = tuple(area_pts[0, 0])
        tx = max(6, min(annotated.shape[1] - 180, int(top_pt[0])))
        ty = max(22, int(top_pt[1]) - 8)
        cv2.putText(
            annotated,
            "AREA PEMANTAUAN",
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 200, 0),
            2,
            cv2.LINE_AA,
        )

    for name in SLOT_NAMES:
        slot = eval_result["slot_statuses"][name]
        pts_raw = slot.get("polygon_i32", slot["polygon"].astype(np.int32))
        pts = pts_raw.reshape((-1, 1, 2))
        is_occ = slot["status"] == "occupied"
        color = (0, 0, 255) if is_occ else (0, 220, 120)
        cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)

        cx = int(pts_raw[:, 0].mean())
        cy = int(pts_raw[:, 1].mean())
        slot_w = max(24.0, float(pts_raw[:, 0].max() - pts_raw[:, 0].min()))
        font_scale = max(0.32, min(0.46, slot_w / 135.0))

        if show_overlap_ratio:
            line1 = name
            line2 = f"{slot['overlap']:.2f}"
            (tw1, th1), _ = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            (tw2, th2), _ = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, 1)
            box_w = max(tw1, tw2) + 8
            box_h = th1 + th2 + 10
            cv2.rectangle(
                annotated,
                (cx - box_w // 2, cy - box_h // 2),
                (cx + box_w // 2, cy + box_h // 2),
                (20, 24, 32),
                -1,
            )
            cv2.putText(
                annotated,
                line1,
                (cx - tw1 // 2, cy - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                line2,
                (cx - tw2 // 2, cy + th2 + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale * 0.9,
                (200, 230, 210),
                1,
                cv2.LINE_AA,
            )
        else:
            (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.rectangle(
                annotated,
                (cx - tw // 2 - 4, cy - th // 2 - 4),
                (cx + tw // 2 + 4, cy + th // 2 + 4),
                (20, 24, 32),
                -1,
            )
            cv2.putText(
                annotated,
                name,
                (cx - tw // 2, cy + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    for det in eval_result["detections"]:
        x1, y1, x2, y2 = map(int, det["bbox"])
        cx, cy = map(int, det["center"])
        category = det["category"]

        if category == "in_slot":
            box_color = (255, 140, 0)
            tag = f"car {det['conf']:.2f} [{'/'.join(det['matched_slots'])}]"
        elif category == "outside_slot":
            box_color = (0, 165, 255)
            tag = f"LUAR SLOT {det['conf']:.2f}"
        else:
            box_color = (150, 150, 150)
            tag = f"luar area {det['conf']:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
        cv2.circle(annotated, (cx, cy), 4, box_color, -1)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        y_text_top = max(0, y1 - th - 8)
        cv2.rectangle(annotated, (x1, y_text_top), (x1 + tw + 8, y1), box_color, -1)
        cv2.putText(
            annotated,
            tag,
            (x1 + 4, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated


def _extract_car_patch(
    gray_frame: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float] | list[float],
) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
    """Mengambil potongan citra grayscale mobil (inset ~10%) untuk kunci visual."""
    fh, fw = gray_frame.shape[:2]
    x1 = max(0, min(fw, int(round(bbox_xyxy[0]))))
    y1 = max(0, min(fh, int(round(bbox_xyxy[1]))))
    x2 = max(0, min(fw, int(round(bbox_xyxy[2]))))
    y2 = max(0, min(fh, int(round(bbox_xyxy[3]))))
    bw = x2 - x1
    bh = y2 - y1
    if bw < 8 or bh < 8:
        return None, None

    pad_x = max(2, int(round(bw * 0.10)))
    pad_y = max(2, int(round(bh * 0.10)))
    if bw - 2 * pad_x >= 12:
        x1 += pad_x
        x2 -= pad_x
    if bh - 2 * pad_y >= 12:
        y1 += pad_y
        y2 -= pad_y

    patch = gray_frame[y1:y2, x1:x2]
    if patch.size == 0 or float(np.std(patch)) < 2.0:
        return None, None
    return patch.copy(), (x1, y1, x2, y2)


def _measure_car_patch_similarity(
    gray_frame: np.ndarray,
    locked_patch: np.ndarray,
    crop_bbox: tuple[int, int, int, int],
    search_pad: int,
) -> float:
    """Menghitung kemiripan visual (ZNCC) di sekitar posisi mobil terkunci."""
    fh, fw = gray_frame.shape[:2]
    x1, y1, x2, y2 = crop_bbox
    ph, pw = locked_patch.shape[:2]
    if ph <= 0 or pw <= 0 or (y2 - y1) != ph or (x2 - x1) != pw:
        return 0.0

    sx1 = max(0, x1 - search_pad)
    sy1 = max(0, y1 - search_pad)
    sx2 = min(fw, x2 + search_pad)
    sy2 = min(fh, y2 + search_pad)
    search = gray_frame[sy1:sy2, sx1:sx2]
    if search.shape[0] < ph or search.shape[1] < pw:
        return 0.0
    if float(np.std(search)) < 2.0:
        return 0.0

    res = cv2.matchTemplate(search, locked_patch, cv2.TM_CCOEFF_NORMED)
    sim = float(np.max(res))
    if np.isnan(sim):
        return 0.0
    return sim


def _bbox_iou(
    a: tuple[float, float, float, float] | list[float],
    b: tuple[float, float, float, float] | list[float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


class ParkingTemporalSmoother:
    """Menahan status slot dan mengunci deteksi secara visual selama mobil belum berpindah."""

    def __init__(
        self,
        hold_frames: int = 5,
        match_radius_px: float = 45.0,
        visual_lock: bool = True,
        confirm_hits: int = 2,
        lock_sim_threshold: float = 0.45,
        confirm_window: int = 10,
    ) -> None:
        self.hold_frames = max(1, int(hold_frames))
        self.match_radius_px = float(match_radius_px)
        self.visual_lock = bool(visual_lock)
        self.confirm_hits = max(1, int(confirm_hits))
        self.lock_sim_threshold = float(lock_sim_threshold)
        self.confirm_window = max(1, int(confirm_window))
        self.reset()

    def reset(self) -> None:
        """Menghapus semua status hold dan kunci visual."""
        self._frame_size: tuple[int, int] | None = None
        self._slot_occ: dict[str, bool] = {name: False for name in SLOT_NAMES}
        self._slot_miss: dict[str, int] = {name: 0 for name in SLOT_NAMES}
        self._slot_hits: dict[str, int] = {name: 0 for name in SLOT_NAMES}
        self._slot_last_overlap: dict[str, float] = {name: 0.0 for name in SLOT_NAMES}
        self._slot_locked: dict[str, bool] = {name: False for name in SLOT_NAMES}
        self._slot_locked_patch: dict[str, np.ndarray | None] = {name: None for name in SLOT_NAMES}
        self._slot_locked_bbox: dict[str, tuple[int, int, int, int] | None] = {
            name: None for name in SLOT_NAMES
        }
        self._slot_last_det: dict[str, dict[str, Any] | None] = {name: None for name in SLOT_NAMES}
        self._car_tracks: list[dict[str, Any]] = []
        self._outside_area_tracks: list[dict[str, Any]] = []

    def _unlock_slot(self, name: str) -> None:
        self._slot_occ[name] = False
        self._slot_miss[name] = 0
        self._slot_hits[name] = 0
        self._slot_locked[name] = False
        self._slot_locked_patch[name] = None
        self._slot_locked_bbox[name] = None
        self._slot_last_det[name] = None

    def _update_free_tracks(
        self,
        prev_tracks: list[dict[str, Any]],
        current_dets: list[dict[str, Any]],
        replacement_dets: list[dict[str, Any]],
        gray_frame: np.ndarray | None,
        radius: float,
        unlock_frames: int,
        search_pad: int,
        retire_predicate: Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[dict[str, Any]]:
        """Melacak deteksi bebas (luar slot/luar area) via jarak pusat & kunci visual."""
        used_indices: set[int] = set()
        next_tracks: list[dict[str, Any]] = []

        for det in current_dets:
            cx, cy = det["center"]
            best_idx = -1
            best_dist = radius
            for idx, trk in enumerate(prev_tracks):
                if idx in used_indices:
                    continue
                tx, ty = trk["det"]["center"]
                dist = float(np.hypot(cx - tx, cy - ty))
                if dist <= best_dist:
                    best_dist = dist
                    best_idx = idx

            prev_hits = 0
            if best_idx >= 0:
                used_indices.add(best_idx)
                prev_hits = int(prev_tracks[best_idx].get("hits", 1))

            hits = min(self.confirm_hits + 5, prev_hits + 1)
            locked = False
            patch: np.ndarray | None = None
            crop_bbox: tuple[int, int, int, int] | None = None
            if (
                self.visual_lock
                and gray_frame is not None
                and hits >= self.confirm_hits
            ):
                patch, crop_bbox = _extract_car_patch(gray_frame, det["bbox"])
                locked = patch is not None

            next_tracks.append(
                {
                    "det": dict(det),
                    "miss": 0,
                    "hits": hits,
                    "locked": locked,
                    "patch": patch,
                    "crop_bbox": crop_bbox,
                }
            )

        for idx, trk in enumerate(prev_tracks):
            if idx in used_indices:
                continue
            prev_det = dict(trk["det"])
            tx, ty = prev_det["center"]

            replaced_nearby = any(
                _bbox_iou(prev_det["bbox"], d["bbox"]) >= 0.25
                or float(np.hypot(tx - d["center"][0], ty - d["center"][1])) < radius * 0.65
                for d in replacement_dets
            )
            if replaced_nearby:
                continue

            if retire_predicate is not None and retire_predicate(prev_det):
                continue

            vis_hold = False
            if (
                self.visual_lock
                and trk.get("locked")
                and gray_frame is not None
                and trk.get("patch") is not None
                and trk.get("crop_bbox") is not None
            ):
                sim = _measure_car_patch_similarity(
                    gray_frame, trk["patch"], trk["crop_bbox"], search_pad
                )
                if sim >= self.lock_sim_threshold:
                    vis_hold = True

            if vis_hold:
                prev_det["locked"] = True
                next_tracks.append(
                    {
                        "det": prev_det,
                        "miss": 0,
                        "hits": trk.get("hits", self.confirm_hits),
                        "locked": True,
                        "patch": trk.get("patch"),
                        "crop_bbox": trk.get("crop_bbox"),
                    }
                )
            else:
                next_miss = int(trk["miss"]) + 1
                if next_miss < unlock_frames:
                    prev_det["locked"] = bool(trk.get("locked", False))
                    next_tracks.append(
                        {
                            "det": prev_det,
                            "miss": next_miss,
                            "hits": trk.get("hits", 1),
                            "locked": bool(trk.get("locked", False)),
                            "patch": trk.get("patch"),
                            "crop_bbox": trk.get("crop_bbox"),
                        }
                    )

        return next_tracks

    def update(
        self,
        raw_eval: dict[str, Any],
        frame_width: int,
        frame: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Menghaluskan fluktuasi dan mengunci keberadaan mobil secara visual antar-frame."""
        if not self.visual_lock:
            for name in SLOT_NAMES:
                self._slot_locked[name] = False
                self._slot_locked_patch[name] = None
                self._slot_locked_bbox[name] = None
            for trk in (*self._car_tracks, *self._outside_area_tracks):
                trk["locked"] = False
                trk["patch"] = None
                trk["crop_bbox"] = None

        if self.hold_frames <= 1 and not self.visual_lock:
            return raw_eval

        gray_frame: np.ndarray | None = None
        if frame is not None and frame.size > 0:
            if self._frame_size is not None and self._frame_size != frame.shape[:2]:
                self.reset()
            self._frame_size = frame.shape[:2]
            gray_frame = (
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            )

        unlock_frames = max(1, self.hold_frames)
        search_pad = max(3, min(6, int(round(3.0 * max(1, frame_width) / 640.0))))

        # Pemetaan deteksi mentah terbaik per nama slot untuk mengambil patch mobil
        best_raw_det_for_slot: dict[str, dict[str, Any]] = {}
        for det in raw_eval["detections"]:
            for s in det.get("matched_slots", []):
                prev = best_raw_det_for_slot.get(s)
                if prev is None or det["conf"] > prev["conf"]:
                    best_raw_det_for_slot[s] = det

        # 1. Hysteresis + Visual Appearance Lock untuk 16 slot parkir
        smoothed_slots: dict[str, dict[str, Any]] = {}
        for name in SLOT_NAMES:
            raw_slot = raw_eval["slot_statuses"][name]
            is_raw_occ = raw_slot["status"] == "occupied"
            if is_raw_occ:
                self._slot_occ[name] = True
                self._slot_miss[name] = 0
                self._slot_hits[name] = min(self.confirm_hits + 5, self._slot_hits[name] + 1)
                self._slot_last_overlap[name] = float(raw_slot["overlap"])
                display_overlap = float(raw_slot["overlap"])
                slot_det = best_raw_det_for_slot.get(name)
                if slot_det is not None:
                    self._slot_last_det[name] = dict(slot_det)
                    if (
                        self.visual_lock
                        and gray_frame is not None
                        and self._slot_hits[name] >= self.confirm_hits
                    ):
                        patch, crop_bbox = _extract_car_patch(gray_frame, slot_det["bbox"])
                        if patch is not None and crop_bbox is not None:
                            self._slot_locked[name] = True
                            self._slot_locked_patch[name] = patch
                            self._slot_locked_bbox[name] = crop_bbox
            else:
                if self._slot_occ[name]:
                    vis_hold = False
                    if (
                        self.visual_lock
                        and self._slot_locked[name]
                        and gray_frame is not None
                        and self._slot_locked_patch[name] is not None
                        and self._slot_locked_bbox[name] is not None
                    ):
                        sim = _measure_car_patch_similarity(
                            gray_frame,
                            self._slot_locked_patch[name],
                            self._slot_locked_bbox[name],
                            search_pad,
                        )
                        if sim >= self.lock_sim_threshold:
                            vis_hold = True

                    if vis_hold:
                        self._slot_miss[name] = 0
                        display_overlap = max(
                            float(raw_slot["overlap"]), self._slot_last_overlap[name]
                        )
                    else:
                        self._slot_miss[name] += 1
                        slot_hold = (
                            max(unlock_frames, self.confirm_window)
                            if (self.visual_lock and not self._slot_locked[name] and self._slot_hits[name] < self.confirm_hits)
                            else unlock_frames
                        )
                        if self._slot_miss[name] < slot_hold:
                            display_overlap = max(
                                float(raw_slot["overlap"]), self._slot_last_overlap[name]
                            )
                        else:
                            self._unlock_slot(name)
                            self._slot_last_overlap[name] = float(raw_slot["overlap"])
                            display_overlap = float(raw_slot["overlap"])
                else:
                    self._slot_hits[name] = 0
                    self._slot_locked[name] = False
                    display_overlap = float(raw_slot["overlap"])

            smoothed_slots[name] = {
                "name": name,
                "status": "occupied" if self._slot_occ[name] else "empty",
                "overlap": display_overlap,
                "polygon": raw_slot["polygon"],
                "polygon_i32": raw_slot.get("polygon_i32"),
                "locked": bool(self._slot_locked[name]),
            }

        # 2. Promosikan deteksi berpusat di dalam slot occupied, lalu dedup per-slot (cegah kotak ganda Full+Zoom)
        promoted_dets: list[dict[str, Any]] = []
        for det in raw_eval["detections"]:
            det_copy = dict(det)
            det_copy["locked"] = False
            if not det_copy["matched_slots"]:
                cx, cy = det_copy["center"]
                for name in SLOT_NAMES:
                    if smoothed_slots[name]["status"] == "occupied":
                        poly = smoothed_slots[name]["polygon"]
                        if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
                            det_copy["matched_slots"] = [name]
                            det_copy["category"] = "in_slot"
                            break
            promoted_dets.append(det_copy)

        raw_in_slot_all = sorted(
            [d for d in promoted_dets if d["category"] == "in_slot"],
            key=lambda d: (float(d["conf"]), float(d["best_overlap"])),
            reverse=True,
        )
        raw_in_slot: list[dict[str, Any]] = []
        claimed_slots: set[str] = set()
        for det in raw_in_slot_all:
            unclaimed = [s for s in det.get("matched_slots", []) if s not in claimed_slots]
            if not unclaimed:
                continue
            det_clean = dict(det)
            det_clean["matched_slots"] = unclaimed
            raw_in_slot.append(det_clean)
            claimed_slots.update(unclaimed)

        raw_outside = [d for d in promoted_dets if d["category"] == "outside_slot"]
        raw_outside_area = [d for d in promoted_dets if d["category"] == "outside_area"]
        raw_dets = raw_in_slot + raw_outside

        # 3a. Kotak dalam slot terikat langsung ke status 16 slot (bebas saling tabrak radius antar-slot)
        updated_tracks: list[dict[str, Any]] = []
        covered_slots: set[str] = set()
        for det in raw_in_slot:
            matched = [s for s in det.get("matched_slots", []) if smoothed_slots[s]["status"] == "occupied"]
            if not matched:
                matched = list(det.get("matched_slots", []))
            det_slot = dict(det)
            det_slot["matched_slots"] = matched
            covered_slots.update(matched)
            updated_tracks.append(
                {
                    "det": det_slot,
                    "miss": 0,
                    "hits": self.confirm_hits,
                    "locked": any(self._slot_locked[s] for s in matched),
                    "patch": None,
                    "crop_bbox": None,
                }
            )

        for name in SLOT_NAMES:
            if (
                smoothed_slots[name]["status"] == "occupied"
                and name not in covered_slots
                and self._slot_last_det[name] is not None
            ):
                restored_det = dict(self._slot_last_det[name])
                orig_matched = [
                    s
                    for s in restored_det.get("matched_slots", [name])
                    if smoothed_slots[s]["status"] == "occupied" and s not in covered_slots
                ]
                restored_det["matched_slots"] = orig_matched if orig_matched else [name]
                restored_det["category"] = "in_slot"
                restored_det["locked"] = bool(self._slot_locked[name])
                covered_slots.update(restored_det["matched_slots"])
                updated_tracks.append(
                    {
                        "det": restored_det,
                        "miss": 0,
                        "hits": self._slot_hits[name],
                        "locked": bool(self._slot_locked[name]),
                        "patch": self._slot_locked_patch[name],
                        "crop_bbox": self._slot_locked_bbox[name],
                    }
                )

        # 3b. Pelacakan jarak pusat + kunci visual khusus kendaraan di luar slot (outside_slot)
        prev_outside_tracks = [
            trk for trk in self._car_tracks if trk["det"]["category"] == "outside_slot"
        ]
        radius = self.match_radius_px * max(0.5, frame_width / 640.0)
        updated_tracks.extend(
            self._update_free_tracks(
                prev_tracks=prev_outside_tracks,
                current_dets=raw_outside,
                replacement_dets=raw_dets,
                gray_frame=gray_frame,
                radius=radius,
                unlock_frames=unlock_frames,
                search_pad=search_pad,
                retire_predicate=lambda d: any(
                    smoothed_slots[name]["status"] == "occupied"
                    and cv2.pointPolygonTest(
                        smoothed_slots[name]["polygon"],
                        (float(d["center"][0]), float(d["center"][1])),
                        False,
                    )
                    >= 0
                    for name in SLOT_NAMES
                ),
            )
        )

        # 3c. Pelacakan anti-kedip + kunci visual terpisah untuk kendaraan di luar area (outside_area)
        monitoring_poly = raw_eval.get("monitoring_poly")
        self._outside_area_tracks = self._update_free_tracks(
            prev_tracks=self._outside_area_tracks,
            current_dets=raw_outside_area,
            replacement_dets=promoted_dets,
            gray_frame=gray_frame,
            radius=radius,
            unlock_frames=unlock_frames,
            search_pad=search_pad,
            retire_predicate=(
                (
                    lambda d: cv2.pointPolygonTest(
                        monitoring_poly,
                        (float(d["center"][0]), float(d["center"][1])),
                        False,
                    )
                    >= 0
                )
                if monitoring_poly is not None
                else None
            ),
        )

        self._car_tracks = updated_tracks
        active_dets = [trk["det"] for trk in self._car_tracks] + [
            trk["det"] for trk in self._outside_area_tracks
        ]

        occupied_count = sum(
            1 for item in smoothed_slots.values() if item["status"] == "occupied"
        )
        total_slots = len(SLOT_NAMES)
        empty_count = total_slots - occupied_count
        occupancy_rate = (occupied_count / total_slots) * 100.0 if total_slots else 0.0
        outside_cars = sum(1 for d in active_dets if d["category"] == "outside_slot")
        in_slot_cars = occupied_count

        return {
            "slot_statuses": smoothed_slots,
            "monitoring_poly": raw_eval["monitoring_poly"],
            "monitoring_poly_i32": raw_eval.get("monitoring_poly_i32"),
            "detections": active_dets,
            "total_slots": total_slots,
            "occupied_count": occupied_count,
            "empty_count": empty_count,
            "occupancy_rate": occupancy_rate,
            "outside_cars": outside_cars,
            "in_slot_cars": in_slot_cars,
            "cars_in_area": in_slot_cars + outside_cars,
        }
