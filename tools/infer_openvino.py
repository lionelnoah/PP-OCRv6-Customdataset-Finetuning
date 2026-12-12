#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-End OpenVINO Production Inference Pipeline for Keyboard Smart Clicking (Final V2).
Workflow:
  Camera Input (BGR)
  -> OpenVINO DB Detection ([1, 3, 800, 800])
  -> Adaptive DBPostProcess (thresh=0.30, box_thresh=0.45, unclip_ratio=1.15, flat-symbol vertical unclip compensation)
  -> Row-Baseline Aligned Context Crop (preserving vertical baseline offset for '_', '-', '—', '.')
  -> OpenVINO PP-OCRv6 Recognition ([1, 3, 48, 160], T=20 temporal steps)
  -> CTC Greedy Decoding + Whitelist-Gated Non-Blank Peak Recovery + Row-Relative Geometric Calibration
  -> Scale-Invariant & Topology-Adaptive Keycap Post-Processing (Dual Intrinsic Reference Frame):
       1. merge_split_zhongying_boxes ('中'/'英' -> '中英')
       2. filter_keycap_superscripts_and_noise (min_conf=0.50 + superscript/T9/mic/top-toolbar icon suppression)
       3. normalize_keycap_boxes (scale-invariant spacebar merge + flat symbol restoration + halo clamping)
  -> Output: Key Text, Confidence, Bounding Polygon, and Center Click Coordinates (cx, cy)
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import cv2
import openvino as ov
from shapely.geometry import Polygon
import pyclipper


# ==============================================================================
# 1. Special Symbol & Whitelist Constants (Aligned with keyboard_dict.txt)
# ==============================================================================
PUNCT_PEAK_WHITELIST = set(".,。，、:;'\"‘’“”-—_…·()")

ICON_ALIAS_MAP = {
    "<del>": "⌫",        # U+232B Backspace/Delete key
    "<backspace>": "⌫",
    "<shift>": "⇧",      # U+21E7 Shift/Caps key
    "<caps>": "⇧",
    "<enter>": "↵",      # U+21B5 Enter/Return key
    "<return>": "↵",
    "<space>": "␣",      # U+2423 Space key tray
    "<down>": "∨",       # U+2228 Hide/Dropdown key
    "<hide>": "∨",
    "<close>": "✕",      # U+2715 Close/Clear key
    "<clear>": "✕",
    "<mic>": "🎤",       # U+1F3A4 Microphone key
}


# ==============================================================================
# 2. Standalone DBPostProcess (Zero PaddlePaddle Dependency, Pure NumPy/OpenCV)
# ==============================================================================
class StandaloneDBPostProcess:
    """
    Differentiable Binarization (DB) post-processing with adaptive unclip_ratio
    for small isolated punctuation marks and vertical compensation for horizontal flat symbols.
    """

    def __init__(
        self,
        thresh=0.30,
        box_thresh=0.45,
        max_candidates=1000,
        unclip_ratio=1.15,
        min_size=3,
    ):
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.max_candidates = max_candidates
        self.unclip_ratio = unclip_ratio
        self.min_size = min_size

    def unclip(self, box, unclip_ratio):
        poly = Polygon(box)
        if poly.length <= 0 or poly.area <= 0:
            return []
        distance = poly.area * unclip_ratio / poly.length
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        return offset.Execute(distance)

    def get_mini_boxes(self, contour):
        bounding_box = cv2.minAreaRect(contour)
        points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda x: x[0])

        if points[1][1] > points[0][1]:
            index_1, index_4 = 0, 1
        else:
            index_1, index_4 = 1, 0
        if points[3][1] > points[2][1]:
            index_2, index_3 = 2, 3
        else:
            index_2, index_3 = 3, 2

        box = [points[index_1], points[index_2], points[index_3], points[index_4]]
        return box, min(bounding_box[1])

    def box_score_fast(self, bitmap, _box):
        h, w = bitmap.shape[:2]
        box = _box.copy()
        xmin = np.clip(np.floor(box[:, 0].min()).astype("int32"), 0, w - 1)
        xmax = np.clip(np.ceil(box[:, 0].max()).astype("int32"), 0, w - 1)
        ymin = np.clip(np.floor(box[:, 1].min()).astype("int32"), 0, h - 1)
        ymax = np.clip(np.ceil(box[:, 1].max()).astype("int32"), 0, h - 1)

        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        box[:, 0] = box[:, 0] - xmin
        box[:, 1] = box[:, 1] - ymin
        cv2.fillPoly(mask, box.reshape(1, -1, 2).astype("int32"), 1)
        return cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0]

    def __call__(self, pred_tensor, src_h, src_w):
        """
        pred_tensor: OpenVINO output ndarray of shape [1, 1, H_net, W_net]
        Returns: list of 4-point boxes in original image coordinates (int32)
        """
        pred = pred_tensor[0, 0, :, :]
        bitmap = pred > self.thresh
        height, width = bitmap.shape

        outs = cv2.findContours(
            (bitmap * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = outs[1] if len(outs) == 3 else outs[0]
        num_contours = min(len(contours), self.max_candidates)

        boxes = []
        for index in range(num_contours):
            contour = contours[index]
            points, sside = self.get_mini_boxes(contour)
            points = np.array(points)
            w_rect = float(points[:, 0].max() - points[:, 0].min())
            h_rect = float(points[:, 1].max() - points[:, 1].min())
            is_horiz_flat = (w_rect / max(h_rect, 1.0) >= 2.0) and (w_rect >= 12.0)
            if sside < (2.0 if is_horiz_flat else self.min_size):
                continue

            score = self.box_score_fast(pred, points.reshape(-1, 2))
            if self.box_thresh > score:
                continue

            rect = cv2.minAreaRect(contour)
            lside = max(rect[1])
            eff_unclip_ratio = (
                min(self.unclip_ratio, 0.90)
                if (sside < 24 and lside < 28)
                else self.unclip_ratio
            )

            box = self.unclip(points, eff_unclip_ratio)
            if len(box) != 1:
                continue
            box = np.array(box).reshape(-1, 1, 2)
            box, sside = self.get_mini_boxes(box)
            min_sside_post = self.min_size if is_horiz_flat else (self.min_size + 2)
            if sside < min_sside_post:
                continue
            box = np.array(box, dtype=np.float32)
            if is_horiz_flat and sside < (self.min_size + 2):
                h_box = float(box[:, 1].max() - box[:, 1].min())
                if h_box < 8.0:
                    pad_y = max(1.5, 0.5 * (8.0 - h_box))
                    cy_box = 0.5 * float(box[:, 1].min() + box[:, 1].max())
                    for k_pt in range(len(box)):
                        if box[k_pt, 1] < cy_box:
                            box[k_pt, 1] -= pad_y
                        else:
                            box[k_pt, 1] += pad_y

            box[:, 0] = np.clip(np.round(box[:, 0] / width * src_w), 0, src_w)
            box[:, 1] = np.clip(np.round(box[:, 1] / height * src_h), 0, src_h)
            boxes.append(box.astype("int32"))

        return boxes


# ==============================================================================
# 3. Dual Intrinsic Geometry Reference, Row-Baseline Cropping & Post-Processing
# ==============================================================================
def _compute_keyboard_geometry(preds):
    """
    Computes Dual Intrinsic Reference Frame from detected candidate predictions:
      1. Global active keyboard span: (x_min, x_max, y_min, y_max, w_kb, h_kb)
         with normalized coordinate helpers u(x) and v(y) in [0, 1].
      2. Local single-key unit dimensions: (w_key, h_key) and scale factor S
         with scale-adaptive pixel helper px(val).
    """
    if preds is None or len(preds) == 0:
        return {
            "x_min": 0.0,
            "x_max": 1020.0,
            "y_min": 0.0,
            "y_max": 700.0,
            "w_kb": 1020.0,
            "h_kb": 700.0,
            "w_key": 40.0,
            "h_key": 55.0,
            "s": 1.0,
            "u": lambda x: float(x) / 1020.0,
            "v": lambda y: float(y) / 700.0,
            "px": lambda val: max(3, int(round(val))),
        }

    x0s, y0s, x1s, y1s = [], [], [], []
    std_ws, std_hs = [], []
    for p in preds:
        pts = np.array(p["points"] if isinstance(p, dict) else p, dtype=np.float32)
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
        x0s.append(x0)
        y0s.append(y0)
        x1s.append(x1)
        y1s.append(y1)
        t = p.get("text", "") if isinstance(p, dict) else ""
        if w / h < 2.1 and h / w < 2.4:
            if not t or (len(t) == 1 and t not in {"␣", "_", "—", "-", "…", ",", "."}):
                std_ws.append(w)
                std_hs.append(h)

    x_min, x_max = min(x0s), max(x1s)
    y_min, y_max = min(y0s), max(y1s)
    w_kb = max(1.0, x_max - x_min)
    h_kb = max(1.0, y_max - y_min)

    if len(std_ws) >= 3:
        w_key = float(np.median(std_ws))
        h_key = float(np.median(std_hs))
    else:
        all_ws = [x1 - x0 for x0, x1 in zip(x0s, x1s)]
        all_hs = [y1 - y0 for y0, y1 in zip(y0s, y1s)]
        w_key = float(np.median(all_ws)) if all_ws else 40.0
        h_key = float(np.median(all_hs)) if all_hs else 55.0

    if len(preds) >= 6 and w_kb >= 200.0:
        s_raw = w_kb / 1020.0
        if 0.88 <= s_raw <= 1.12:
            s = 1.0
        else:
            s = float(np.clip(s_raw, 0.35, 3.0))
    else:
        s = float(np.clip(h_key / 55.0, 0.35, 3.0))

    return {
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "w_kb": w_kb,
        "h_kb": h_kb,
        "w_key": w_key,
        "h_key": h_key,
        "s": s,
        "u": lambda x: (float(x) - x_min) / w_kb,
        "v": lambda y: (float(y) - y_min) / h_kb,
        "px": lambda val: max(3, int(round(val * s))),
    }


def _compute_box_row_baselines(boxes):
    """
    Clusters raw detected boxes into horizontal keyboard rows and returns
    per-box peer row baseline metadata: list of dicts with
    {'row_cy': float, 'row_h': float, 'has_peers': bool, 'is_bottom_row': bool, 'w_key': float, 's': float}.
    """
    n = len(boxes)
    if n == 0:
        return []
    geom = _compute_keyboard_geometry(boxes)
    h_key = geom["h_key"]
    w_key = geom["w_key"]
    s = geom["s"]
    px = geom["px"]

    rects = []
    for idx, b in enumerate(boxes):
        pts = np.array(b["points"] if isinstance(b, dict) else b, dtype=np.float32)
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
        rects.append((idx, x0, y0, x1, y1, w, h, 0.5 * (x0 + x1), 0.5 * (y0 + y1)))

    sorted_rects = sorted(rects, key=lambda r: r[8])
    rows = []
    row_tol = max(px(22), 0.48 * h_key)
    for r in sorted_rects:
        if not rows or abs(r[8] - np.mean([x[8] for x in rows[-1]])) > row_tol:
            rows.append([r])
        else:
            rows[-1].append(r)

    max_row_cy = max(np.mean([x[8] for x in row]) for row in rows)
    out_meta = [None] * n
    for row in rows:
        mean_cy = float(np.mean([x[8] for x in row]))
        is_bot = abs(mean_cy - max_row_cy) <= 0.35 * h_key
        # Standard upright peer keys in this row (exclude ultra-flat strokes and wide spacebars)
        peers = [
            x
            for x in row
            if x[6] >= px(32) and (x[5] / x[6]) < 2.0 and x[5] <= 2.2 * w_key
        ]
        if len(peers) >= 3:
            row_cy = float(np.median([x[8] for x in peers]))
            row_h = float(np.median([x[6] for x in peers]))
            has_peers = True
        elif len(row) >= 3:
            row_cy = float(np.median([x[8] for x in row]))
            row_h = float(np.median([x[6] for x in row]))
            has_peers = True
        else:
            row_cy = mean_cy
            row_h = h_key
            has_peers = False

        for r in row:
            out_meta[r[0]] = {
                "row_cy": row_cy,
                "row_h": max(row_h, float(px(36))),
                "has_peers": has_peers,
                "is_bottom_row": is_bot,
                "w_key": w_key,
                "h_key": h_key,
                "s": s,
            }
    return out_meta


def get_rotate_crop_image(img, points, row_meta=None):
    """
    Perspective crop of a 4-point polygon.
    - Expands by +1px outward when min(w, h) < 28px to protect edge strokes of tiny punctuation.
    - When row_meta is provided with align_row=True on flat/short boxes (W/H >= 1.8 or H < px(30)),
      aligns the vertical sampling window with the peer keyboard row centerline Y_row so bottom-aligned
      '_' and '.' remain in the lower portion of the crop while '-' and '—' stay centered.
    - Never rotates 90 degrees even when h / w >= 1.5.
    """
    points = np.array(points, dtype=np.float32).copy()
    h_img, w_img = img.shape[:2]
    img_crop_width = int(
        max(
            np.linalg.norm(points[0] - points[1]),
            np.linalg.norm(points[2] - points[3]),
        )
    )
    img_crop_height = int(
        max(
            np.linalg.norm(points[0] - points[3]),
            np.linalg.norm(points[1] - points[2]),
        )
    )

    if row_meta is not None and row_meta.get("align_row", False):
        s = row_meta.get("s", 1.0)
        px = lambda v: max(3, int(round(v * s)))
        if (img_crop_width / max(img_crop_height, 1) >= 1.8) or (img_crop_height < px(30)):
            x0, y0 = float(points[:, 0].min()), float(points[:, 1].min())
            x1, y1 = float(points[:, 0].max()), float(points[:, 1].max())
            h_ctx = float(np.clip(row_meta.get("row_h", px(46)), px(36), px(50)))
            if row_meta.get("has_peers", False):
                r_cy = float(row_meta["row_cy"])
                ny0 = min(y0 - 2.0, r_cy - 0.5 * h_ctx)
                ny1 = max(y1 + 2.0, r_cy + 0.5 * h_ctx)
            else:
                cy_box = 0.5 * (y0 + y1)
                ny0 = cy_box - 0.5 * max(img_crop_height + 6.0, min(px(36), img_crop_width * 0.75))
                ny1 = cy_box + 0.5 * max(img_crop_height + 6.0, min(px(36), img_crop_width * 0.75))
            nx0, nx1 = x0, x1
            if (x1 - x0) < px(28):
                cx_box = 0.5 * (x0 + x1)
                half_w = 0.5 * max(x1 - x0 + 4.0, float(px(32)))
                nx0, nx1 = cx_box - half_w, cx_box + half_w
            nx0 = float(np.clip(round(nx0), 0, w_img - 2))
            nx1 = float(np.clip(round(nx1), nx0 + 2, w_img - 1))
            ny0 = float(np.clip(round(ny0), 0, h_img - 2))
            ny1 = float(np.clip(round(ny1), ny0 + 2, h_img - 1))
            points = np.array(
                [[nx0, ny0], [nx1, ny0], [nx1, ny1], [nx0, ny1]], dtype=np.float32
            )
            img_crop_width = int(nx1 - nx0)
            img_crop_height = int(ny1 - ny0)

    if min(img_crop_width, img_crop_height) < 28:
        cx = np.mean(points[:, 0])
        cy = np.mean(points[:, 1])
        for i in range(4):
            points[i, 0] = np.clip(
                points[i, 0] + (1.0 if points[i, 0] >= cx else -1.0), 0, w_img - 1
            )
            points[i, 1] = np.clip(
                points[i, 1] + (1.0 if points[i, 1] >= cy else -1.0), 0, h_img - 1
            )
        img_crop_width += 2
        img_crop_height += 2
    img_crop_width = max(2, img_crop_width)
    img_crop_height = max(2, img_crop_height)
    pts_std = np.float32(
        [
            [0, 0],
            [img_crop_width, 0],
            [img_crop_width, img_crop_height],
            [0, img_crop_height],
        ]
    )
    M = cv2.getPerspectiveTransform(points, pts_std)
    dst_img = cv2.warpPerspective(
        img,
        M,
        (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    return dst_img


def calibrate_flat_and_dot_symbol(text, conf, img_bgr, box_pts, row_meta, rec_predict_fn=None):
    """
    Calibrates ultra-flat horizontal symbols ('-', '_', '—', '——') and baseline-sensitive
    dot punctuation ('.' vs '·') using row-relative vertical center offset (dy_row = cy_ink - Y_row)
    and horizontal ink span ratio (rw = w_ink / W_key).
    """
    if not text or row_meta is None:
        return text, conf
    if text not in {"-", "_", "—", "——", ".", "·"}:
        return text, conf

    pts = np.array(box_pts, dtype=np.float32)
    h_img, w_img = img_bgr.shape[:2]
    x0 = max(0, int(np.floor(pts[:, 0].min())))
    y0 = max(0, int(np.floor(pts[:, 1].min())))
    x1 = min(w_img, int(np.ceil(pts[:, 0].max())))
    y1 = min(h_img, int(np.ceil(pts[:, 1].max())))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return text, conf

    patch = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    bg = float(np.median(patch))
    mask = np.abs(patch.astype(np.float32) - bg) > 20.0
    ys, xs = np.where(mask)
    if len(ys) >= 3:
        cy_ink = y0 + float(np.mean(ys))
        w_ink = float(xs.max() - xs.min() + 1)
        h_ink = float(ys.max() - ys.min() + 1)
        rel_y_in_box = float(np.mean(ys)) / max(1.0, float(y1 - y0))
    else:
        cy_ink = 0.5 * (y0 + y1)
        w_ink = float(x1 - x0)
        h_ink = float(y1 - y0)
        rel_y_in_box = 0.5

    row_cy = float(row_meta.get("row_cy", cy_ink))
    row_h = max(1.0, float(row_meta.get("row_h", 50.0)))
    w_key = max(1.0, float(row_meta.get("w_key", 40.0)))
    s = float(row_meta.get("s", 1.0))
    has_peers = bool(row_meta.get("has_peers", False))
    is_bot_row = bool(row_meta.get("is_bottom_row", False))

    dy_norm = (cy_ink - row_cy) / row_h
    rw = w_ink / w_key

    # 1. Calibrate flat horizontal symbols: {'-', '_', '—', '——'}
    if text in {"-", "_", "—", "——"} and w_ink >= max(6.0, 8.0 * s) and h_ink <= max(20.0, 22.0 * s):
        if has_peers:
            if dy_norm >= 0.20:
                return "_", max(conf, 0.95)
            elif dy_norm <= 0.14:
                if w_ink >= 85.0 * s or rw >= 2.20:
                    return "——", max(conf, 0.95)
                elif w_ink >= 38.0 * s or rw >= 1.05:
                    return "—", max(conf, 0.95)
                else:
                    return "-", max(conf, 0.95)
        else:
            if rel_y_in_box >= 0.66:
                return "_", max(conf, 0.92)
            elif w_ink >= 85.0 * s or rw >= 2.20:
                return "——", max(conf, 0.92)
            elif w_ink >= 38.0 * s or rw >= 1.05:
                return "—", max(conf, 0.92)

    # 2. Calibrate baseline-sensitive dot punctuation: {'.', '·'}
    if text in {".", "·"} and w_ink <= max(15.0, 16.0 * s) and h_ink <= max(16.0, 17.0 * s):
        if rec_predict_fn is not None and has_peers:
            aligned_meta = dict(row_meta, align_row=True)
            aligned_crop = get_rotate_crop_image(img_bgr, box_pts, row_meta=aligned_meta)
            if aligned_crop.size > 0 and aligned_crop.shape[0] >= 4 and aligned_crop.shape[1] >= 4:
                t_al, c_al = rec_predict_fn(aligned_crop)
                if t_al in {".", "·"} and c_al >= 0.85:
                    text, conf = t_al, c_al
        if is_bot_row and dy_norm >= 0.05:
            return ".", max(conf, 0.95)

    return text, conf


def merge_split_zhongying_boxes(preds):
    """
    Scale-invariant merging of vertically or horizontally split '中' / '英' sub-boxes
    that belong to a single unified '中英' toggle keycap.
    """
    n = len(preds)
    if n < 2:
        return preds
    geom = _compute_keyboard_geometry(preds)
    w_key = geom["w_key"]
    h_key = geom["h_key"]
    px = geom["px"]

    used = set()
    merged_preds = []
    zy_set = {"中", "英", "中英"}

    for i in range(n):
        if i in used:
            continue
        pi = preds[i]
        ti = pi["text"]
        if ti not in zy_set:
            merged_preds.append(pi)
            continue

        pts_i = np.array(pi["points"], dtype=np.int32)
        xi0, yi0 = int(pts_i[:, 0].min()), int(pts_i[:, 1].min())
        xi1, yi1 = int(pts_i[:, 0].max()), int(pts_i[:, 1].max())
        wi, hi = max(1, xi1 - xi0), max(1, yi1 - yi0)

        partner = -1
        for j in range(i + 1, n):
            if j in used:
                continue
            pj = preds[j]
            tj = pj["text"]
            if tj not in zy_set:
                continue
            pts_j = np.array(pj["points"], dtype=np.int32)
            xj0, yj0 = int(pts_j[:, 0].min()), int(pts_j[:, 1].min())
            xj1, yj1 = int(pts_j[:, 0].max()), int(pts_j[:, 1].max())
            wj, hj = max(1, xj1 - xj0), max(1, yj1 - yj0)

            x_overlap = max(0, min(xi1, xj1) - max(xi0, xj0)) / float(min(wi, wj))
            y_gap = max(0, max(yi0, yj0) - min(yi1, yj1))
            union_w = max(xi1, xj1) - min(xi0, xj0)
            union_h = max(yi1, yj1) - min(yi0, yj0)

            y_overlap = max(0, min(yi1, yj1) - max(yi0, yj0)) / float(min(hi, hj))
            x_gap = max(0, max(xi0, xj0) - min(xi1, xj1))

            # Vertically stacked inside one keycap
            if (
                x_overlap >= 0.60
                and y_gap <= px(12)
                and union_h <= px(110)
                and union_w <= px(105)
            ):
                partner = j
                break
            # Horizontally adjacent inside one keycap
            if (
                y_overlap >= 0.60
                and x_gap <= px(10)
                and union_w <= px(100)
                and union_h <= px(100)
            ):
                partner = j
                break

        if partner >= 0:
            used.add(i)
            used.add(partner)
            pj = preds[partner]
            pts_j = np.array(pj["points"], dtype=np.int32)
            mx0 = int(min(xi0, pts_j[:, 0].min()))
            my0 = int(min(yi0, pts_j[:, 1].min()))
            mx1 = int(max(xi1, pts_j[:, 0].max()))
            my1 = int(max(yi1, pts_j[:, 1].max()))
            mcx = int((mx0 + mx1) / 2)
            mcy = int((my0 + my1) / 2)
            merged_preds.append(
                {
                    "points": [[mx0, my0], [mx1, my0], [mx1, my1], [mx0, my1]],
                    "center": (mcx, mcy),
                    "text": "中英",
                    "confidence": round(max(pi["confidence"], pj["confidence"]), 4),
                }
            )
        else:
            merged_preds.append(pi)

    return merged_preds


def normalize_keycap_boxes(preds):
    """
    Scale-invariant and topology-adaptive geometry normalization for keycap bounding boxes:
    1. Merges/restores pinched bottom-row spacebar ('␣') bracket fragments using neighbor key anchoring
       and normalized horizontal coordinates u(x).
    2. Expands/aligns flat symbols ('∨', '*', '-', '_', '—', '——', '…') using scale factor S = px(val).
    3. Clamps oversized halo boxes on small punctuation (',', '。', '"', '|', bottom-row 'A'/'B'/'C').
    """
    if not preds:
        return preds

    geom = _compute_keyboard_geometry(preds)
    x_min = geom["x_min"]
    w_kb = geom["w_kb"]
    u = geom["u"]
    v = geom["v"]
    px = geom["px"]

    all_pts = [np.array(p["points"], dtype=np.int32) for p in preds]
    max_y1 = max(int(pts[:, 1].max()) for pts in all_pts)

    left_comma_x1 = None
    right_period_x0 = None
    bot_cn_period_h = None
    for p, pts in zip(preds, all_pts):
        x0, y0, x1, y1 = (
            int(pts[:, 0].min()),
            int(pts[:, 1].min()),
            int(pts[:, 0].max()),
            int(pts[:, 1].max()),
        )
        if y0 >= max_y1 - px(180):
            if p["text"] in {",", "，"} and 0.12 <= u(x0) <= 0.43:
                left_comma_x1 = x1
            elif p["text"] in {".", "。"} and 0.56 <= u(x0) <= 0.85:
                right_period_x0 = x0
                if p["text"] == "。":
                    bot_cn_period_h = y1 - y0

    sb_indices = []
    for idx, (p, pts) in enumerate(zip(preds, all_pts)):
        x0, y0, x1, y1 = (
            int(pts[:, 0].min()),
            int(pts[:, 1].min()),
            int(pts[:, 0].max()),
            int(pts[:, 1].max()),
        )
        w, h = x1 - x0, y1 - y0
        in_horiz_span = 0.41 <= u(x0) and u(x1) <= 0.65
        if left_comma_x1 is not None and right_period_x0 is not None:
            in_horiz_span = in_horiz_span or (
                x0 >= left_comma_x1 and x1 <= right_period_x0
            )
        if y0 >= max_y1 - px(175) and in_horiz_span and h <= px(42):
            if p["text"] in {"␣", "L", "J", "，", ","} and w <= px(110):
                sb_indices.append(idx)
            elif (
                p["text"] in {"O", "U"}
                and y0 >= max_y1 - px(48)
                and h <= px(38)
                and w <= px(75)
            ):
                sb_indices.append(idx)

    out = []
    used = set()
    if len(sb_indices) >= 2:
        used.update(sb_indices)
        xs0 = [int(all_pts[i][:, 0].min()) for i in sb_indices]
        ys0 = [int(all_pts[i][:, 1].min()) for i in sb_indices]
        xs1 = [int(all_pts[i][:, 0].max()) for i in sb_indices]
        ys1 = [int(all_pts[i][:, 1].max()) for i in sb_indices]
        mx0, my0 = min(xs0), min(ys0) - px(4)
        mx1, my1 = max(xs1), max(ys1) + px(4)
        out.append(
            {
                "points": [[mx0, my0], [mx1, my0], [mx1, my1], [mx0, my1]],
                "center": ((mx0 + mx1) // 2, (my0 + my1) // 2),
                "text": "␣",
                "confidence": round(max(preds[i]["confidence"] for i in sb_indices), 4),
            }
        )
    elif (
        len(sb_indices) == 1
        and left_comma_x1 is not None
        and right_period_x0 is not None
    ):
        i = sb_indices[0]
        pts = all_pts[i]
        x0, y0, x1, y1 = (
            int(pts[:, 0].min()),
            int(pts[:, 1].min()),
            int(pts[:, 0].max()),
            int(pts[:, 1].max()),
        )
        if (x1 - x0) < px(60):
            used.add(i)
            mx0 = max(int(round(x_min + 0.445 * w_kb)), left_comma_x1 + px(95))
            mx1 = min(int(round(x_min + 0.624 * w_kb)), right_period_x0 - px(90))
            if mx1 - mx0 < px(110):
                mx0 = int(round(x_min + 0.447 * w_kb))
                mx1 = int(round(x_min + 0.572 * w_kb))
            my0, my1 = y0 - px(5), y1 + px(5)
            out.append(
                {
                    "points": [[mx0, my0], [mx1, my0], [mx1, my1], [mx0, my1]],
                    "center": ((mx0 + mx1) // 2, (my0 + my1) // 2),
                    "text": "␣",
                    "confidence": preds[i]["confidence"],
                }
            )

    for idx, p in enumerate(preds):
        if idx in used:
            continue
        pts = all_pts[idx]
        x0, y0, x1, y1 = (
            int(pts[:, 0].min()),
            int(pts[:, 1].min()),
            int(pts[:, 0].max()),
            int(pts[:, 1].max()),
        )
        w, h = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        t = p["text"]
        nw, nh = w, h

        if (
            t == "∨"
            and (u(cx) >= 0.82 or u(cx) <= 0.18)
            and (w < px(46) or h < px(36))
        ):
            nw, nh = max(w, px(48)), max(h, px(38))
        elif t == "*" and (w < px(36) or h < px(36)):
            nw, nh = max(w, px(38)), max(h, px(38))
        elif t == "-":
            if px(36) <= w <= px(38) and px(31) <= h <= px(33):
                nw, nh = max(w, px(42)), max(h, px(42))
            elif w < px(36) or h < px(35):
                nw, nh = max(w, px(38)), max(h, px(35))
        elif t == "_":
            if h > px(38) and w >= px(54):
                nw, nh = min(w, px(52)), px(30)
            elif w < px(44) or h < px(32):
                nw, nh = max(w, px(46)), max(h, px(33))
        elif t in {"—", "——"} and h < px(32):
            nw, nh = w, max(h, px(33))
        elif t == "…" and w >= px(32) and y0 < max_y1 - px(55):
            if h > px(35):
                cy = cy + 0.25 * (h - px(26))
                nw, nh = min(w, px(54)), px(26)
            elif h < px(26):
                nw, nh = w, px(26)
        elif t in {",", "，", "。"}:
            if (
                t == ","
                and y0 >= max_y1 - px(175)
                and bot_cn_period_h is not None
                and px(39) <= h <= px(41)
                and w <= px(36)
            ):
                p = dict(p, text="，")
                t = "，"
            if (
                t in {",", "，"}
                and y0 >= max_y1 - px(175)
                and (
                    (bot_cn_period_h is not None and bot_cn_period_h <= px(25) and h > px(30))
                    or (t == "，" and 0.22 <= u(x0) <= 0.26 and h >= px(34))
                )
            ):
                nw, nh = min(w, px(24)), min(h, px(26))
            elif w > px(42) or h >= px(40):
                nw, nh = min(w, px(30)), min(h, px(32))
        elif t == '"' and h > px(46):
            nw, nh = min(w, px(38)), px(34)
            cy = y0 + nh / 2.0 + px(2)
        elif t == "|" and h > px(70):
            nw, nh = w, px(62)
        elif t in {"A", "B", "C"} and y0 >= max_y1 - px(95) and (w > px(44) or h > px(48)):
            nw, nh = min(w, px(38)), min(h, px(40))

        if (nw, nh) != (w, h):
            nx0, ny0 = int(round(cx - nw / 2.0)), int(round(cy - nh / 2.0))
            nx1, ny1 = int(round(cx + nw / 2.0)), int(round(cy + nh / 2.0))
            p = dict(
                p,
                points=[[nx0, ny0], [nx1, ny0], [nx1, ny1], [nx0, ny1]],
                center=(int(round(cx)), int(round(cy))),
            )

        out.append(p)
    return out


def filter_keycap_superscripts_and_noise(preds, min_conf=0.48):
    """
    Scale-invariant and topology-adaptive post-processing filter (zero ground-truth knowledge):
    1. Rejects empty or low-confidence (<0.48) false detections on icons/noise (after rescuing
       pinched bottom-edge spacebar bracket fragments).
    2. Suppresses non-target top-toolbar single-character icon false positives sitting above the
       first full keyboard row (retaining the right-most collapse button '∨'/'✕' and multi-char headers).
    3. Suppresses secondary keycap superscripts sitting directly above a main key within the same keycap.
    4. Suppresses 9-grid secondary letter sub-labels ('ABC'..'WXYZ') sitting directly below a main digit ('1'..'9').
    5. Suppresses spacebar microphone icons sitting inside/above the bottom spacebar keycap.
    """
    if preds:
        geom_pre = _compute_keyboard_geometry(preds)
        u_pre = geom_pre["u"]
        px_pre = geom_pre["px"]
        max_y1_pre = max(
            int(np.array(p["points"], dtype=np.int32)[:, 1].max()) for p in preds
        )
        sb_cands = []
        for idx, p in enumerate(preds):
            if p.get("text") in {"␣", "L", "J", "O", "U"} and p.get("confidence", 0.0) >= 0.35:
                pts = np.array(p["points"], dtype=np.int32)
                x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
                x1, y1 = int(pts[:, 0].max()), int(pts[:, 1].max())
                if (
                    y0 >= max_y1_pre - px_pre(48)
                    and 0.41 <= u_pre(x0)
                    and u_pre(x1) <= 0.65
                    and (y1 - y0) <= px_pre(38)
                ):
                    sb_cands.append(idx)
        if len(sb_cands) >= 2:
            preds = [
                dict(p, confidence=max(p.get("confidence", 0.0), 0.85))
                if idx in sb_cands
                else p
                for idx, p in enumerate(preds)
            ]

    valid = [p for p in preds if p.get("text") and p.get("confidence", 0.0) >= min_conf]
    n = len(valid)
    if n == 0:
        return valid

    geom = _compute_keyboard_geometry(valid)
    u = geom["u"]
    v = geom["v"]
    px = geom["px"]
    h_key = geom["h_key"]

    t9_sublabels = {"ABC", "DEF", "GHI", "JKL", "MNO", "PQRS", "TUV", "WXYZ", "2。O"}
    digits = set("1234567890")

    boxes = []
    for p in valid:
        pts = np.array(p["points"], dtype=np.int32)
        x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
        x1, y1 = int(pts[:, 0].max()), int(pts[:, 1].max())
        boxes.append(
            (
                x0,
                y0,
                x1,
                y1,
                max(1, x1 - x0),
                max(1, y1 - y0),
                (x0 + x1) / 2.0,
                (y0 + y1) / 2.0,
            )
        )

    # Row clustering for top-toolbar icon suppression
    indexed_boxes = sorted(enumerate(boxes), key=lambda item: item[1][7])
    rows = []
    row_tol = max(px(22), 0.48 * h_key)
    for idx, b in indexed_boxes:
        if not rows or abs(b[7] - np.mean([x[1][7] for x in rows[-1]])) > row_tol:
            rows.append([(idx, b)])
        else:
            rows[-1].append((idx, b))

    top_toolbar_suppress = set()
    if len(rows) >= 2 and len(rows[0]) <= 6 and len(rows[1]) >= 8:
        y_row0 = float(np.median([x[1][7] for x in rows[0]]))
        y_row1 = float(np.median([x[1][7] for x in rows[1]]))
        h_row1 = float(np.median([x[1][5] for x in rows[1]]))
        if y_row0 < y_row1 - 0.75 * h_row1:
            for idx, b in rows[0]:
                t_top = valid[idx]["text"].strip()
                if len(t_top) == 1 and u(b[6]) < 0.82 and t_top not in {"∨", "✕", "^"}:
                    top_toolbar_suppress.add(idx)

    has_top_o = any(
        valid[k]["text"] in {"O", "o", "0"} and v(boxes[k][1]) < 0.48 for k in range(n)
    )
    max_y1 = max((b[3] for b in boxes), default=0)

    keep = []
    for i in range(n):
        if i in top_toolbar_suppress:
            continue
        pi = valid[i]
        xi0, yi0, xi1, yi1, wi, hi, cxi, cyi = boxes[i]

        # Wide banner/logo box falsely decoded as a single non-bar character
        if (
            len(pi["text"]) == 1
            and pi["text"] not in {"␣", "—", "_", "-"}
            and wi >= max(px(140), 3.2 * hi)
        ):
            continue

        # Spacebar microphone icon ('O', '0', '©', 'C', 'U') sitting on the bottom spacebar row
        if (
            has_top_o
            and pi["text"] in {"O", "0", "©", "C", "U"}
            and yi0 >= max_y1 - px(140)
            and 0.35 <= u(cxi) <= 0.64
        ):
            continue

        is_sub_key = False
        for j in range(n):
            if i == j or j in top_toolbar_suppress:
                continue
            pj = valid[j]
            xj0, yj0, xj1, yj1, wj, hj, cxj, cyj = boxes[j]

            # Rule A: Secondary superscript directly above main key inside the same keycap
            if (pi["text"], pj["text"]) != ("。", "，") and cyi < cyj:
                v_gap = yj0 - yi1
                if (
                    (pj["text"] == "␣" or wj >= px(105))
                    and abs(cxi - cxj) <= wj * 0.55
                    and -px(15) <= v_gap <= px(18)
                ):
                    is_sub_key = True
                    break
                max_v_gap = px(30) if (hi <= hj * 0.68 and wi <= wj * 0.80) else px(24)
                if (
                    abs(cxi - cxj) <= max(wj, px(42)) * 0.75
                    and -px(15) <= v_gap <= max_v_gap
                    and hi <= hj * 1.15
                ):
                    is_sub_key = True
                    break

            # Rule B: 9-grid secondary alphabet sub-label directly below a main digit inside the same keycap
            if pi["text"] in t9_sublabels and pj["text"] in digits:
                v_gap_below = yi0 - yj1
                if (
                    cyi > cyj
                    and abs(cxi - cxj) <= max(wj, wi, px(45)) * 0.75
                    and -px(15) <= v_gap_below <= px(25)
                ):
                    is_sub_key = True
                    break

        if not is_sub_key:
            keep.append(pi)

    keep = _disambiguate_peer_row_homoglyphs(keep)
    return normalize_keycap_boxes(keep)


def _disambiguate_peer_row_homoglyphs(preds):
    """
    Resolves sans-serif vertical-stroke homoglyphs ('l', 'I', '|') using unambiguous
    peer alphabet keys on the same horizontal keyboard row:
      - On an all-lowercase QWERTY row (>=4 lowercase peers, 0 uppercase), vertical stroke 'I'/'|' -> 'l'.
      - On an all-uppercase QWERTY row (>=4 uppercase peers, 0 lowercase), vertical stroke 'l'/'|' -> 'I'.
    """
    if not preds or len(preds) < 5:
        return preds
    geom = _compute_keyboard_geometry(preds)
    row_tol = max(geom["px"](20), 0.45 * geom["h_key"])
    lower_unambig = set("abcdefghijkmnopqrstuvwxyz")
    upper_unambig = set("ABCDEFGHJKLMNOPQRSTUVWXYZ")

    indexed = []
    for idx, p in enumerate(preds):
        pts = np.array(p["points"], dtype=np.float32)
        cy = 0.5 * float(pts[:, 1].min() + pts[:, 1].max())
        indexed.append((idx, cy))
    indexed.sort(key=lambda x: x[1])

    rows = []
    for item in indexed:
        if not rows or abs(item[1] - float(np.mean([x[1] for x in rows[-1]]))) > row_tol:
            rows.append([item])
        else:
            rows[-1].append(item)

    out = [dict(p) for p in preds]
    for row in rows:
        n_low = sum(1 for idx, _ in row if len(out[idx]["text"]) == 1 and out[idx]["text"] in lower_unambig)
        n_upp = sum(1 for idx, _ in row if len(out[idx]["text"]) == 1 and out[idx]["text"] in upper_unambig)
        if n_low >= 4 and n_upp == 0:
            for idx, _ in row:
                if out[idx]["text"] in {"I", "|"}:
                    out[idx]["text"] = "l"
        elif n_upp >= 4 and n_low == 0:
            for idx, _ in row:
                if out[idx]["text"] in {"l", "|"}:
                    out[idx]["text"] = "I"
    return out


def load_and_validate_rec_dictionary(rec_model_path, compiled_rec, dict_path=None, strict_explicit=False):
    """
    Loads recognition dictionary and enforces strict compatibility between OpenVINO
    model output channel count C_model and dictionary size (N + 2 including blank & space).
    - If dict_path is None (auto/default) and global configs/rec/keyboard_dict.txt disagrees
      with C_model, automatically falls back to co-located <rec_model_dir>/keyboard_dict.txt.
    - Raises ValueError on any unresolved channel dimension mismatch to prevent index shifting.
    """
    rec_out_shape = compiled_rec.output(0).partial_shape
    c_model = (
        rec_out_shape[2].get_length()
        if (len(rec_out_shape) >= 3 and rec_out_shape[2].is_static)
        else None
    )

    def _read_chars_with_space(p):
        chars = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                c = line.strip("\r\n")
                if c:
                    chars.append(c)
        chars.append(" ")
        return chars

    default_global_dict = "configs/rec/keyboard_dict.txt"
    colocated_dict = (
        os.path.join(os.path.dirname(os.path.abspath(rec_model_path)), "keyboard_dict.txt")
        if rec_model_path
        else None
    )

    chosen_path = dict_path if dict_path else default_global_dict
    if not os.path.exists(chosen_path):
        if not strict_explicit and colocated_dict and os.path.exists(colocated_dict):
            chosen_path = colocated_dict
        else:
            raise FileNotFoundError(f"Dictionary {chosen_path} not found.")

    chars = _read_chars_with_space(chosen_path)
    expected_c = len(chars) + 1  # index 0 is CTC blank

    if c_model is not None and expected_c != c_model:
        if (not strict_explicit) and colocated_dict and os.path.exists(colocated_dict):
            coloc_chars = _read_chars_with_space(colocated_dict)
            if len(coloc_chars) + 1 == c_model:
                print(
                    f"[DictCompat] Default dictionary '{chosen_path}' expects C={expected_c}, "
                    f"but model outputs C={c_model}. Auto-switching to co-located '{colocated_dict}'."
                )
                return coloc_chars, colocated_dict
        raise ValueError(
            f"[DictCompat Error] Recognition model '{rec_model_path}' output channel count is C={c_model}, "
            f"which does NOT match dictionary '{chosen_path}' ({len(chars) - 1} chars -> expected C={expected_c}). "
            f"Refusing to run inference with mismatched dictionary to prevent character index shifting!"
        )

    return chars, chosen_path


# ==============================================================================
# 4. Main End-to-End OpenVINO Inference Engine Class
# ==============================================================================
class OpenVINOKeyboardOCR:
    def __init__(
        self,
        rec_model_path="output/inference_v2/rec/rec_openvino.xml",
        det_model_path="output/inference_v2/det/det_openvino.xml",
        dict_path=None,
        device="CPU",
        use_angle_cls=False,
        det_thresh=0.30,
        det_box_thresh=0.45,
        det_unclip_ratio=1.15,
        strict_dict=False,
    ):
        self.device = device
        self.use_angle_cls = use_angle_cls

        self.core = ov.Core()
        print(f"[OpenVINO] Initializing runtime on device: {device}")

        # Load Detection Model
        if det_model_path and os.path.exists(det_model_path):
            print(f"[OpenVINO] Loading Detection Model: {det_model_path}")
            model_det = self.core.read_model(det_model_path)
            self.compiled_det = self.core.compile_model(model_det, device)
            self.det_output_layer = self.compiled_det.output(0)
            det_inp_shape = self.compiled_det.input(0).partial_shape
            self.det_target_h = (
                det_inp_shape[2].get_length() if det_inp_shape[2].is_static else 800
            )
            self.det_target_w = (
                det_inp_shape[3].get_length() if det_inp_shape[3].is_static else 800
            )
        else:
            raise FileNotFoundError(f"Detection model not found at {det_model_path}")

        # Load Recognition Model (enable dynamic batch size [-1, 3, H, W] for fast single-pass keycap batching)
        if rec_model_path and os.path.exists(rec_model_path):
            print(f"[OpenVINO] Loading Recognition Model: {rec_model_path}")
            model_rec = self.core.read_model(rec_model_path)
            rec_inp_pshape = model_rec.input(0).partial_shape
            self.rec_target_h = (
                rec_inp_pshape[2].get_length() if rec_inp_pshape[2].is_static else 48
            )
            self.rec_target_w = (
                rec_inp_pshape[3].get_length() if rec_inp_pshape[3].is_static else 160
            )
            try:
                model_rec.reshape({0: ov.PartialShape([-1, 3, self.rec_target_h, self.rec_target_w])})
            except Exception:
                pass
            self.compiled_rec = self.core.compile_model(model_rec, device)
            self.rec_output_layer = self.compiled_rec.output(0)
        else:
            raise FileNotFoundError(f"Recognition model not found at {rec_model_path}")

        # Validate & load compatible dictionary (auto-resolves co-located keyboard_dict.txt if dict_path is None)
        self.character_list, self.dict_path = load_and_validate_rec_dictionary(
            rec_model_path=rec_model_path,
            compiled_rec=self.compiled_rec,
            dict_path=dict_path,
            strict_explicit=strict_dict or (dict_path is not None),
        )
        print(f"[OpenVINO] Loaded compatible dictionary: {self.dict_path} ({len(self.character_list) - 1} chars, C={len(self.character_list) + 1})")

        self.post_db = StandaloneDBPostProcess(
            thresh=det_thresh,
            box_thresh=det_box_thresh,
            unclip_ratio=det_unclip_ratio,
        )

    def _load_dictionary(self, path):
        chars = []
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dictionary {path} not found.")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                c = line.strip("\r\n")
                if c:
                    chars.append(c)
        # PaddleOCR CTC convention: index 0 is blank, 1..N are dictionary chars, N+1 is space ' '
        chars.append(" ")
        return chars

    def preprocess_det(self, img_bgr):
        """
        Resizes full image to [1, 3, 800, 800] and applies ImageNet mean/std normalization (in BGR layout).
        """
        resized = (
            cv2.resize(img_bgr, (self.det_target_w, self.det_target_h)).astype(
                np.float32
            )
            / 255.0
        )
        resized -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        resized /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return np.expand_dims(np.transpose(resized, (2, 0, 1)), axis=0)

    def preprocess_rec(self, img_crop, target_shape=None):
        """
        Aspect-ratio preserving resize to height=48, width<=160, normalized to [-1, 1], right-padded with 0.0.
        """
        if target_shape is None:
            target_shape = (3, self.rec_target_h, self.rec_target_w)
        c, h, w = target_shape
        img_h, img_w = img_crop.shape[:2]
        ratio = img_w / float(img_h)
        resized_w = max(1, min(int(h * ratio), w))

        resized_img = cv2.resize(img_crop, (resized_w, h))
        resized_img = resized_img.astype(np.float32) / 255.0
        resized_img -= 0.5
        resized_img /= 0.5

        padded_img = np.zeros((h, w, c), dtype=np.float32)
        padded_img[:, :resized_w, :] = resized_img
        transposed = np.transpose(padded_img, (2, 0, 1))
        return np.expand_dims(transposed, axis=0)

    def decode_ctc(self, preds, min_peak_prob=0.35):
        """
        Greedy CTC decoder with Whitelist-Gated Non-Blank Peak Recovery for tiny punctuation marks.
        preds shape: [B, T=20, C=213]
        """
        preds_idx = preds.argmax(axis=2)
        preds_prob = preds.max(axis=2)

        batch_res = []
        for b in range(len(preds_idx)):
            char_list = []
            conf_list = []
            last_idx = -1
            for t in range(len(preds_idx[b])):
                idx = int(preds_idx[b][t])
                prob = float(preds_prob[b][t])
                # In CTC, 0 is blank
                if idx > 0 and idx != last_idx and (idx - 1) < len(self.character_list):
                    char_list.append(self.character_list[idx - 1])
                    conf_list.append(prob)
                last_idx = idx

            text = "".join(char_list)
            # Whitelist-gated CTC non-blank peak recovery for tiny punctuation marks
            if not text.strip():
                non_blank_probs = preds[b, :, 1:]
                max_t, max_c = np.unravel_index(
                    non_blank_probs.argmax(), non_blank_probs.shape
                )
                peak_prob = float(non_blank_probs[max_t, max_c])
                if peak_prob >= min_peak_prob and max_c < len(self.character_list):
                    cand = self.character_list[max_c]
                    if cand in PUNCT_PEAK_WHITELIST:
                        text = cand
                        conf_list = [peak_prob]

            conf = float(np.mean(conf_list)) if conf_list else 0.0
            batch_res.append((text.strip(), conf))
        return batch_res

    def predict_keycap(self, img_crop):
        """Runs recognition on a single cropped keycap image."""
        blob = self.preprocess_rec(img_crop)
        res = self.compiled_rec([blob])[self.rec_output_layer]
        return self.decode_ctc(res)[0]

    def infer_image_array(self, img_bgr):
        """
        Runs full end-to-end detection + recognition + post-processing on an in-memory BGR image.
        Returns (preds, latency_dict).
        """
        h, w = img_bgr.shape[:2]
        t0 = time.time()

        # 1. Detection
        det_inp = self.preprocess_det(img_bgr)
        det_out = self.compiled_det([det_inp])[self.det_output_layer]
        boxes = self.post_db(det_out, src_h=h, src_w=w)
        row_metas = _compute_box_row_baselines(boxes)
        t_det = time.time()

        # 2. Batched Recognition on all detected polygons in a single OpenVINO forward pass
        valid_items = []
        crop_blobs = []
        for idx, box in enumerate(boxes):
            pts = np.array(box, dtype=np.int32)
            cx = int((pts[:, 0].min() + pts[:, 0].max()) / 2)
            cy = int((pts[:, 1].min() + pts[:, 1].max()) / 2)
            rmeta = row_metas[idx] if idx < len(row_metas) else None

            crop = get_rotate_crop_image(img_bgr, box, row_meta=rmeta)
            if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
                continue
            valid_items.append((pts, (cx, cy), rmeta))
            crop_blobs.append(self.preprocess_rec(crop)[0])

        preds = []
        if crop_blobs:
            batch_inp = np.stack(crop_blobs, axis=0)
            try:
                batch_out = self.compiled_rec([batch_inp])[self.rec_output_layer]
                decoded_list = self.decode_ctc(batch_out)
            except Exception:
                decoded_list = [
                    self.decode_ctc(self.compiled_rec([b[np.newaxis, ...]])[self.rec_output_layer])[0]
                    for b in crop_blobs
                ]

            for (pts, center_xy, rmeta), (text, conf) in zip(valid_items, decoded_list):
                text, conf = calibrate_flat_and_dot_symbol(
                    text, conf, img_bgr, pts, rmeta, rec_predict_fn=self.predict_keycap
                )
                preds.append(
                    {
                        "points": [p.tolist() for p in pts],
                        "center": center_xy,
                        "text": text,
                        "confidence": round(conf, 4),
                    }
                )

        # 3. Post-processing (Merge '中英' + Filter superscripts/noise + Normalize keycap geometry)
        preds = merge_split_zhongying_boxes(preds)
        preds = filter_keycap_superscripts_and_noise(preds)
        t_end = time.time()

        latency_info = {
            "det_ms": round((t_det - t0) * 1000, 2),
            "rec_and_post_ms": round((t_end - t_det) * 1000, 2),
            "total_ms": round((t_end - t0) * 1000, 2),
        }
        return preds, latency_info

    def predict(self, img):
        """
        PPOCRLabel AutoDialog-compatible full-image prediction interface.
        Accepts a BGR numpy array or image file path, and returns:
          [{"rec_polys": [np.ndarray, ...], "rec_texts": [str, ...], "rec_scores": [float, ...]}]
        """
        if isinstance(img, str):
            img_bgr = cv2.imdecode(np.fromfile(img, dtype=np.uint8), cv2.IMREAD_COLOR)
        else:
            img_bgr = img
        if img_bgr is None or img_bgr.size == 0:
            return [{"rec_polys": [], "rec_texts": [], "rec_scores": []}]

        preds, _ = self.infer_image_array(img_bgr)
        # Sort top-to-bottom by row, then left-to-right
        preds = sorted(
            preds,
            key=lambda p: (int(p["center"][1] // 40) * 40, int(p["center"][0])),
        )
        rec_polys = [np.array(p["points"], dtype=np.int32) for p in preds]
        rec_texts = [p["text"] for p in preds]
        rec_scores = [float(p["confidence"]) for p in preds]
        return [
            {
                "rec_polys": rec_polys,
                "rec_texts": rec_texts,
                "rec_scores": rec_scores,
            }
        ]

    def recognize_boxes_on_image(self, img_bgr, boxes_list):
        """
        Re-recognizes a list of 4-point boxes on img_bgr using row-baseline context
        and flat/dot symbol calibration. Returns list of (text, score).
        """
        if img_bgr is None or not boxes_list:
            return []
        row_metas = _compute_box_row_baselines(boxes_list)
        results = []
        for idx, box in enumerate(boxes_list):
            pts = np.array(box, dtype=np.int32)
            rmeta = row_metas[idx] if idx < len(row_metas) else None
            crop = get_rotate_crop_image(img_bgr, pts, row_meta=rmeta)
            if crop is None or crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
                results.append(("", 0.0))
                continue
            text, conf = self.predict_keycap(crop)
            text, conf = calibrate_flat_and_dot_symbol(
                text, conf, img_bgr, pts, rmeta, rec_predict_fn=self.predict_keycap
            )
            results.append((text, float(round(conf, 4))))
        return results


class OpenVINOKeyboardRecognizer:
    """
    PPOCRLabel TextRecognition-compatible adapter wrapping OpenVINOKeyboardOCR.
    """

    def __init__(self, ocr_engine: OpenVINOKeyboardOCR):
        self.ocr_engine = ocr_engine

    def predict(self, img_crop):
        if img_crop is None or img_crop.size == 0 or img_crop.shape[0] < 2 or img_crop.shape[1] < 2:
            return [{"rec_text": "", "rec_score": 0.0}]
        text, conf = self.ocr_engine.predict_keycap(img_crop)
        return [{"rec_text": text, "rec_score": float(round(conf, 4))}]


class OpenVINOKeyboardDetector:
    """
    PPOCRLabel TextDetection-compatible adapter wrapping OpenVINOKeyboardOCR.
    """

    def __init__(self, ocr_engine: OpenVINOKeyboardOCR):
        self.ocr_engine = ocr_engine

    def predict(self, img_crop):
        if img_crop is None or img_crop.size == 0 or img_crop.shape[0] < 4 or img_crop.shape[1] < 4:
            return [{"dt_polys": np.zeros((0, 4, 2), dtype=np.int32)}]
        h, w = img_crop.shape[:2]
        det_inp = self.ocr_engine.preprocess_det(img_crop)
        det_out = self.ocr_engine.compiled_det([det_inp])[self.ocr_engine.det_output_layer]
        boxes = self.ocr_engine.post_db(det_out, src_h=h, src_w=w)
        if not boxes:
            return [{"dt_polys": np.zeros((0, 4, 2), dtype=np.int32)}]
        return [{"dt_polys": np.array(boxes, dtype=np.int32)}]


def _infer_keyboard_method(self, image_path, output_vis_path=None, output_json_path=None):
    """
    End-to-End detection and recognition on a full keyboard image file.
    Returns list of detected key items with center click coordinates.
    """
    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERROR] Failed to read image: {image_path}")
        return []

    preds, latency_info = self.infer_image_array(img)
    print(
        f"[OpenVINO Pipeline] {os.path.basename(image_path)} ({img.shape[1]}x{img.shape[0]}) -> "
        f"{len(preds)} keys | Det: {latency_info['det_ms']:.1f}ms | "
        f"Rec+Post: {latency_info['rec_and_post_ms']:.1f}ms | Total: {latency_info['total_ms']:.1f}ms"
    )

    if output_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "image": os.path.basename(image_path),
                    "latency": latency_info,
                    "num_keys": len(preds),
                    "keys": [
                        {
                            "text": p["text"],
                            "unicode_codepoints": [f"U+{ord(ch):04X}" for ch in p["text"]],
                            "confidence": p["confidence"],
                            "center": list(p["center"]),
                            "points": p["points"],
                        }
                        for p in preds
                    ],
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"  Saved JSON result to: {output_json_path}")

    if output_vis_path:
        from PIL import Image, ImageDraw, ImageFont

        os.makedirs(os.path.dirname(os.path.abspath(output_vis_path)), exist_ok=True)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        draw = ImageDraw.Draw(pil_img, "RGBA")
        try:
            font_msyh = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
        except Exception:
            font_msyh = ImageFont.load_default()
        try:
            font_symbol = ImageFont.truetype("C:/Windows/Fonts/seguisym.ttf", 15)
        except Exception:
            font_symbol = font_msyh
        special_syms = set("⌫↵⇧␣✕")

        for pred in preds:
            pts = [tuple(p) for p in pred["points"]]
            draw.line(pts + [pts[0]], fill=(0, 230, 80, 255), width=2)
            cx, cy = pred["center"]
            draw.ellipse(
                [cx - 3, cy - 3, cx + 3, cy + 3],
                fill=(255, 20, 20, 255),
                outline=(255, 255, 255, 255),
            )
            txt = pred.get("text", "").strip()
            if not txt:
                continue
            min_x = min(p[0] for p in pred["points"])
            min_y = min(p[1] for p in pred["points"])
            tw, th = 0, 14
            for ch in txt:
                f = font_symbol if ch in special_syms else font_msyh
                bbox = f.getbbox(ch)
                cw = (bbox[2] - bbox[0]) if bbox else 10
                ch_h = (bbox[3] - bbox[1]) if bbox else 14
                tw += max(cw, 8) + 1
                th = max(th, ch_h)
            tw = max(tw, 10)
            tag_x = max(2, min_x)
            tag_y = min_y - th - 5 if min_y >= th + 7 else min_y + 2
            draw.rectangle(
                [tag_x - 3, tag_y - 2, tag_x + tw + 3, tag_y + th + 2],
                fill=(10, 100, 45, 230),
                outline=(0, 230, 80, 255),
                width=1,
            )
            cur_x = tag_x
            for ch in txt:
                f = font_symbol if ch in special_syms else font_msyh
                bbox = f.getbbox(ch)
                if bbox:
                    cw = bbox[2] - bbox[0]
                    ch_h = bbox[3] - bbox[1]
                    draw_x = cur_x - bbox[0]
                    off_y = max(0, th - ch_h - 2) if ch in {"_", "␣", ",", "，", ".", "。"} else max(0, (th - ch_h) // 2)
                    draw_y = tag_y - bbox[1] + off_y
                else:
                    cw = 10
                    draw_x, draw_y = cur_x, tag_y
                draw.text((draw_x, draw_y), ch, font=f, fill=(255, 255, 255, 255))
                cur_x += max(cw, 8) + 1

        out_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_vis_path, out_bgr)
        print(f"  Saved visualization to: {output_vis_path}")

    return preds


OpenVINOKeyboardOCR.infer_keyboard = _infer_keyboard_method


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenVINO Keyboard OCR Inference (Final V2)")
    parser.add_argument("--image", type=str, default="exampledata/1.png", help="Path to keyboard image")
    parser.add_argument("--det_model", type=str, default="output/inference_v2/det/det_openvino.xml")
    parser.add_argument("--rec_model", type=str, default="output/inference_v2/rec/rec_openvino.xml")
    parser.add_argument("--dict_path", type=str, default=None, help="Dictionary path (defaults to auto-verified configs/rec/keyboard_dict.txt or co-located dict)")
    parser.add_argument("--device", type=str, default="CPU", choices=["CPU", "GPU", "AUTO"])
    parser.add_argument("--output_vis", type=str, default="output/infer_result.png")
    parser.add_argument("--output_json", type=str, default="output/infer_result.json")
    args = parser.parse_args()

    pipeline = OpenVINOKeyboardOCR(
        rec_model_path=args.rec_model,
        det_model_path=args.det_model,
        dict_path=args.dict_path,
        device=args.device,
        strict_dict=(args.dict_path is not None),
    )
    if os.path.exists(args.image):
        pipeline.infer_keyboard(args.image, args.output_vis, args.output_json)
    else:
        print(f"[WARN] Image {args.image} not found.")
    sys.stdout.flush()
    os._exit(0)
