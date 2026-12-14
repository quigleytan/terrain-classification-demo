#!/usr/bin/env python3
"""
timelapse.py - map land cover and forest loss over the years with the EuroSAT classifier.

Classifies the same area in every year's Sentinel-2 image (64x64 windows, averaged onto
160 m cells), corrects cells wrongly called water, finds forest that was lost and stayed lost,
and writes two slide-ready images per year plus the statistics behind them.

Usage
  python change_timelapse.py
  python change_timelapse.py --scenes-dir tesla --model model3.keras --head svm --heads-file classical_heads.joblib

Inputs
  --scenes-dir   one JPEG per year, named <anything>_<YYYY-MM-DD>.jpg, all covering the same area
                 (EuroSAT-style RGB: Sentinel-2 L1C B04/B03/B02, 0-2750 scaled to 1-255)
  --model        the trained Keras CNN; --head svm/rf also needs --heads-file (scaler + svm/rf)

Outputs (in --out-dir, default change_out/)
  years/<date>_1_image.png        satellite image with the date and the forest-lost counter
  years/<date>_2_classified.png   same image with the land-cover overlay, legend and the forest
                                  lost so far outlined
  change_stats.csv / .json        forest loss per year, cumulative totals, settings used
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageDraw, ImageFont

CLASS_NAMES = [
    "Annual Crop", "Forest", "Herbaceous Vegetation", "Highway", "Industrial Buildings",
    "Pasture", "Permanent Crop", "Residential Buildings", "River", "SeaLake",
]
# The overlay shows the 10 classes as 5 land-cover groups: (name, rgb, member classes)
GROUPS = [
    ("Cropland", (214, 190, 128), ("Annual Crop", "Permanent Crop")),
    ("Grassland", (160, 188, 124), ("Herbaceous Vegetation", "Pasture")),
    ("Forest", (52, 110, 78), ("Forest",)),
    ("Built-up", (186, 92, 84), ("Highway", "Industrial Buildings", "Residential Buildings")),
    ("Water", (82, 132, 178), ("River", "SeaLake")),
]
CLASS_TO_GROUP = np.array([next(g for g, (_, _, m) in enumerate(GROUPS) if n in m) for n in CLASS_NAMES])
GROUP_BGR = np.array([rgb[::-1] for _, rgb, _ in GROUPS], dtype=np.uint8)
FOREST = {CLASS_NAMES.index("Forest")}
BUILT = {CLASS_NAMES.index(n) for n in ("Highway", "Industrial Buildings", "Residential Buildings")}
WATER_IDX = [CLASS_NAMES.index("River"), CLASS_NAMES.index("SeaLake")]
HEAD_LABELS = {"cnn": "CNN (softmax head)", "svm": "CNN features + SVM", "rf": "CNN features + Random Forest"}
TILE = 64
FRAME_W, FRAME_H = 1920, 1080
TXT, TXT_DIM, ACCENT = (255, 255, 255), (168, 174, 184), (240, 128, 88)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes-dir", default="truecolor_data")
    p.add_argument("--model", default="model3.keras")
    p.add_argument("--head", choices=["cnn", "svm", "rf"], default="svm")
    p.add_argument("--heads-file", default="classical_heads.joblib")
    p.add_argument("--out-dir", default="change_out")
    p.add_argument("--title", default="Gigafactory Berlin-Brandenburg, Grünheide (Germany)")
    p.add_argument("--stride", type=int, default=16, help="Cell size in pixels (16 px = 160 m = 2.56 ha)")
    p.add_argument("--no-normalize", action="store_true",
                   help="Don't match every year's colors to the reference year (removes haze/lighting differences)")
    p.add_argument("--reference-year", help="Year whose colors the others are matched to (default: the first)")
    p.add_argument("--baseline-years", type=int, default=2,
                   help="How many first years define 'before' (a cell must be forest in all of them)")
    p.add_argument("--min-conf", type=float, default=0.5,
                   help="A change only counts if the model's confidence in the new class is at least this")
    p.add_argument("--min-patch", type=int, default=8,
                   help="Drop changed areas smaller than this many connected cells (8 = ~20 ha); 1 keeps all")
    p.add_argument("--no-water-check", action="store_true",
                   help="Don't correct cells the model calls water that show no water-colored pixels")
    p.add_argument("--water-min-frac", type=float, default=0.02,
                   help="Share of water-colored pixels around a cell needed to count as water")
    p.add_argument("--water-red-max", type=int, default=38, help="Water pixel test: red below this ...")
    p.add_argument("--water-blue-margin", type=int, default=14, help="... and blue at least this much above green")
    p.add_argument("--alpha", type=float, default=0.5, help="Overlay opacity")
    p.add_argument("--batch-size", type=int, default=256)
    return p.parse_args()


# classifier + tiling
def load_predictor(args):
    import tensorflow as tf
    model = tf.keras.models.load_model(args.model, compile=False)
    if args.head == "cnn":
        return lambda x: model.predict(x, batch_size=args.batch_size, verbose=0)

    if not args.heads_file:
        sys.exit("--head svm/rf needs --heads-file (joblib dump of scaler/svm/rf)")
    import joblib
    heads = joblib.load(args.heads_file)
    if args.head not in heads:
        sys.exit(f"'{args.head}' not found in {args.heads_file} (keys: {list(heads)})")
    clf = heads[args.head]
    scaler = heads.get("scaler") if args.head == "svm" else None
    if args.head == "svm" and scaler is None:
        sys.exit("The SVM needs the StandardScaler: save it under the key 'scaler'")

    # Same feature extractor as the notebook: everything up to GlobalAveragePooling2D.
    gap = next(l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
    extractor = tf.keras.Model(inputs=model.inputs, outputs=gap.output)
    has_proba = hasattr(clf, "predict_proba") and getattr(clf, "probability", True)
    if not has_proba:
        print("note: SVM was trained without probability=True, so overlapping windows are "
              "combined by voting and 'confidence' is the share of votes.")

    def predict(x):
        f = extractor.predict(x, batch_size=args.batch_size, verbose=0)
        if scaler is not None:
            f = scaler.transform(f)
        out = np.zeros((len(f), len(CLASS_NAMES)), np.float32)
        cols = np.asarray(clf.classes_, int)
        if has_proba:
            out[:, cols] = clf.predict_proba(f)
        else:
            out[np.arange(len(f)), clf.predict(f).astype(int)] = 1.0
        return out
    return predict


def classify_scene(rgb, predict, tile, stride, batch=2048):
    """Returns per-cell mean probabilities, shape (rows, cols, 10), cell size = stride."""
    if tile % stride:
        sys.exit("--stride must divide --tile")
    H, W = rgb.shape[:2]
    k = tile // stride
    ny = max(1, math.ceil((H - tile) / stride) + 1)
    nx = max(1, math.ceil((W - tile) / stride) + 1)
    Hp, Wp = (ny - 1) * stride + tile, (nx - 1) * stride + tile
    padded = np.pad(rgb, ((0, Hp - H), (0, Wp - W), (0, 0)), mode="reflect")
    windows = sliding_window_view(padded, (tile, tile, 3))[::stride, ::stride, 0]  # (ny,nx,t,t,3)
    flat = windows.reshape(-1, tile, tile, 3)
    print(f"classifying {len(flat)} windows ({nx} x {ny}, {tile}px, stride {stride}) ...")
    probs = np.concatenate([predict(flat[i:i + batch].astype(np.float32))
                            for i in range(0, len(flat), batch)]).reshape(ny, nx, -1)

    acc = np.zeros((ny + k - 1, nx + k - 1, probs.shape[-1]), np.float64)
    cnt = np.zeros((ny + k - 1, nx + k - 1, 1), np.float64)
    for dy in range(k):
        for dx in range(k):
            acc[dy:dy + ny, dx:dx + nx] += probs
            cnt[dy:dy + ny, dx:dx + nx] += 1
    cells = acc / cnt
    return cells[:math.ceil(H / stride), :math.ceil(W / stride)]


# loading
def load_scenes(args):
    files = sorted(glob.glob(os.path.join(args.scenes_dir, "*.jpg")))
    scenes = []
    for f in files:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", os.path.basename(f))
        if not m:
            continue
        im = cv2.imread(f, cv2.IMREAD_COLOR)
        if im is None:
            sys.exit(f"could not read {f}")
        if im.mean() < 2:
            print(f"skipping {os.path.basename(f)} (empty image)")
            continue
        scenes.append((m.group(1), im))
    if len(scenes) < 2:
        sys.exit(f"need at least 2 dated scene JPEGs in {args.scenes_dir}")
    scenes.sort(key=lambda s: s[0])
    shapes = {im.shape for _, im in scenes}
    if len(shapes) != 1:
        sys.exit(f"all scenes must be the same size (draw the same area each year); got {shapes}")
    return scenes


def normalize(rgb, target_mean, target_std):
    x = rgb.astype(np.float64)
    m, s = x.reshape(-1, 3).mean(0), x.reshape(-1, 3).std(0)
    return np.clip((x - m) / s * target_std + target_mean, 1, 255).round().astype(np.uint8)


# water check
def water_pixels(rgb_ref, red_max, blue_margin):
    """Water-colored pixels: dark red channel and clearly bluer than green (in reference-year colors).
    Separates lakes/rivers from dark pine forest and from roads through forest, which the
    EuroSAT model tends to call River."""
    x = rgb_ref.astype(np.int16)
    m = (x[..., 0] < red_max) & (x[..., 2] - x[..., 1] > blue_margin)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def cell_water_fraction(mask, stride, rows, cols, win=48):
    """Share of water pixels in a win x win box centred on each cell."""
    H, W = mask.shape
    integ = cv2.integral(mask)
    cy = np.arange(rows) * stride + stride // 2
    cx = np.arange(cols) * stride + stride // 2
    y0, y1 = np.clip(cy - win // 2, 0, H), np.clip(cy + win // 2, 0, H)
    x0, x1 = np.clip(cx - win // 2, 0, W), np.clip(cx + win // 2, 0, W)
    s = (integ[y1][:, x1] - integ[y0][:, x1] - integ[y1][:, x0] + integ[y0][:, x0])
    return s / np.maximum(1, np.outer(y1 - y0, x1 - x0))


def veto_water(probs, frac, min_frac, min_years=2):
    """Where the model says River/SeaLake but the cell shows no water (that year, or in >= min_years
    years overall - lakes don't move), use the model's best non-water class instead. If the model
    gave no non-water votes at all, take the most common non-water class among neighbours."""
    T = probs.shape[0]
    evid = frac >= min_frac
    allowed = evid | (evid.sum(0, keepdims=True) >= min_years)
    cls = probs.argmax(-1)
    bad = np.isin(cls, WATER_IDX) & ~allowed
    q = probs.copy()
    q[..., WATER_IDX] = 0
    new_cls = np.where(bad & (q.max(-1) > 0), q.argmax(-1), cls)
    for t in range(T):
        hard = bad[t] & (q[t].max(-1) == 0)
        if hard.any():
            fill = np.where(np.isin(new_cls[t], WATER_IDX), -1, new_cls[t])
            for r, c in zip(*np.nonzero(hard)):
                nb = fill[max(0, r - 2):r + 3, max(0, c - 2):c + 3].ravel()
                nb = nb[nb >= 0]
                new_cls[t, r, c] = np.bincount(nb, minlength=len(CLASS_NAMES)).argmax() if nb.size else CLASS_NAMES.index("Forest")
    out = probs.copy()
    out[bad] = 0
    idx = np.nonzero(bad)
    out[idx + (new_cls[bad],)] = np.maximum(q[bad].max(-1), 0.5)
    return out, int(bad.sum())


# change logic
def persistent_change(classes, conf, members, baseline_years, min_conf, inside):
    """Year index each cell first entered `members` (or left it, if inside=False) and stayed for
    the following year too. -1 = no such change. Cells must be in the opposite state for all
    baseline years."""
    T = classes.shape[0]
    is_in = np.isin(classes, list(members))
    state = is_in if inside else ~is_in          # the state we're looking for after the change
    base = np.all(~state[:baseline_years], axis=0)
    year = np.full(classes.shape[1:], -1, int)
    for t in range(baseline_years, T):
        ok = state[t] & (conf[t] >= min_conf)
        if t + 1 < T:
            ok &= state[t + 1]
        ok &= state[t:].mean(axis=0) >= 0.75      # and mostly stayed changed afterwards
        newly = base & ok & (year == -1)
        year[newly] = t
    return year


def remove_small_patches(year, min_cells):
    """Set year=-1 for changed cells in connected groups (8-neighbour) smaller than min_cells.
    Cells that changed in different years but touch count as one group. Returns (year, n_removed_cells, n_patches)."""
    if min_cells <= 1:
        return year, 0, 0
    changed = (year >= 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
    small = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] < min_cells) + 1
    drop = np.isin(lab, small)
    out = year.copy()
    out[drop] = -1
    return out, int(drop.sum()), len(small)


# drawing
def get_font(size, bold=False):
    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
             "/usr/share/fonts/truetype/dejavu/" + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
             "Arial Bold.ttf" if bold else "Arial.ttf", "arialbd.ttf" if bold else "arial.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class Panel:
    """A pre-rendered RGBA panel, alpha-composited onto BGR frames."""

    def __init__(self, rgba):
        arr = np.asarray(rgba)
        self.bgr = arr[..., 2::-1].astype(np.float32)
        self.a = arr[..., 3:4].astype(np.float32) / 255.0
        self.h, self.w = arr.shape[:2]

    def draw(self, frame, x, y):
        roi = frame[y:y + self.h, x:x + self.w]
        h, w = roi.shape[:2]
        a, src = self.a[:h, :w], self.bgr[:h, :w]
        roi[:] = (roi * (1 - a) + src * a).astype(np.uint8)


def rounded_panel(w, h, fill=(12, 14, 18, 165)):
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle([0, 0, w - 1, h - 1], radius=4, fill=fill,
                                          outline=(255, 255, 255, 28))
    return img


def label_layer(cls, stride, H, W):
    lab = np.repeat(np.repeat(cls, stride, 0), stride, 1)[:H, :W]
    return lab


def draw_cells_outline(img_bgr, mask_px, color_bgr, thick, shadow=True):
    cnts, _ = cv2.findContours(mask_px.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if shadow:
        cv2.drawContours(img_bgr, cnts, -1, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.drawContours(img_bgr, cnts, -1, color_bgr, thick, cv2.LINE_AA)


def faint_edges(img_bgr, lab, alpha=0.4, thick=1):
    """Blend thin white lines into img_bgr wherever neighbouring labels differ."""
    e = np.zeros(lab.shape, bool)
    e[1:, :] |= lab[1:, :] != lab[:-1, :]
    e[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    if thick > 1:
        e = cv2.dilate(e.astype(np.uint8), np.ones((thick, thick), np.uint8)).astype(bool)
    img_bgr[e] = (img_bgr[e] * (1 - alpha) + 255 * alpha).astype(np.uint8)


def text_panel(lines, scale, w=None):
    """lines: list of (text, size, bold, rgb)."""
    fonts = [get_font(int(sz * scale), bold=b) for _, sz, b, _ in lines]
    pad = int(16 * scale)
    width = w or int(max(f.getlength(t) for f, (t, *_) in zip(fonts, lines)) + 2 * pad + 4)
    heights = [int(sz * scale * 1.3) for _, sz, _, _ in lines]
    img = rounded_panel(width, sum(heights) + 2 * pad)
    d = ImageDraw.Draw(img)
    y = pad
    for f, (t, _, _, rgb), h in zip(fonts, lines, heights):
        d.text((pad, y), t, font=f, fill=(*rgb, 255))
        y += h
    return Panel(img)


def legend_rows(rows, scale, title):
    """rows: list of (rgb, text); rgb=None draws a hollow white outline swatch."""
    f, fb = get_font(int(15 * scale)), get_font(int(12 * scale), bold=True)
    title = title.upper()
    pad, sw, lh, gap = int(16 * scale), int(14 * scale), int(24 * scale), int(10 * scale)
    head = int(24 * scale)
    w = int(max(f.getlength(t) for _, t in rows) + sw + gap + 2 * pad + 4)
    w = max(w, int(fb.getlength(title) + 2 * pad))
    img = rounded_panel(w, 2 * pad + head + lh * len(rows) - (lh - sw) // 2)
    d = ImageDraw.Draw(img)
    d.text((pad, pad), title, font=fb, fill=(*TXT_DIM, 255))
    for i, (rgb, t) in enumerate(rows):
        y = pad + head + i * lh
        box = [pad, y + 2, pad + sw, y + 2 + sw]
        if rgb is None:
            d.rectangle(box, outline=(255, 255, 255, 255), width=max(2, int(2 * scale)))
        else:
            d.rectangle(box, fill=(*rgb, 255), outline=(255, 255, 255, 90))
        d.text((pad + sw + gap, y), t, font=f, fill=(*TXT, 235))
    return Panel(img)


# main
def main():
    args = parse_args()
    scenes = load_scenes(args)
    dates = [d for d, _ in scenes]
    years = [d[:4] for d in dates]
    H, W = scenes[0][1].shape[:2]
    s = args.stride
    cell_ha = (s * 10) ** 2 / 10_000
    print(f"{len(scenes)} scenes: {', '.join(dates)}  ({W}x{H} px = {W / 100:.1f} x {H / 100:.1f} km)")

    # match every year's colors to the reference year (also the color space of the water test)
    rgbs = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for _, im in scenes]
    ref_i = years.index(args.reference_year) if args.reference_year else 0
    ref = rgbs[ref_i].reshape(-1, 3).astype(np.float64)
    ref_imgs = [normalize(x, ref.mean(0), ref.std(0)) for x in rgbs]
    model_inputs = rgbs if args.no_normalize else ref_imgs

    # classify every year with the same model
    predict = load_predictor(argparse.Namespace(model=args.model, head=args.head, heads_file=args.heads_file,
                                                batch_size=args.batch_size))
    probs = []
    for d, x in zip(dates, model_inputs):
        print(f"  {d}: ", end="", flush=True)
        probs.append(classify_scene(x, predict, TILE, s))
    probs = np.stack(probs)                     # (years, rows, cols, 10)

    if not args.no_water_check:
        frac = np.stack([cell_water_fraction(water_pixels(x, args.water_red_max, args.water_blue_margin), s,
                                             probs.shape[1], probs.shape[2]) for x in ref_imgs])
        before = np.isin(probs.argmax(-1), WATER_IDX).mean(axis=(1, 2))
        probs, n_fixed = veto_water(probs, frac, args.water_min_frac)
        after = np.isin(probs.argmax(-1), WATER_IDX).mean(axis=(1, 2))
        print(f"water check: re-labelled {n_fixed} cell-years with no water in them; water share per year "
              + ", ".join(f"{years[t]} {before[t]:.0%}->{after[t]:.0%}" for t in range(len(years))))
    cls, conf = probs.argmax(-1), probs.max(-1)
    T, rows, cols = cls.shape

    # forest lost / built-up gained, kept only if it persisted and covers a large enough area
    loss_year = persistent_change(cls, conf, FOREST, args.baseline_years, args.min_conf, inside=False)
    built_year = persistent_change(cls, conf, BUILT, args.baseline_years, args.min_conf, inside=True)
    loss_year, n_drop, n_patch = remove_small_patches(loss_year, args.min_patch)
    built_year, _, _ = remove_small_patches(built_year, args.min_patch)
    if args.min_patch > 1:
        print(f"min patch {args.min_patch} cells (~{args.min_patch * cell_ha:.0f} ha): "
              f"removed {n_patch} small forest-loss patches ({n_drop * cell_ha:.0f} ha)")

    ch = np.minimum(s, H - np.arange(rows) * s)[:, None]
    cw = np.minimum(s, W - np.arange(cols) * s)[None, :]
    area_ha = (ch * cw) * 100 / 10_000.0
    cum_loss = [float(area_ha[(loss_year >= 0) & (loss_year <= t)].sum()) for t in range(T)]
    cum_built = [float(area_ha[(built_year >= 0) & (built_year <= t)].sum()) for t in range(T)]
    lost = loss_year >= 0
    replaced = {CLASS_NAMES[c]: round(float(area_ha[lost & (cls[-1] == c)].sum()), 1) for c in range(len(CLASS_NAMES))}
    replaced = {k: v for k, v in sorted(replaced.items(), key=lambda kv: -kv[1]) if v > 0}

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "change_stats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "forest_lost_that_year_ha", "cumulative_forest_loss_ha", "cumulative_new_builtup_ha"])
        for t in range(T):
            w.writerow([dates[t], f"{cum_loss[t] - (cum_loss[t - 1] if t else 0):.1f}",
                        f"{cum_loss[t]:.1f}", f"{cum_built[t]:.1f}"])
    summary = {"dates": dates, "classifier": HEAD_LABELS[args.head], "colors_matched_to": None if args.no_normalize else dates[ref_i],
               "cell_size_m": s * 10, "cell_area_ha": cell_ha, "baseline_years": dates[:args.baseline_years],
               "min_conf": args.min_conf, "min_patch_cells": args.min_patch, "water_check": not args.no_water_check,
               "forest_loss_by_year_ha": {dates[t]: round(cum_loss[t] - (cum_loss[t - 1] if t else 0), 1) for t in range(T)},
               "cumulative_forest_loss_ha": dict(zip(dates, (round(v, 1) for v in cum_loss))),
               "cumulative_new_builtup_ha": dict(zip(dates, (round(v, 1) for v in cum_built))),
               "lost_forest_is_now": replaced}
    with open(os.path.join(args.out_dir, "change_stats.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nforest loss that persisted (ha):")
    for t in range(args.baseline_years, T):
        print(f"  {dates[t]}: +{cum_loss[t] - cum_loss[t - 1]:6.1f}   cumulative {cum_loss[t]:6.1f}")
    print(f"lost forest is now: {replaced}")

    Z = min(FRAME_W / W, FRAME_H / H)
    SW, SH = int(round(W * Z)), int(round(H * Z))
    ox, oy = (FRAME_W - SW) // 2, (FRAME_H - SH) // 2
    ui = FRAME_H / 1080
    m = int(22 * ui)
    L, R = ox + m, ox + SW - m           # keep panels inside the image, not over the side bars
    line = max(1, int(round(2 * ui)))

    title = text_panel([(args.title, 22, True, TXT),
                        (f"Sentinel-2  ·  10 m resolution  ·  {HEAD_LABELS[args.head]}", 14, False, TXT_DIM)], ui)
    legend = legend_rows([(rgb, name) for name, rgb, _ in GROUPS] + [(None, "Forest loss")], ui, "Land cover")

    def year_panel(t, classified):
        return text_panel([(years[t], 44, True, TXT),
                           (("Classified land cover" if classified else "Satellite image") + f"  ·  {dates[t]}",
                            14, False, TXT_DIM)], ui)

    def counter_panel(t):
        return text_panel([(f"FOREST LOST SINCE {years[0]}", 12, True, TXT_DIM),
                           (f"{cum_loss[t]:.0f} ha", 38, True, ACCENT),
                           (f"New built-up land  {cum_built[t]:.0f} ha", 14, False, TXT_DIM)], ui)

    def decorate(frame, t, classified):
        title.draw(frame, L, m)
        yp = year_panel(t, classified)
        yp.draw(frame, L, FRAME_H - yp.h - m)
        if classified:
            legend.draw(frame, R - legend.w, m)
        cp = counter_panel(t)
        cp.draw(frame, R - cp.w, FRAME_H - cp.h - m)
        return frame

    img_dir = os.path.join(args.out_dir, "years")
    os.makedirs(img_dir, exist_ok=True)
    for t in range(T):
        raw = np.full((FRAME_H, FRAME_W, 3), 18, np.uint8)
        raw[oy:oy + SH, ox:ox + SW] = cv2.resize(scenes[t][1], (SW, SH), interpolation=cv2.INTER_CUBIC)

        ov = raw.copy()
        lab = cv2.resize(label_layer(CLASS_TO_GROUP[cls[t]], s, H, W).astype(np.uint8), (SW, SH),
                         interpolation=cv2.INTER_NEAREST)
        roi = ov[oy:oy + SH, ox:ox + SW]
        roi[:] = cv2.addWeighted(roi, 1 - args.alpha, GROUP_BGR[lab], args.alpha, 0)
        faint_edges(roi, lab, thick=line)
        lost_px = label_layer(((loss_year >= 0) & (loss_year <= t)).astype(np.uint8), s, H, W)
        lost_px = cv2.resize(lost_px.astype(np.uint8), (SW, SH), interpolation=cv2.INTER_NEAREST)
        draw_cells_outline(roi, lost_px, (255, 255, 255), max(2, int(2 * ui)))

        cv2.imwrite(os.path.join(img_dir, f"{dates[t]}_1_image.png"), decorate(raw, t, classified=False))
        cv2.imwrite(os.path.join(img_dir, f"{dates[t]}_2_classified.png"), decorate(ov, t, classified=True))
    print(f"\nwrote {2 * T} images to {os.path.abspath(img_dir)}")

if __name__ == "__main__":
    main()
