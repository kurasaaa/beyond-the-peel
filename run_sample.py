#!/usr/bin/env python3
"""One sample, end to end.

Sequence (servo-free, two-light rig):

    DARK     -> spectral dark frame      (both lights off)
    SPECTRAL -> bottom light on, top off, spectral read
    CAMERA   -> bottom light off, top on, image capture
    DARK     -> lights off, VOC dwell, MQ + BME read

Usage:
    python3 run_sample.py --produce tomato --label ripe
    python3 run_sample.py --produce tomato --label ripe --dwell 0
    python3 run_sample.py --baseline            # empty chamber reference
    python3 run_sample.py --sim --dwell 0       # no hardware
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime

import config as C
import rig


# ---------------------------------------------------------------- vision
def image_features(path):
    """Colour stats over the *fruit*, not the fixed box.
    Segments by saturation, drops specular glare, keeps the largest blob."""
    if path is None:
        return {}
    try:
        import cv2
        import numpy as np
    except ImportError:
        return {}
    img = cv2.imread(str(path))
    if img is None:
        return {}
    h, w = img.shape[:2]
    r0, r1, c0, c1 = C.ROI
    crop = img[int(h * r0):int(h * r1), int(w * c0):int(w * c1)]
    if crop.size == 0:
        return {}

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    mask = ((S > C.SEG_S_MIN) & (V > C.SEG_V_MIN) &
            (V < C.SEG_V_MAX)).astype("uint8") * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), "uint8"))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), "uint8"))

    n, lab_im, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return {"vis_mask_frac": 0.0, "vis_ok": 0}
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (lab_im == k).astype("uint8")

    frac = float(mask.mean())
    out = {"vis_mask_frac": round(frac, 4),
           "vis_cx": round(float(cent[k][0]) / crop.shape[1], 4),
           "vis_cy": round(float(cent[k][1]) / crop.shape[0], 4),
           "vis_ok": int(0.05 < frac < 0.90)}      # QC flag, not a feature

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    m = mask.astype(bool)
    for name, plane in zip(("L", "A", "B"), cv2.split(lab)):
        px = plane[m]
        out[f"vis_{name}_mean"] = round(float(px.mean()), 3)
        out[f"vis_{name}_std"] = round(float(px.std()), 3)
    for name, plane in zip(("H", "S", "V"), (H, S, V)):
        px = plane[m]
        out[f"vis_{name}_mean"] = round(float(px.mean()), 3)
        out[f"vis_{name}_std"] = round(float(px.std()), 3)
    L = cv2.split(lab)[0]
    out["vis_dark_frac"] = round(float(((L < 60) & m).sum() / max(m.sum(), 1)), 4)
    return out


# ---------------------------------------------------------------- spectral
def spectral_features(dark, lit):
    """Dark-corrected channels plus a shape-only normalised copy.

    The normalised set is what survives LED ageing and small distance changes.
    Feed the model the *_n columns; keep the raw ones for diagnostics.
    """
    out = {}
    corr = {}
    for ch in C.SPEC_CHANNELS:
        v = max(lit[ch] - dark[ch], 0)
        corr[ch] = v
        out[f"spec_{ch}_dark"] = dark[ch]
        out[f"spec_{ch}_raw"] = lit[ch]
        out[f"spec_{ch}"] = v
    total = sum(corr[c] for c in C.SPEC_CHANNELS[:8]) or 1
    for ch in C.SPEC_CHANNELS[:8]:
        out[f"spec_{ch}_n"] = round(corr[ch] / total, 6)
    # saturation guard: AS7341 is 16-bit
    out["spec_saturated"] = int(any(lit[c] >= 65000 for c in C.SPEC_CHANNELS))
    return out


# ---------------------------------------------------------------- gas
def gas_features(gas, env_pre, env_post, baseline):
    out = {}
    for n in C.MQ_NAMES:
        out[f"{n}_adc"] = gas[n]
        out[f"{n}_v"] = round(gas[n] * C.MQ_VREF / C.MQ_ADC_MAX, 4)
    out.update({f"env_pre_{k}": v for k, v in env_pre.items()})
    out.update({f"env_post_{k}": v for k, v in env_post.items()})
    if baseline:
        for n in C.MQ_NAMES:
            b = baseline["gas"].get(n) or 1
            out[f"{n}_ratio"] = round(gas[n] / b, 4)
        b_gas = baseline["env"].get("bme_gas_ohm") or 1
        out["bme_gas_ratio"] = round(env_post["bme_gas_ohm"] / b_gas, 4)
    return out


# ---------------------------------------------------------------- csv
def append_row(row, path=None):
    path = path or C.CSV_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:
        with path.open() as f:
            existing = next(csv.reader(f), [])
        missing = [k for k in row if k not in existing]
        if missing:
            # schema drifted -- rewrite the file with the union of columns
            with path.open() as f:
                old = list(csv.DictReader(f))
            cols = existing + missing
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in old:
                    w.writerow(r)
        else:
            cols = existing
    else:
        cols = list(row)
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    return path


# ---------------------------------------------------------------- inference
def infer(row):
    """Hook for your trained models. Wire in your sensor model and your
    YOLO-cls vision model here. Acquisition must not depend on it existing."""
    return {}


# ---------------------------------------------------------------- pipeline
def run(produce="tomato", label="", dwell=C.VOC_DWELL_S, sim=False,
        camera=True, baseline_mode=False, quiet=False):
    def say(*a):
        if not quiet:
            print(*a, flush=True)

    if not baseline_mode and not label:
        raise SystemExit("refusing to save an unlabeled row -- pass --label")

    sample_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    C.IMG_DIR.mkdir(parents=True, exist_ok=True)

    board, spec, env, cam = rig.make_hw(sim=sim, camera=camera)
    t0 = time.time()
    try:
        # ---- 0. known state + pre-dwell environment -------------------
        board.light("D")
        env_pre = env.read("pre")
        say(f"[{sample_id}] chamber {env_pre['temp_c']}degC / {env_pre['rh']}%RH")

        # ---- 1. dark frame (both lights off) --------------------------
        dark = spec.read("dark")
        say(f"  dark   clear={dark['clear']}")

        # ---- 2. bottom light on, top off -> spectral ------------------
        board.light("S")
        time.sleep(C.T_SPEC_SETTLE_S)
        lit = spec.read("lit")
        say(f"  spec   clear={lit['clear']}")

        # ---- 3. bottom off, top on -> image ---------------------------
        img_path = None
        if cam is not None:
            board.light("C")
            time.sleep(C.T_CAM_SETTLE_S)
            img_path = cam.capture(C.IMG_DIR / f"{produce}_{label or 'x'}_{sample_id}.jpg")
            say(f"  image  {img_path}")

        # ---- 4. dark for the VOC dwell --------------------------------
        board.light("D")
        if dwell:
            say(f"  dwell  {dwell}s ...")
            time.sleep(dwell)
        gas = board.read_gas()
        env_post = env.read("post")
        say("  gas    " + " ".join(f"{k}={v}" for k, v in gas.items()))
    finally:
        board.close()
        if cam is not None:
            cam.close()

    if baseline_mode:
        blob = rig.save_baseline(gas, env_post)
        say(f"baseline written -> {C.BASELINE_PATH}")
        return blob

    row = {"sample_id": sample_id,
           "ts_iso": datetime.now().isoformat(timespec="seconds"),
           "produce": produce, "label": label,
           "dwell_s": dwell, "elapsed_s": round(time.time() - t0, 1),
           "image": str(img_path) if img_path else ""}
    row.update(spectral_features(dark, lit))
    row.update(gas_features(gas, env_pre, env_post, rig.load_baseline()))
    row.update(image_features(img_path))
    row.update(infer(row))

    if row.get("spec_saturated"):
        say("  WARNING: AS7341 saturated -- drop the gain or the bottom LED current")
    if img_path and not row.get("vis_ok", 1):
        say("  WARNING: fruit segmentation failed -- vision features unusable")

    if not sim:
        append_row(row)
        say(f"  saved  {C.CSV_PATH}")
    return row


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--produce", default="tomato")
    p.add_argument("--label", default="", help="unripe | ripe | old")
    p.add_argument("--dwell", type=int, default=C.VOC_DWELL_S)
    p.add_argument("--sim", action="store_true")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--baseline", action="store_true",
                   help="empty chamber: store MQ/BME reference")
    a = p.parse_args(argv)
    row = run(produce=a.produce, label=a.label, dwell=a.dwell, sim=a.sim,
              camera=not a.no_camera, baseline_mode=a.baseline)
    if a.sim:
        print(json.dumps({k: row[k] for k in list(row)[:12]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())