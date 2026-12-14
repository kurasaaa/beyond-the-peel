#!/usr/bin/env python3
"""Guided data collection in the terminal. Press Enter at each step.

    python3 collect.py              # real measurement day
    python3 collect.py --check      # quick sensor check, saves nothing
    python3 collect.py --sim        # practice without hardware

Per fruit:
    Position 1 -> colour reading + photo 1 -> gas reading (lid closed)
    Positions 2-5 -> photos only, lid open (doubles as airing-out)

Files in ~/rig_data (practice mode uses ~/rig_data_practice):
    samples.csv    one row per fruit per day        -> colour + gas model
    photos.csv     one row per photo, sensor values of position 1 copied in
    baselines.csv  one empty-chamber reference per session
    sessions/<date>/<sample_id>_p<k>.jpg
Every row has split=train/test decided by fruit ID (config.TEST_FRUITS).
"""
import argparse
import csv
import json
import statistics as st
import sys
import time
from datetime import date, datetime
from pathlib import Path

import config as C
import rig
from run_sample import append_row, gas_features, image_features, spectral_features

SHOW = C.SPEC_CHANNELS[:8]
VIS_KEYS = ("L", "A", "B", "H", "S", "V")
LINE = "-" * 64


# ---------------------------------------------------------------- helpers
def set_data_dir(path):
    p = Path(path).expanduser()
    C.DATA_DIR = p
    C.IMG_DIR = p / "images"
    C.CSV_PATH = p / "samples.csv"
    C.BASELINE_PATH = p / "baseline.json"
    C.IMAGES_CSV = p / "photos.csv"
    C.BASELINES_CSV = p / "baselines.csv"
    C.SESSIONS_DIR = p / "sessions"
    C.STUDY_PATH = p / "study.json"


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def study_day(today):
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if C.STUDY_PATH.exists():
        start = date.fromisoformat(json.loads(C.STUDY_PATH.read_text())["start_date"])
    else:
        start = today
        C.STUDY_PATH.write_text(json.dumps({"start_date": start.isoformat()}, indent=2))
    return (today - start).days + 1


def measured_today(today_str):
    return {r["fruit_id"] for r in read_csv(C.CSV_PATH) if r.get("date") == today_str}


def last_measurement(fid):
    """Most recent saved row for this fruit, or None."""
    rows = [r for r in read_csv(C.CSV_PATH) if r.get("fruit_id") == fid]
    if not rows:
        return None
    return max(rows, key=lambda r: (r.get("date", ""), r.get("time", "")))


def when(last_date, today):
    days = (today - date.fromisoformat(last_date)).days
    return {0: "earlier today", 1: "yesterday"}.get(days, f"{days} days ago")


def produce_of(fid):
    for p, ids in C.FRUITS.items():
        if fid in ids:
            return p
    return None


def stage_info(produce, stage):
    for s, desc, label in C.STAGES[produce]:
        if s == stage:
            return desc, label
    return None, None


def shape_of(dark, lit):
    corr = {c: max(lit[c] - dark[c], 0) for c in SHOW}
    tot = sum(corr.values()) or 1
    return {c: corr[c] / tot for c in SHOW}


def ask(prompt, allowed=None):
    """Enter returns ''. Ctrl+D exits cleanly."""
    while True:
        try:
            a = input(prompt).strip().lower()
        except EOFError:
            raise KeyboardInterrupt
        if allowed is None or a in allowed:
            return a
        print(f"   Please type one of: {', '.join(x or 'Enter' for x in allowed)}")


def countdown(seconds, label):
    end = time.monotonic() + seconds
    while True:
        left = int(end - time.monotonic() + 0.999)
        if left <= 0:
            break
        print(f"\r   {label}: {left // 60}:{left % 60:02d} left   ", end="", flush=True)
        time.sleep(min(1.0, end - time.monotonic()))
    print(f"\r   {label}: done{' ' * 20}")


def dead_gas(gas):
    return [n for n in C.MQ_NAMES if float(gas[n]) < 50]


# ---------------------------------------------------------------- session
class Session:
    def __init__(self, sim, dwell):
        self.sim = sim
        self.dwell = C.VOC_DWELL_S if dwell is None else dwell
        self.today_d = date.today()
        self.today = self.today_d.isoformat()
        self.day = study_day(self.today_d)
        self.hw = None
        self.board = None
        self.baseline = None

    def open(self):
        if self.hw is None:
            print("   Connecting to sensors...")
            self.hw = rig.make_hw(sim=self.sim, camera=True)
        self.board, self.spec, self.env, self.cam = self.hw

    def close(self):
        if self.hw is not None:
            board, _, _, cam = self.hw
            self.hw = None
            try:
                board.close()
            finally:
                if cam is not None:
                    cam.close()

    # ---- measurement primitives
    def spectral_block(self):
        b, s = self.board, self.spec
        b.light("D"); time.sleep(0.2)
        dark = s.read("dark")
        b.light("S"); time.sleep(C.T_SPEC_SETTLE_S)
        lits = [s.read("lit") for _ in range(C.SPEC_REPEATS)]
        b.light("D")
        mean = {c: round(st.mean(l[c] for l in lits), 1) for c in C.SPEC_CHANNELS}
        shapes = [shape_of(dark, l) for l in lits]
        cv = 0.0
        for c in SHOW:
            v = [sh[c] for sh in shapes]
            m = st.mean(v)
            if len(v) > 1 and m > 0:
                cv = max(cv, st.pstdev(v) / m)
        return dark, mean, cv, shape_of(dark, mean)

    def photo(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.board.light("C"); time.sleep(C.T_CAM_SETTLE_S)
        got = self.cam.capture(path)
        self.board.light("D")
        feats = image_features(got) if got else {}
        warn = []
        if got is None and not self.sim:
            warn.append("Photo was not saved. Check the camera cable.")
        elif got is not None and not feats:
            warn.append("Photo could not be read.")
        elif got is not None and not feats.get("vis_ok"):
            warn.append("Camera could not find the fruit. Is it inside the red-box "
                        "area and did the top light come on?")
        return got, feats, warn

    # ---- empty-chamber reference
    def baseline_step(self):
        rows = [r for r in read_csv(C.BASELINES_CSV) if r.get("date") == self.today]
        if rows:
            r = rows[-1]
            print(f"\n   An empty-chamber reference was already taken today at {r['time']}.")
            if ask("   Enter = use it,  n = take a new one: ", {"", "n"}) == "":
                return self.use_baseline(r)
        print(f"\n{LINE}\nSTEP 1  EMPTY-CHAMBER REFERENCE\n{LINE}")
        print("   1. Take EVERYTHING out of the chamber.")
        print("   2. Wipe the shelf and the hole clean.")
        print("   3. Close the lid.")
        ask("   Press Enter when the chamber is empty and closed... ")
        dark, lit, cv, shape = self.spectral_block()
        countdown(self.dwell, "Empty chamber, air settling (keep lid closed)")
        gas = self.board.read_gas()
        print("   Reading the BME680...")
        env = self.env.read("base", settle_s=C.BME_SETTLE_S)
        now = datetime.now()
        row = {"baseline_id": now.strftime("BL_%Y%m%d_%H%M%S"), "date": self.today,
               "time": now.strftime("%H:%M:%S"), "study_day": self.day,
               **{f"{n}_adc": gas[n] for n in C.MQ_NAMES}, **env,
               "blank_clear": round(lit["clear"] - dark["clear"], 1),
               "blank_cv_max": round(cv, 4),
               **{f"blank_{c}_n": round(shape[c], 6) for c in SHOW}}
        append_row(row, C.BASELINES_CSV)
        rig.save_baseline(gas, env)
        print(f"   Saved. Empty-chamber light {row['blank_clear']:.0f}, gas "
              + "  ".join(f"{n}={gas[n]}" for n in C.MQ_NAMES))
        if dead_gas(gas):
            print(f"   WARNING: {', '.join(dead_gas(gas))} reads almost zero. "
                  "That sensor is probably disconnected. Fix it before measuring fruit.")
            if ask("   Enter = continue anyway,  q = quit: ", {"", "q"}) == "q":
                raise KeyboardInterrupt
        self.use_baseline(row)

    def use_baseline(self, row):
        self.baseline = {
            "id": row["baseline_id"],
            "gas": {n: float(row[f"{n}_adc"]) for n in C.MQ_NAMES},
            "env": {"bme_gas_ohm": float(row["bme_gas_ohm"])},
            "blank_clear": float(row["blank_clear"]),
            "shape": {c: float(row[f"blank_{c}_n"]) for c in SHOW},
        }

    # ---- one fruit
    def pick_fruit(self):
        done = measured_today(self.today)
        print(f"\n{LINE}")
        for p, ids in C.FRUITS.items():
            left = [x for x in ids if x not in done]
            print(f"   {p:6s} not yet measured today: {', '.join(left) or '(all done)'}")
        while True:
            try:
                fid = input("\n   Type the fruit ID (e.g. T03, B07), or q to finish: ").strip().upper()
            except EOFError:
                raise KeyboardInterrupt
            if fid == "Q":
                return None, None, None
            p = produce_of(fid)
            if p is None:
                print("   Not a valid ID. Tomatoes are T01-T10, bananas B01-B10.")
                continue
            if fid in done and ask(f"   {fid} was already measured today. Measure again? "
                                   "y = yes, Enter = no: ", {"", "y"}) != "y":
                continue
            last = last_measurement(fid)
            if last is None:
                if self.day == 1:
                    print(f"   {fid}: first measurement.")
                    return fid, p, None
                print(f"   {fid} has NEVER been measured before.")
                if ask("   Is this a new fruit on its first day?  y = yes,  Enter = retype: ",
                       {"", "y"}) == "y":
                    return fid, p, None
                continue
            print(f"   {fid} last measured: Day {last['study_day']} ({when(last['date'], self.today_d)}), "
                  f"stage {last['stage']} {last['stage_desc']} -> {last['label']}")
            if ask("   Is this the fruit in your hand?  Enter = yes,  n = retype: ", {"", "n"}) == "":
                return fid, p, last

    def pick_stage(self, fid, produce, last=None):
        print(f"\n   {fid}: compare it with the printed colour chart, under the room light.")
        for s_, desc, label in C.STAGES[produce]:
            print(f"     {s_}  {desc:40s} ({label})")
        valid = {str(s_) for s_, _, _ in C.STAGES[produce]}
        stage = int(ask("   Type the stage number: ", valid))
        desc, label = stage_info(produce, stage)
        if last is not None and stage < int(last["stage"]):
            print(f"\n   CHECK: {fid} was stage {last['stage']} on Day {last['study_day']}, "
                  f"you chose stage {stage} today.")
            print("   Ripeness does not go backward. Check the label on the fruit.")
            if ask(f"   Enter = stage {stage} is correct,  n = choose again: ", {"", "n"}) == "n":
                return self.pick_stage(fid, produce, last)
        print(f"\n   {produce.title()} {fid}, stage {stage} ({desc}) -> class {label.upper()}")
        if ask("   Enter = correct,  n = choose again: ", {"", "n"}) == "n":
            return self.pick_stage(fid, produce, last)
        return stage, desc, label

    def measure_fruit(self, fid, produce, stage, desc, label, last=None):
        base = f"{self.today.replace('-', '')}_{fid}"
        taken = {r["sample_id"] for r in read_csv(C.CSV_PATH)}
        sid, k = base, 2
        while sid in taken:
            sid, k = f"{base}_{k}", k + 1
        folder = C.SESSIONS_DIR / self.today
        pos = C.POSITIONS[produce]
        n = len(pos)

        # ---- position 1: colour + photo
        while True:
            print(f"\n{LINE}\nPOSITION 1 of {n}   (colour sensor + photo)\n{LINE}")
            print(f"   {pos[0]}")
            print("   Put it exactly like this every day. Close the lid.")
            ask("   Press Enter when ready... ")
            env_pre = self.env.read("pre")
            dark, lit, cv, shape = self.spectral_block()
            l1 = sum(abs(shape[c] - self.baseline["shape"][c]) for c in SHOW)
            p1, f1, warn = self.photo(folder / f"{sid}_p1.jpg")
            if any(lit[c] >= 65000 for c in C.SPEC_CHANNELS):
                warn.append("Colour sensor is saturated (too bright).")
            if cv > C.SPEC_CV_WARN:
                warn.append(f"Colour readings were unsteady ({cv:.1%}). Lid closed? Fruit still?")
            if l1 < C.SPEC_BLANK_L1_WARN:
                warn.append("Colour reading looks like an EMPTY chamber. Is the fruit over the hole?")
            if not warn:
                print("   OK")
                break
            for w in warn:
                print(f"   CHECK: {w}")
            if ask("   r = redo position 1,  Enter = continue anyway: ", {"", "r"}) == "":
                break

        # ---- gas, lid still closed
        print(f"\n{LINE}\nGAS READING   (do NOT open the lid)\n{LINE}")
        countdown(self.dwell, "Gas reading")
        gas = self.board.read_gas()
        print("   Reading the BME680...")
        env_post = self.env.read("post", settle_s=C.BME_SETTLE_S)
        print("   " + "  ".join(f"{n}={gas[n]}" for n in C.MQ_NAMES))
        if dead_gas(gas):
            print(f"   WARNING: {', '.join(dead_gas(gas))} reads almost zero - check its wiring.")

        # ---- positions 2..n: photos only
        photos = {1: (p1, f1)}
        for k in range(2, n + 1):
            while True:
                print(f"\n{LINE}\nPOSITION {k} of {n}   (photo only - lid may stay open)\n{LINE}")
                print(f"   {pos[k - 1]}")
                ask("   Press Enter when placed... ")
                pk, fk, warn = self.photo(folder / f"{sid}_p{k}.jpg")
                if not warn:
                    print("   OK")
                    break
                for w in warn:
                    print(f"   CHECK: {w}")
                if ask(f"   r = redo position {k},  Enter = continue anyway: ", {"", "r"}) == "":
                    break
            photos[k] = (pk, fk)

        # ---- save
        now = datetime.now()
        sensors = {"baseline_id": self.baseline["id"], "dwell_s": self.dwell}
        sensors.update(spectral_features(dark, lit))
        clear = max(lit["clear"] - dark["clear"], 0)
        sensors.update({"spec_cv_max": round(cv, 4), "spec_blank_l1": round(l1, 4),
                        "spec_clear_vs_blank": round(clear / max(self.baseline["blank_clear"], 1), 4)})
        sensors.update(gas_features(gas, env_pre, env_post,
                                    {"gas": self.baseline["gas"], "env": self.baseline["env"]}))
        ident = {"sample_id": sid, "date": self.today, "time": now.strftime("%H:%M:%S"),
                 "study_day": self.day, "produce": produce, "fruit_id": fid,
                 "split": "test" if fid in C.TEST_FRUITS else "train",
                 "stage": stage, "stage_desc": desc, "label": label,
                 "stage_prev": last["stage"] if last else "",
                 "stage_went_back": int(last is not None and stage < int(last["stage"]))}

        good = [f for (_, f) in photos.values() if f.get("vis_ok")]
        row = {**ident, "n_photos": len(photos), "vis_ok_count": len(good), **sensors}
        row.update(photos[1][1])                                  # position-1 vision
        for key in VIS_KEYS:
            vals = [f[f"vis_{key}_mean"] for f in good if f"vis_{key}_mean" in f]
            row[f"vis_allpos_{key}_mean"] = round(st.mean(vals), 3) if vals else ""
        append_row(row, C.CSV_PATH)

        for k, (path, feats) in sorted(photos.items()):
            prow = {**ident, "position": k, "position_desc": pos[k - 1],
                    "image": str(path) if path else "", **feats, **sensors}
            append_row(prow, C.IMAGES_CSV)

        print(f"\n   SAVED {sid}  ({label}, {len(good)}/{len(photos)} photos found the fruit, "
              f"split={ident['split']})")
        print("   Take the fruit out. Leave the lid open while you get the next one.")
        return row

    # ---- quick check
    def check(self):
        self.open()
        dark, lit, cv, _ = self.spectral_block()
        gas = self.board.read_gas()
        env = self.env.read("check")
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        got, feats, warn = self.photo(C.DATA_DIR / "sensor_check.jpg")
        print(f"\n   Colour sensor light : {lit['clear'] - dark['clear']:.0f}  (steadiness {cv:.1%})")
        print("   Gas                 : " + "  ".join(f"{n}={gas[n]}" for n in C.MQ_NAMES))
        print(f"   Chamber             : {env['temp_c']} C, {env['rh']}% humidity, "
              f"BME gas {env['bme_gas_ohm']} ohm")
        print(f"   Photo               : {got or '(practice mode)'}")
        problems = [f"{n} reads almost zero" for n in dead_gas(gas)] + warn
        print("\n   " + ("All sensors answered." if not problems
                         else "PROBLEMS: " + "; ".join(problems)))


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="store_true", help="practice mode, no hardware")
    p.add_argument("--check", action="store_true", help="quick sensor check, saves nothing")
    p.add_argument("--dwell", type=int, default=None, help="override gas wait (s)")
    p.add_argument("--data-dir", default=None)
    a = p.parse_args()

    if a.data_dir:
        set_data_dir(a.data_dir)
    elif a.sim:
        set_data_dir("~/rig_data_practice")
    else:
        set_data_dir(C.DATA_DIR)

    s = Session(a.sim, a.dwell)
    print(f"\n{'=' * 64}\n FRUIT QUALITY DATA COLLECTION   study day {s.day}   {s.today}")
    if a.sim:
        print(" PRACTICE MODE - no hardware, data goes to ~/rig_data_practice")
    print(f"{'=' * 64}\n   Ctrl+C at any time cancels the current fruit (nothing half-saved).")

    try:
        if a.check:
            s.check()
            return 0
        print(f"\n   The gas sensors must be ON for {C.WARMUP_MIN}+ minutes before measuring.")
        if ask(f"   Enter = they have been on {C.WARMUP_MIN}+ min,  w = wait {C.WARMUP_MIN} min now: ",
               {"", "w"}) == "w":
            countdown(C.WARMUP_MIN * 60, "Warming up")
        s.open()
        s.baseline_step()
        while True:
            try:
                fid, produce, last = s.pick_fruit()
                if fid is None:
                    break
                stage, desc, label = s.pick_stage(fid, produce, last)
                s.measure_fruit(fid, produce, stage, desc, label, last)
            except KeyboardInterrupt:
                print("\n\n   Cancelled this fruit. Nothing was saved for it.")
                if s.board is not None:
                    s.board.light("D")
                if ask("   Enter = measure another fruit,  q = finish: ", {"", "q"}) == "q":
                    break
    except KeyboardInterrupt:
        print("\n   Stopping.")
    except Exception as e:
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        import traceback
        with (C.DATA_DIR / "errors.log").open("a") as fh:
            fh.write(f"\n--- {datetime.now().isoformat()} ---\n{traceback.format_exc()}")
        print(f"\n   ERROR: {e}\n   The fruit in progress was NOT saved. "
              f"Details in {C.DATA_DIR / 'errors.log'}")
        return 1
    finally:
        s.close()

    done = measured_today(s.today)
    print(f"\n{'=' * 64}\n SESSION FINISHED")
    for p_, ids in C.FRUITS.items():
        missing = [x for x in ids if x not in done]
        print(f"   {p_:6s} {len(ids) - len(missing)}/{len(ids)} measured today"
              + (f"   missing: {', '.join(missing)}" if missing else ""))
    print(f"   Data folder: {C.DATA_DIR}\n{'=' * 64}")
    return 0


if __name__ == "__main__":
    sys.exit(main())