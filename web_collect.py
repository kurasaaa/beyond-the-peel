#!/usr/bin/env python3
"""Tap-button web version of collect.py. Same steps, same saved files.

Runs on the Pi and serves a page to any phone, tablet or the Pi's own
browser on the same Wi-Fi:

    python3 web_collect.py                  # real rig, port 5000
    python3 web_collect.py --sim --dwell 10 # practice, port 5001, ~/rig_data_practice

Open  http://<pi-ip>:5000  (the address is shown on the start page).

Everything lives on the server: refreshing or closing the page never loses a
fruit in progress, and every button press carries a step number so a double
tap, or a second phone pressing at the same moment, is ignored.
"""
import argparse
import atexit
import logging
import signal
import socket
import statistics as st
import subprocess
import sys
import threading
import time
import traceback
from datetime import date, datetime

from flask import Flask, Response, jsonify, request

import collect as K
import config as C
import rig
from run_sample import append_row, gas_features, spectral_features

SHOW = C.SPEC_CHANNELS[:8]
VIS_KEYS = ("L", "A", "B", "H", "S", "V")


class Cancelled(Exception):
    pass


def btn(a, label, kind="btn", v=None, confirm=None, wait=False):
    return {"a": a, "label": label, "kind": kind, "v": v, "confirm": confirm, "wait": wait}


def lan_address():
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2).stdout
        ip = out.split()[0] if out.split() else None
    except Exception:
        ip = None
    if not ip:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            s.close()
        except Exception:
            ip = "127.0.0.1"
    return ip


# =====================================================================
# engine: one shared measurement session, driven by button presses
# =====================================================================
class Engine:
    def __init__(self, sim, dwell, port):
        self.sim, self.dwell_arg, self.port = sim, dwell, port
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.sess = None            # collect.Session while a session is running
        self.ctx = {}               # the fruit being measured
        self.on_cancel = None
        self.st = {"step": 0}
        self.home()

    # ---------------- view plumbing ----------------
    def view(self, screen, title, text="", buttons=(), grid=None, warn=None,
             note=None, notice=None, countdown=None, busy=False):
        self.st = {"step": self.st["step"] + 1, "screen": screen, "title": title,
                   "text": text, "buttons": list(buttons), "grid": grid, "warn": warn,
                   "note": note, "notice": notice, "countdown": countdown,
                   "busy": busy, "progress": None, "left": None,
                   "practice": self.sim}

    def state(self):
        with self.lock:
            return {**self.st, "now": time.time()}

    def handle(self, step, a, v):
        with self.lock:
            if step != self.st["step"]:
                return False, "That screen is out of date. The page has been refreshed."
            if self.st["busy"] and a != "cancel_job":
                return False, "Please wait, a measurement is running."
            fn = getattr(self, "act_" + str(a), None)
            if fn is None:
                return False, f"Unknown action {a}"
            fn(v)
            return True, ""

    def run_job(self, title, fn, on_done, cancellable=False, on_cancel=None):
        buttons = [btn("cancel_job", "Cancel", "no",
                       confirm="Stop this measurement? Nothing will be saved.")] if cancellable else []
        self.view("busy", title, buttons=buttons, busy=True)
        self.on_cancel = on_cancel
        self.cancel.clear()

        def progress(label, left=None):
            with self.lock:
                self.st["progress"], self.st["left"] = label, left

        def work():
            try:
                res = fn(progress)
                with self.lock:
                    on_done(res)
            except Cancelled:
                with self.lock:
                    (self.on_cancel or self.home)()
            except Exception as e:
                tb = traceback.format_exc()
                with self.lock:
                    self.fail(e, tb)
        threading.Thread(target=work, daemon=True).start()

    def wait(self, seconds, progress, label):
        end = time.monotonic() + seconds
        while True:
            left = end - time.monotonic()
            if left <= 0:
                break
            if self.cancel.is_set():
                raise Cancelled()
            progress(label, int(left + 0.999))
            time.sleep(min(0.5, left))

    def fail(self, e, tb):
        try:
            C.DATA_DIR.mkdir(parents=True, exist_ok=True)
            with (C.DATA_DIR / "errors.log").open("a") as fh:
                fh.write(f"\n--- {datetime.now().isoformat()} ---\n{tb}")
        except Exception:
            pass
        self.shutdown_hw()
        self.ctx = {}
        self.view("error", "Something went wrong", str(e),
                  [btn("home", "Back to start")],
                  note=f"The fruit in progress was NOT saved. Details are in "
                       f"{C.DATA_DIR / 'errors.log'}. Tell your teacher if it happens again.")

    def shutdown_hw(self):
        if self.sess is not None:
            try:
                self.sess.close()
            except Exception:
                pass

    def hw_session(self):
        """A collect.Session for hardware checks that does NOT start the study clock."""
        s = K.Session.__new__(K.Session)
        s.sim, s.dwell, s.hw, s.board, s.baseline = self.sim, 0, None, None, None
        return s

    # ---------------- start page ----------------
    def study_status(self):
        if not C.STUDY_PATH.exists():
            return None
        return K.study_day(date.today())

    def home(self, notice=None):
        self.ctx = {}
        day = self.study_status()
        today = date.today().isoformat()
        done = K.measured_today(today)
        counts = "   ".join(f"{p} {len([x for x in ids if x in done])}/{len(ids)}"
                           for p, ids in C.FRUITS.items())
        text = (f"Study day {day}   |   {today}\nMeasured today:  {counts}" if day else
                f"{today}\nThe study has not started. Day 1 begins the first time "
                "someone presses Start today's session.")
        self.view("home", "Fruit Quality Data Collection", text,
                  [btn("start", "START TODAY'S SESSION", "yes"),
                   btn("check", "Sensor check")],
                  note=f"Phones and tablets on this Wi-Fi: open  http://{lan_address()}:{self.port}",
                  notice=notice)

    def act_home(self, v=None):
        self.shutdown_hw()
        self.home()

    # ---------------- session start ----------------
    def act_start(self, v=None):
        def job(progress):
            progress("Connecting to the sensors...")
            self.sess = K.Session(self.sim, self.dwell_arg)
            self.sess.open()
        self.run_job("Starting the sensors", job, lambda _: self.warmup())

    def warmup(self):
        m = C.WARMUP_MIN
        self.view("warmup", "Gas sensor warm-up",
                  f"The gas sensors must be switched on for at least {m} minutes "
                  f"before measuring.\n\nHave they been on for {m} minutes or more?",
                  [btn("warm_yes", f"YES, on for {m}+ minutes", "yes"),
                   btn("warm_timer", f"NO, start a {m}-minute timer")])

    def act_warm_yes(self, v=None):
        self.baseline_menu()

    def act_warm_timer(self, v=None):
        self.ctx["warm_until"] = time.time() + C.WARMUP_MIN * 60
        self.view("warming", "Warming up", "Leave the lid closed. Continue unlocks when "
                  "the timer ends.", [btn("warm_done", "Continue", "yes", wait=True)],
                  countdown={"until": self.ctx["warm_until"], "label": "left"})

    def act_warm_done(self, v=None):
        if time.time() + 1 >= self.ctx.get("warm_until", 0):
            self.baseline_menu()

    # ---------------- empty-chamber reference ----------------
    def baseline_menu(self):
        rows = [r for r in K.read_csv(C.BASELINES_CSV) if r.get("date") == self.sess.today]
        if rows:
            self.ctx["base_row"] = rows[-1]
            return self.view("base_choice", "Empty-chamber reference",
                             f"A reference was already taken today at {rows[-1]['time']}.",
                             [btn("base_use", "USE IT", "yes"), btn("base_new", "Take a new one")])
        self.baseline_instr()

    def act_base_use(self, v=None):
        self.sess.use_baseline(self.ctx["base_row"])
        self.pick_fruit()

    def act_base_new(self, v=None):
        self.baseline_instr()

    def baseline_instr(self):
        mins = max(1, round((self.sess.dwell + C.BME_SETTLE_S + 10) / 60))
        self.view("base_instr", "Step 1: Empty-chamber reference",
                  "1.  Take EVERYTHING out of the chamber.\n"
                  "2.  Wipe the shelf and the hole clean.\n"
                  "3.  Close the lid.\n\n"
                  f"This takes about {mins} min. Do not open the lid.",
                  [btn("base_go", "The chamber is empty and closed", "yes")])

    def act_base_go(self, v=None):
        self.run_job("Measuring the empty chamber", self.job_baseline, self.baseline_done,
                     cancellable=True, on_cancel=self.baseline_menu)

    def job_baseline(self, progress):
        s = self.sess
        progress("Reading the colour sensor...")
        dark, lit, cv, shape = s.spectral_block()
        self.wait(s.dwell, progress, "Empty chamber: air settling (keep the lid closed)")
        gas = s.board.read_gas()
        progress("Reading the BME680 gas sensor...")
        env = s.env.read("base", settle_s=C.BME_SETTLE_S)
        now = datetime.now()
        row = {"baseline_id": now.strftime("BL_%Y%m%d_%H%M%S"), "date": s.today,
               "time": now.strftime("%H:%M:%S"), "study_day": s.day,
               **{f"{n}_adc": gas[n] for n in C.MQ_NAMES}, **env,
               "blank_clear": round(lit["clear"] - dark["clear"], 1),
               "blank_cv_max": round(cv, 4),
               **{f"blank_{c}_n": round(shape[c], 6) for c in SHOW}}
        append_row(row, C.BASELINES_CSV)
        rig.save_baseline(gas, env)
        s.use_baseline(row)
        return row

    def baseline_done(self, row):
        gas = {n: row[f"{n}_adc"] for n in C.MQ_NAMES}
        dead = K.dead_gas(gas)
        self.view("base_done", "Reference saved",
                  f"Empty-chamber light: {row['blank_clear']:.0f}\nGas:  "
                  + "   ".join(f"{k} {v}" for k, v in gas.items()),
                  [btn("to_fruits", "CONTINUE", "yes")],
                  warn=(f"{', '.join(dead)} reads almost zero. That sensor is probably "
                        "disconnected. Fix it before measuring fruit.") if dead else None)

    def act_to_fruits(self, v=None):
        self.pick_fruit()

    # ---------------- choosing the fruit ----------------
    def pick_fruit(self, notice=None):
        self.ctx = {}
        done = K.measured_today(self.sess.today)
        grid = [{"title": p.title(),
                 "buttons": [btn("fruit", fid + (" \u2713" if fid in done else ""),
                                 "done" if fid in done else "btn", v=fid) for fid in ids]}
                for p, ids in C.FRUITS.items()]
        self.view("pick_fruit", "Which fruit?",
                  "Tap the ID written on the fruit's label. Green = already measured today.",
                  [btn("finish", "Finish session", "no")], grid=grid, notice=notice)

    def act_fruit(self, fid):
        p = K.produce_of(fid)
        if p is None:
            return
        self.ctx = {"fid": fid, "produce": p}
        if fid in K.measured_today(self.sess.today):
            return self.view("remeasure", f"{fid} was already measured today",
                             "Measure it again?",
                             [btn("remeasure_yes", "Yes, measure again", "yes"),
                              btn("to_fruits", "Back", "no")])
        self.history_step()

    def act_remeasure_yes(self, v=None):
        self.history_step()

    def history_step(self):
        fid = self.ctx["fid"]
        last = K.last_measurement(fid)
        self.ctx["last"] = last
        if last is None:
            if self.sess.day == 1:
                return self.pick_stage(notice=f"{fid}: first measurement.")
            return self.view("never", f"{fid} has NEVER been measured before",
                             "Did you tap the right ID?\n\nOnly choose 'new fruit' if this "
                             "fruit really starts today.",
                             [btn("to_fruits", "Wrong ID, go back", "yes"),
                              btn("new_yes", "Yes, it is a new fruit")])
        self.view("history", f"Is this {fid}?",
                  f"Last measured: Day {last['study_day']} "
                  f"({K.when(last['date'], self.sess.today_d)})\n"
                  f"Stage {last['stage']}: {last['stage_desc']}  ->  {last['label']}\n\n"
                  "Does that match the fruit in your hand?",
                  [btn("hist_yes", "Yes, this is the fruit", "yes"),
                   btn("to_fruits", "No, go back", "no")])

    def act_new_yes(self, v=None):
        self.pick_stage()

    def act_hist_yes(self, v=None):
        self.pick_stage()

    # ---------------- ripeness stage ----------------
    def pick_stage(self, notice=None):
        fid, p = self.ctx["fid"], self.ctx["produce"]
        self.view("pick_stage", f"{fid}: ripeness stage",
                  "Hold the fruit next to the printed colour chart, under the room light, "
                  "and tap the closest match.",
                  [btn("stage", f"{n}.  {desc}", "list", v=n) for n, desc, _ in C.STAGES[p]]
                  + [btn("to_fruits", "Back", "no")], notice=notice)

    def act_stage(self, n):
        n = int(n)
        desc, label = K.stage_info(self.ctx["produce"], n)
        if desc is None:
            return
        self.ctx.update(stage=n, desc=desc, label=label)
        last = self.ctx.get("last")
        if last is not None and n < int(last["stage"]):
            return self.view("backward", "Check the stage",
                             f"{self.ctx['fid']} was stage {last['stage']} on Day "
                             f"{last['study_day']}. You chose stage {n} today.\n\n"
                             "Ripeness does not go backward. Check the label on the fruit.",
                             [btn("stage_again", "Choose again", "yes"),
                              btn("confirm", f"Stage {n} is correct")])
        self.confirm()

    def act_stage_again(self, v=None):
        self.pick_stage()

    def act_confirm(self, v=None):
        self.confirm()

    def confirm(self):
        c = self.ctx
        self.view("confirm", "Is this correct?",
                  f"{c['produce'].title()}  {c['fid']}\n\nStage {c['stage']}: {c['desc']}\n"
                  f"Class: {c['label'].upper()}",
                  [btn("begin", "YES, start measuring", "yes"),
                   btn("stage_again", "Choose again", "no")])

    # ---------------- measuring ----------------
    def act_begin(self, v=None):
        c, s = self.ctx, self.sess
        base = f"{s.today.replace('-', '')}_{c['fid']}"
        taken = {r["sample_id"] for r in K.read_csv(C.CSV_PATH)}
        sid, k = base, 2
        while sid in taken:
            sid, k = f"{base}_{k}", k + 1
        c.update(sid=sid, folder=C.SESSIONS_DIR / s.today, pos=C.POSITIONS[c["produce"]],
                 photos={}, k=1)
        self.position()

    def position(self, note=None):
        c = self.ctx
        k, n = c["k"], len(c["pos"])
        if k == 1:
            title = f"Position 1 of {n}  (colour sensor + photo)"
            text = f"{c['fid']}:  {c['pos'][0]}\n\nPut it exactly like this every day.\nClose the lid, then tap the button."
            note = note or "Position 1 matters most: the colour sensor under the hole reads the fruit here."
        else:
            title = f"Position {k} of {n}  (photo only)"
            text = f"{c['fid']}:  {c['pos'][k - 1]}\n\nThe lid may stay open."
        self.view("position", title, text,
                  [btn("placed", "Fruit placed" + (", lid closed" if k == 1 else ""), "yes"),
                   btn("cancel_fruit", "Cancel this fruit", "no",
                       confirm="Stop measuring this fruit? Nothing will be saved.")],
                  note=note)

    def act_placed(self, v=None):
        if self.ctx["k"] == 1:
            self.run_job("Reading colour sensor and taking photo 1", self.job_p1, self.after_photo)
        else:
            self.run_job(f"Taking photo {self.ctx['k']}", self.job_pk, self.after_photo)

    def job_p1(self, progress):
        c, s = self.ctx, self.sess
        progress("Reading the colour sensor...")
        c["env_pre"] = s.env.read("pre")
        dark, lit, cv, shape = s.spectral_block()
        l1 = sum(abs(shape[ch] - s.baseline["shape"][ch]) for ch in SHOW)
        progress("Taking photo 1...")
        got, feats, warn = s.photo(c["folder"] / f"{c['sid']}_p1.jpg")
        c.update(dark=dark, lit=lit, cv=cv, l1=l1)
        c["photos"][1] = (got, feats)
        if any(lit[ch] >= 65000 for ch in C.SPEC_CHANNELS):
            warn.append("Colour sensor is saturated (too bright).")
        if cv > C.SPEC_CV_WARN:
            warn.append(f"Colour readings were unsteady ({cv:.1%}). Lid closed? Fruit still?")
        if l1 < C.SPEC_BLANK_L1_WARN:
            warn.append("Colour reading looks like an EMPTY chamber. Is the fruit over the hole?")
        return warn

    def job_pk(self, progress):
        c = self.ctx
        got, feats, warn = self.sess.photo(c["folder"] / f"{c['sid']}_p{c['k']}.jpg")
        c["photos"][c["k"]] = (got, feats)
        return warn

    def after_photo(self, warn):
        if warn:
            return self.view("qc", "Check this", "\n\n".join(warn),
                             [btn("redo", f"Redo position {self.ctx['k']}", "yes"),
                              btn("go_on", "Continue anyway")])
        self.next_step()

    def act_redo(self, v=None):
        self.position()

    def act_go_on(self, v=None):
        self.next_step()

    def next_step(self):
        c = self.ctx
        if c["k"] == 1:
            return self.run_job("Gas reading - do NOT open the lid", self.job_gas,
                                self.after_gas, cancellable=True,
                                on_cancel=lambda: self.pick_fruit(
                                    notice=f"Cancelled {c['fid']}. Nothing was saved."))
        if c["k"] < len(c["pos"]):
            c["k"] += 1
            return self.position()
        self.run_job("Saving", self.job_save, self.saved)

    def job_gas(self, progress):
        c, s = self.ctx, self.sess
        s.board.light("D")
        self.wait(s.dwell, progress, "Gas reading - keep the lid CLOSED")
        c["gas"] = s.board.read_gas()
        progress("Reading the BME680 gas sensor...")
        c["env_post"] = s.env.read("post", settle_s=C.BME_SETTLE_S)
        return c["gas"]

    def after_gas(self, gas):
        dead = K.dead_gas(gas)
        self.ctx["k"] = 2
        self.position(note="Gas reading done: " + "  ".join(f"{n}={gas[n]}" for n in C.MQ_NAMES)
                      + (f"   WARNING: {', '.join(dead)} reads almost zero." if dead else ""))

    def job_save(self, progress):
        c, s = self.ctx, self.sess
        now = datetime.now()
        dark, lit, last = c["dark"], c["lit"], c.get("last")
        sensors = {"baseline_id": s.baseline["id"], "dwell_s": s.dwell}
        sensors.update(spectral_features(dark, lit))
        clear = max(lit["clear"] - dark["clear"], 0)
        sensors.update({"spec_cv_max": round(c["cv"], 4), "spec_blank_l1": round(c["l1"], 4),
                        "spec_clear_vs_blank": round(clear / max(s.baseline["blank_clear"], 1), 4)})
        sensors.update(gas_features(c["gas"], c["env_pre"], c["env_post"],
                                    {"gas": s.baseline["gas"], "env": s.baseline["env"]}))
        ident = {"sample_id": c["sid"], "date": s.today, "time": now.strftime("%H:%M:%S"),
                 "study_day": s.day, "produce": c["produce"], "fruit_id": c["fid"],
                 "split": "test" if c["fid"] in C.TEST_FRUITS else "train",
                 "stage": c["stage"], "stage_desc": c["desc"], "label": c["label"],
                 "stage_prev": last["stage"] if last else "",
                 "stage_went_back": int(last is not None and c["stage"] < int(last["stage"]))}
        photos = c["photos"]
        good = [f for (_, f) in photos.values() if f.get("vis_ok")]
        row = {**ident, "n_photos": len(photos), "vis_ok_count": len(good), **sensors}
        row.update(photos[1][1])
        for key in VIS_KEYS:
            vals = [f[f"vis_{key}_mean"] for f in good if f"vis_{key}_mean" in f]
            row[f"vis_allpos_{key}_mean"] = round(st.mean(vals), 3) if vals else ""
        append_row(row, C.CSV_PATH)
        for k, (path, feats) in sorted(photos.items()):
            prow = {**ident, "position": k, "position_desc": c["pos"][k - 1],
                    "image": str(path) if path else "", **feats, **sensors}
            append_row(prow, C.IMAGES_CSV)
        return row

    def saved(self, row):
        self.ctx = {}
        self.view("saved", f"SAVED  {row['fruit_id']}  ({row['label']})",
                  "Take the fruit out and put it back in its tray.\n"
                  "Write it on the daily log sheet.",
                  [btn("to_fruits", "NEXT FRUIT", "yes"), btn("finish", "Finish session", "no")],
                  note=("Practice mode: no real photos were taken." if self.sim else
                        f"Photos that found the fruit: {row['vis_ok_count']}/{row['n_photos']}")
                       + f"   |   split: {row['split']}")

    def act_cancel_fruit(self, v=None):
        fid = self.ctx.get("fid", "")
        try:
            self.sess.board.light("D")
        except Exception:
            pass
        self.pick_fruit(notice=f"Cancelled {fid}. Nothing was saved.")

    def act_cancel_job(self, v=None):
        self.cancel.set()

    # ---------------- finishing ----------------
    def act_finish(self, v=None):
        self.run_job("Switching off", lambda p: self.shutdown_hw(), lambda _: self.summary())

    def summary(self):
        today = self.sess.today if self.sess else date.today().isoformat()
        done = K.measured_today(today)
        lines = []
        for p, ids in C.FRUITS.items():
            missing = [x for x in ids if x not in done]
            lines.append(f"{p.title()}: {len(ids) - len(missing)}/{len(ids)} measured"
                         + (f"\nNot measured: {', '.join(missing)}" if missing else ""))
        self.sess = None
        self.view("summary", "Session finished", "\n\n".join(lines),
                  [btn("home", "Back to start")],
                  note="Back up ~/rig_data to the USB drive and fill in the log sheet.")

    # ---------------- sensor check ----------------
    def act_check(self, v=None):
        def job(progress):
            s = self.hw_session()
            progress("Checking all sensors...")
            s.open()
            try:
                dark, lit, cv, _ = s.spectral_block()
                gas = s.board.read_gas()
                env = s.env.read("check")
                C.DATA_DIR.mkdir(parents=True, exist_ok=True)
                got, feats, warn = s.photo(C.DATA_DIR / "sensor_check.jpg")
            finally:
                s.close()
            return {"clear": lit["clear"] - dark["clear"], "cv": cv, "gas": gas,
                    "env": env, "photo": got, "warn": warn}

        def done(r):
            problems = [f"{n} reads almost zero" for n in K.dead_gas(r["gas"])] + r["warn"]
            self.view("check", "Sensor check",
                      f"Colour sensor light: {r['clear']:.0f}   (steadiness {r['cv']:.1%})\n"
                      "Gas:  " + "   ".join(f"{n} {r['gas'][n]}" for n in C.MQ_NAMES) + "\n"
                      f"Chamber: {r['env']['temp_c']} C, {r['env']['rh']}% humidity\n"
                      f"Photo: {r['photo'] or '(practice mode)'}",
                      [btn("home", "Back to start")],
                      warn="; ".join(problems) if problems else None,
                      note=None if problems else "All sensors answered.")
        self.run_job("Sensor check", job, done)


# =====================================================================
# web layer
# =====================================================================
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fruit Data Collection</title>
<style>
:root{--bg:#12171c;--card:#1b232b;--fg:#f2f2f2;--muted:#9aa4ad;--yes:#1f8a4c;--no:#9b2d2d;
      --btn:#2f4254;--done:#3d6b4b;--warn:#d9a520}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:18px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:720px;margin:0 auto;padding:16px 16px 40px}
.practice{background:var(--warn);color:#000;text-align:center;font-weight:700;padding:6px;border-radius:8px;margin-bottom:10px}
h1{font-size:1.45em;margin:.4em 0 .5em;line-height:1.25}
.text{white-space:pre-line;margin:0 0 14px}
.box{border-radius:10px;padding:12px 14px;margin:10px 0;white-space:pre-line}
.warn{background:#3a2f0b;border-left:6px solid var(--warn)}
.note{color:var(--muted);font-size:.9em;white-space:pre-line;margin:10px 0}
.notice{background:#16324a;border-left:6px solid #4aa3df}
button{display:block;width:100%;min-height:58px;margin:10px 0;border:0;border-radius:12px;
       color:#fff;font:700 1.05em system-ui,sans-serif;padding:12px;background:var(--btn);cursor:pointer}
button.yes{background:var(--yes)} button.no{background:var(--no)} button.done{background:var(--done)}
button.list{text-align:left;font-weight:600;min-height:52px}
button:disabled{opacity:.45}
.grid h2{font-size:1em;color:var(--muted);margin:14px 0 2px}
.grid .row{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}
.grid button{margin:0;min-height:64px;padding:4px}
@media (max-width:420px){.grid .row{grid-template-columns:repeat(3,1fr)}}
.busy{text-align:center;padding:30px 0}
.spin{width:54px;height:54px;border:6px solid #2f4254;border-top-color:var(--warn);border-radius:50%;
      animation:s 1s linear infinite;margin:0 auto 18px} @keyframes s{to{transform:rotate(360deg)}}
.big{font-size:2.1em;font-weight:800;color:var(--warn);font-variant-numeric:tabular-nums}
.prog{white-space:pre-line;font-size:1.05em}
#offline{display:none;background:var(--no);text-align:center;padding:8px;border-radius:8px}
</style></head><body><main>
<div id="offline">Lost connection to the Pi. Retrying...</div>
<div id="app">Loading...</div></main>
<script>
let S=null, offset=0, sending=false, lastKey="";
const app=document.getElementById("app");
function esc(s){return String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function fmt(sec){sec=Math.max(0,Math.ceil(sec));return Math.floor(sec/60)+":"+String(sec%60).padStart(2,"0")}
function cdLeft(){return S&&S.countdown?S.countdown.until-(Date.now()/1000+offset):0}
function button(b){
  const dis=(b.wait&&cdLeft()>0)||sending?" disabled":"";
  return `<button class="${esc(b.kind)}" data-a="${esc(b.a)}" data-v="${esc(b.v??"")}"
          data-c="${esc(b.confirm??"")}"${dis}>${esc(b.label)}</button>`}
function render(){
  if(!S)return;
  let h=S.practice?'<div class="practice">PRACTICE MODE - no hardware, not real data</div>':"";
  h+=`<h1>${esc(S.title)}</h1>`;
  if(S.notice)h+=`<div class="box notice">${esc(S.notice)}</div>`;
  if(S.busy){
    h+=`<div class="busy"><div class="spin"></div>`;
    if(S.left!=null)h+=`<div class="big">${fmt(S.left)}</div>`;
    h+=`<div class="prog">${esc(S.progress||"Working...")}</div></div>`;
  }
  if(S.text)h+=`<p class="text">${esc(S.text)}</p>`;
  if(S.warn)h+=`<div class="box warn">${esc(S.warn)}</div>`;
  if(S.countdown)h+=`<div class="busy"><div class="big" id="cd">${fmt(cdLeft())}</div>${esc(S.countdown.label)}</div>`;
  if(S.grid){h+='<div class="grid">';for(const g of S.grid){h+=`<h2>${esc(g.title)}</h2><div class="row">`;
      for(const b of g.buttons)h+=button(b);h+="</div>";}h+="</div>";}
  for(const b of S.buttons||[])h+=button(b);
  if(S.note)h+=`<p class="note">${esc(S.note)}</p>`;
  app.innerHTML=h;
}
async function poll(){
  try{
    const r=await fetch("/api/state",{cache:"no-store"}); const s=await r.json();
    offset=s.now-Date.now()/1000; document.getElementById("offline").style.display="none";
    const key=JSON.stringify([s.step,s.progress,s.left]);
    if(key!==lastKey){lastKey=key;S=s;render();}
    else if(S&&S.countdown){render();}
  }catch(e){document.getElementById("offline").style.display="block";}
}
app.addEventListener("click",async e=>{
  const b=e.target.closest("button"); if(!b||b.disabled||sending)return;
  if(b.dataset.c&&!confirm(b.dataset.c))return;
  sending=true; render();
  try{
    const r=await fetch("/api/action",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({step:S.step,a:b.dataset.a,v:b.dataset.v||null})});
    const j=await r.json(); if(!j.ok&&j.msg)console.log(j.msg);
  }catch(e){}
  sending=false; lastKey=""; await poll();
});
poll(); setInterval(poll,1000);
</script></body></html>"""


def make_app(engine):
    app = Flask(__name__)

    @app.get("/")
    def index():
        return Response(PAGE, mimetype="text/html")

    @app.get("/api/state")
    def api_state():
        return jsonify(engine.state())

    @app.post("/api/action")
    def api_action():
        d = request.get_json(silent=True) or {}
        try:
            ok, msg = engine.handle(int(d.get("step", -1)), d.get("a"), d.get("v"))
        except Exception as e:
            with engine.lock:
                engine.fail(e, traceback.format_exc())
            ok, msg = False, str(e)
        return jsonify({"ok": ok, "msg": msg}), (200 if ok else 409)

    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="store_true", help="practice mode, no hardware")
    p.add_argument("--dwell", type=int, default=None, help="override gas wait (s)")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--data-dir", default=None)
    a = p.parse_args()

    if a.data_dir:
        K.set_data_dir(a.data_dir)
    elif a.sim:
        K.set_data_dir("~/rig_data_practice")
    else:
        K.set_data_dir(C.DATA_DIR)
    port = a.port or (5001 if a.sim else 5000)

    engine = Engine(a.sim, a.dwell, port)

    def stop(*_):
        engine.shutdown_hw()               # lights off on shutdown or reboot
        sys.exit(0)
    atexit.register(engine.shutdown_hw)
    signal.signal(signal.SIGTERM, stop)

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    print(f"Fruit data collection running.  Open http://{lan_address()}:{port}"
          + ("   [PRACTICE MODE]" if a.sim else ""), flush=True)
    make_app(engine).run(host="0.0.0.0", port=port, threaded=True)


if __name__ == "__main__":
    main()