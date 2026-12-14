#!/usr/bin/env python3
"""Spectral sensor only. No camera, no gas, no dwell, no CSV.

    python3 spec_test.py              # 3 reads of whatever is on the hole
    python3 spec_test.py -n 5         # 5 reads
    python3 spec_test.py --blank      # label it a blank
    python3 spec_test.py --gain 256   # override config gain for this run
"""
import argparse
import statistics as st
import time

import config as C
import rig

SHOW = ("f1_415", "f2_445", "f3_480", "f4_515",
        "f5_555", "f6_590", "f7_630", "f8_680")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-n", type=int, default=3, help="repeat reads")
    p.add_argument("--gain", type=int, default=None)
    p.add_argument("--blank", action="store_true", help="just a label")
    a = p.parse_args()

    if a.gain:
        C.AS7341_GAIN = a.gain
    board, spec = rig.Board(), rig.Spectral()
    tag = "BLANK" if a.blank else "SAMPLE"
    print(f"{tag}  gain={C.AS7341_GAIN}  n={a.n}")

    runs = []
    try:
        for i in range(a.n):
            board.light("D"); time.sleep(0.3)
            d = spec.read("dark")
            board.light("S"); time.sleep(0.3)
            l = spec.read("lit")
            corr = {c: max(l[c] - d[c], 0) for c in C.SPEC_CHANNELS}
            runs.append((d, l, corr))
            tot = sum(corr[c] for c in SHOW) or 1
            n = {c: corr[c] / tot for c in SHOW}
            print(f"  run {i+1}: dark_clear={d['clear']:5d}  "
                  f"lit_clear={l['clear']:6d}  corrected={corr['clear']:6d}"
                  f"{'   *** SATURATED ***' if l['clear'] >= 65000 else ''}")
            print("          " + "  ".join(f"{c.split('_')[1]}={n[c]:.3f}" for c in SHOW))
    finally:
        board.close()

    print("\n  channel   mean      CV")
    for c in SHOW:
        v = [r[2][c] / (sum(r[2][x] for x in SHOW) or 1) for r in runs]
        m = st.mean(v) or 1
        cv = (st.pstdev(v) / abs(m)) if len(v) > 1 else 0.0
        flag = "  <-- high" if cv > 0.02 else ""
        print(f"  {c:9s} {m:.4f}   {cv:6.2%}{flag}")
    cl = [r[2]["clear"] for r in runs]
    m = st.mean(cl) or 1
    print(f"  clear     {m:7.0f}   {(st.pstdev(cl)/abs(m) if len(cl)>1 else 0):6.2%}")


if __name__ == "__main__":
    main()