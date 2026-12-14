#!/usr/bin/env python3
"""Camera only. Top light on, one shot, no sensors, no CSV.

    python3 cam_test.py                  # -> /tmp/cam_test.jpg
    python3 cam_test.py --roi            # also writes an ROI overlay
    python3 cam_test.py --focus 5.0      # override lens position
    python3 cam_test.py -o /tmp/x.jpg
"""
import argparse
import time

import config as C
import rig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out", default="/tmp/cam_test.jpg")
    p.add_argument("--focus", type=float, default=None)
    p.add_argument("--roi", action="store_true", help="write an ROI overlay too")
    a = p.parse_args()

    board, cam = rig.Board(), rig.Cam()
    try:
        if a.focus is not None:
            cam.cam.set_controls({"AfMode": 0, "LensPosition": a.focus})
            time.sleep(1.0)
        board.light("C")
        time.sleep(C.T_CAM_SETTLE_S)
        cam.capture(a.out)
    finally:
        board.close()
        cam.close()

    print(a.out)
    try:
        import cv2
        img = cv2.imread(a.out)
        h, w = img.shape[:2]
        print(f"  {w}x{h}  mean brightness {img.mean():.1f}  (want 90-160)")
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        r0, r1, c0, c1 = C.ROI
        roi = g[int(h * r0):int(h * r1), int(w * c0):int(w * c1)]
        print(f"  sharpness {cv2.Laplacian(roi, cv2.CV_64F).var():.0f}  (higher = better focus)")
        if a.roi:
            cv2.rectangle(img, (int(w * c0), int(h * r0)),
                          (int(w * c1), int(h * r1)), (0, 0, 255), 6)
            over = a.out.replace(".jpg", "_roi.jpg")
            cv2.imwrite(over, img)
            print(f"  overlay -> {over}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()