"""Record the webcam to test_videos/<name>.mp4 for repeatable tests (q / ESC to stop).

  python record.py --name board_test1 --gt "first board text" --gt "second board text" --gt "third"

Writes test_videos/<name>.json with the ground truth that bench.py needs (one --gt per board
version, in order; edit the JSON afterwards if you prefer). Optional --roi x,y,w,h is stored too.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=time.strftime("rec_%Y%m%d_%H%M%S"))
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--gt", action="append", default=[], help="text of each board version, in order")
    ap.add_argument("--roi", help="x,y,w,h of the board in full-res pixels")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Could not open the camera (grant camera permission to the terminal app).")
    H, W = frame.shape[:2]
    # Measure the real frame rate: webcams often deliver less than they report.
    t0, n = time.monotonic(), 0
    while n < 20 and time.monotonic() - t0 < 3:
        ok, frame = cap.read()
        n += 1
    fps = max(5.0, min(60.0, round(n / (time.monotonic() - t0))))

    out = Path("test_videos") / f"{a.name}.mp4"
    out.parent.mkdir(exist_ok=True)
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    print(f"Recording {W}x{H} @ {fps:g} fps -> {out}   (q / ESC to stop)")
    t0, n = time.monotonic(), 0
    while ok:
        wr.write(frame)
        n += 1
        view = cv2.resize(frame, (640, round(H * 640 / W)))
        cv2.circle(view, (20, 20), 8, (0, 0, 255), -1)
        cv2.putText(view, f"REC {time.monotonic() - t0:5.1f}s", (36, 27), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2)
        cv2.imshow("record", view)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
        ok, frame = cap.read()
    dur = time.monotonic() - t0
    wr.release()
    cap.release()
    cv2.destroyAllWindows()
    if abs(n / dur - fps) / fps > 0.15:
        print(f"warning: real fps was {n / dur:.1f}, file says {fps:g} (video timing will be off)")
    gt = {
        "video": out.name,
        "fps": fps,
        "duration_s": round(dur, 1),
        "roi": [int(v) for v in a.roi.split(",")] if a.roi else None,
        "num_versions": len(a.gt),
        "versions": [{"index": i + 1, "text": t} for i, t in enumerate(a.gt)],
    }
    out.with_suffix(".json").write_text(json.dumps(gt, indent=2))
    print(f"saved {out} ({dur:.0f} s, {n} frames) + {out.with_suffix('.json')}")
    if not a.gt:
        print("No --gt given: fill in 'versions' in the JSON before running bench.py")


if __name__ == "__main__":
    main()
