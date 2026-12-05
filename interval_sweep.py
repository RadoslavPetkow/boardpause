"""Is INTERVAL's score luck? Sweep interval length x start offset on one video.

  python interval_sweep.py                       # test_videos/official2.mp4, intervals 1 2 5 10 s
  python interval_sweep.py --video test_videos/x.mp4 --intervals 2 10 --step 0.5

For interval I and offset o, INTERVAL saves the frames at t = o + k*I (k >= 1). Offsets go from 0 to I
in --step steps. Every distinct frame is transcribed once with the VLM (cached) and judged
(occluded/blurry) once. Writes results/interval_sweep.md and appends one row per interval to
results/bench.csv (averages over offsets). Run after bench.py, which rewrites bench.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from bench import READABLE, Judge, VLMCache, sim
from catcher import Params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="test_videos/official2.mp4")
    ap.add_argument("--intervals", nargs="*", type=float, default=[1, 2, 5, 10])
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--model", default="qwen3-vl:4b-instruct")
    a = ap.parse_args()

    video = Path(a.video)
    gt = json.loads(video.with_suffix(".json").read_text())
    texts = [v["text"] for v in gt["versions"]]
    roi = gt.get("roi")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n_frames / fps

    # all capture times on the step grid, for all intervals/offsets
    def times(I, o):
        out, k = [], 1
        while o + k * I < dur - 1e-6:
            out.append(round(o + k * I, 3))
            k += 1
        return out

    offsets = {I: [round(i * a.step, 3) for i in range(int(round(I / a.step)))] for I in a.intervals}
    all_t = sorted({t for I in a.intervals for o in offsets[I] for t in times(I, o)})

    out_dir = Path("runs/interval_sweep") / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    vlm = VLMCache(a.model)
    from vlm import warm

    warm(a.model)
    judge = Judge(Params.sharp_min)
    judge.set_reference(video, roi)
    info = {}  # t -> (best version index or -1 if not readable, occluded_or_blurry, vlm_seconds)
    print(f"{len(all_t)} distinct frames to judge/transcribe")
    for t in all_t:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n_frames - 1, int(round(t * fps))))
        ok, frame = cap.read()
        if not ok:
            continue
        x, y, w, h = roi or (0, 0, frame.shape[1], frame.shape[0])
        img = frame[y:y + h, x:x + w]
        f = out_dir / f"t_{t:05.1f}s.png"
        cv2.imwrite(str(f), img)
        text, secs = vlm.get(f.read_bytes())
        sims = [sim(text, g) for g in texts]
        bv = int(np.argmax(sims))
        occ, blur = judge(img)
        info[t] = (bv if sims[bv] >= READABLE else -1, int(occ or blur), secs, sims[bv])

    rows_md, csv_rows = [], []
    for I in a.intervals:
        per = []
        for o in offsets[I]:
            ts = [t for t in times(I, o) if t in info]
            got = {info[t][0] for t in ts if info[t][0] >= 0}
            best = [max([info[t][3] for t in ts if info[t][0] == v] or [0.0]) for v in range(len(texts))]
            per.append(dict(o=o, n=len(ts), captured=len(got), bad=sum(info[t][1] for t in ts),
                            vlm_s=sum(info[t][2] for t in ts), read=float(np.mean(best))))
        full = [p for p in per if p["captured"] == len(texts)]
        r = dict(
            interval=I, offsets=len(per), pct_3of3=100.0 * len(full) / len(per),
            captured=np.mean([p["captured"] for p in per]), images=np.mean([p["n"] for p in per]),
            unnecessary=np.mean([p["n"] - p["captured"] for p in per]),
            bad=np.mean([p["bad"] for p in per]), vlm_s=np.mean([p["vlm_s"] for p in per]),
            read=np.mean([p["read"] for p in per]),
            missed_at=[p["o"] for p in per if p["captured"] < len(texts)],
        )
        rows_md.append(r)
        print(f"I={I:g}s: 3/3 in {r['pct_3of3']:.0f}% of {len(per)} offsets, "
              f"images {r['images']:.1f}, missed at offsets {r['missed_at']}", flush=True)
        csv_rows.append(dict(
            video=video.name, config=f"INTERVAL-{I:g}s sweep",
            versions_captured=round(r["captured"], 2), versions_expected=len(texts),
            images_saved=round(r["images"], 1), unnecessary=round(r["unnecessary"], 1),
            occluded_or_blurry=round(r["bad"], 1), vlm_calls=round(r["images"], 1),
            compute_s=round(r["vlm_s"], 1), det_median_ms="", det_p90_ms="",
            readability=round(r["read"], 3),
            per_version=f"3/3 in {r['pct_3of3']:.0f}% of {len(per)} start offsets (avg over offsets)",
        ))

    # OURS from bench.csv for comparison (offset-independent: it reacts to the board, not a clock)
    bench_csv = Path("results/bench.csv")
    ours = None
    rows = list(csv.DictReader(open(bench_csv))) if bench_csv.exists() else []
    for row in rows:
        if row["video"] == video.name and row["config"] == "OURS":
            ours = row
    md = [f"# INTERVAL start-offset sweep on `{video.name}`", "",
          f"For each interval, every start offset from 0 to the interval in {a.step:g} s steps "
          f"(captures at offset + k × interval). A version counts as captured if a saved frame's VLM "
          f"transcription matches its ground truth with difflib ratio ≥ {READABLE}. "
          "Numbers are averages over offsets; INTERVAL+VLM makes one VLM call per image.", "",
          "| Config | Offsets tried | 3/3 versions captured | Avg versions | Avg images saved | "
          "Avg unnecessary | Avg occluded/blurry | VLM calls (with VLM) | Readability |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows_md:
        md.append(f"| INTERVAL {r['interval']:g} s | {r['offsets']} | **{r['pct_3of3']:.0f}%** | "
                  f"{r['captured']:.2f}/{len(texts)} | {r['images']:.1f} | {r['unnecessary']:.1f} | "
                  f"{r['bad']:.1f} | {r['images']:.1f} | {r['read']:.3f} |")
    if ours:
        md.append(f"| OURS (frame mode) | any (no clock) | **{'100' if ours['versions_captured'] == ours['versions_expected'] else '0'}%** | "
                  f"{ours['versions_captured']}/{ours['versions_expected']} | {ours['images_saved']} | "
                  f"{ours['unnecessary']} | {ours['occluded_or_blurry']} | {ours['vlm_calls']} | {ours['readability']} |")
    md += ["", "Offsets where INTERVAL missed at least one version: " + "; ".join(
        f"{r['interval']:g} s → {r['missed_at'] if r['missed_at'] else 'none'}" for r in rows_md), ""]
    Path("results/interval_sweep.md").write_text("\n".join(md))
    print("\n".join(md))

    # append to bench.csv (replace earlier sweep rows for this video)
    if rows:
        fields = list(rows[0].keys())
        rows = [r for r in rows if not (r["video"] == video.name and r["config"].endswith(" sweep"))]
        with open(bench_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
            w.writerows(csv_rows)


if __name__ == "__main__":
    main()
