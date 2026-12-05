"""Benchmark BoardCatcher vs. "save a frame every 10 s" on test_videos/*.mp4 with ground truth.

  python bench.py                                   # all videos with a .json ground truth
  python bench.py --videos test_videos/synthetic_easy.mp4 --configs OURS

Configs
  INTERVAL       save a frame every 10 s
  INTERVAL+VLM   + VLM transcription of each of those frames
  OURS           catcher.py frame mode (spec) + VLM only on commits
  OURS-COMPOSITE catcher.py composite mode + VLM only on commits

Readability is measured for EVERY config by transcribing each saved image with the VLM
(cached by image hash) and comparing to the ground-truth text with difflib. Only INTERVAL+VLM
and OURS* count those VLM calls as pipeline cost.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from catcher import Catcher, Params, PersonDetector, ink_map, is_dark_board, sharpness, solid_dark, PROC_W

READABLE = 0.80  # difflib ratio at which a capture counts as a readable copy of a version
ALL_CONFIGS = ["INTERVAL", "INTERVAL+VLM", "OURS", "OURS-COMPOSITE"]
CACHE = Path("results/vlm_cache.json")


# ----------------------------------------------------------------------------- VLM w/ cache
class VLMCache:
    def __init__(self, model: str):
        self.model = model
        self.d = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    def get(self, png: bytes) -> tuple[str, float]:
        key = self.model + ":" + hashlib.sha1(png).hexdigest()
        if key not in self.d:
            from vlm import transcribe

            text, secs = transcribe(png, self.model)
            self.d[key] = [text, secs]
            CACHE.parent.mkdir(exist_ok=True)
            CACHE.write_text(json.dumps(self.d))
        return tuple(self.d[key])


def norm(s: str) -> str:
    s = s.lower().replace("```", "").replace("$", "")
    s = re.sub(r"</?sup>", "", s).replace("^", "")  # E=mc^2, E=mc<sup>2</sup>, E=mc²  ->  e=mc2
    s = s.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789"))
    s = re.sub(r"^\s*(#+|[-*]\s)\s*", "", s, flags=re.M)  # markdown headings / bullets
    s = s.replace("**", "").replace("\\", "").replace("{", "").replace("}", "")  # LaTeX braces
    return re.sub(r"\s+", "", s)  # spacing is not content: "E = mc2" == "E=mc2"


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


# ----------------------------------------------------------------------------- judge
class Judge:
    """Independent image check of each saved capture: occluded? blurry?"""

    def __init__(self, sharp_min: float):
        self.det = PersonDetector("yolo")
        self.sharp_min = sharp_min
        self.ref = None  # solid-dark regions of the video's first frame (room furniture, not people)

    def set_reference(self, video: Path, roi) -> None:
        ok, f = cv2.VideoCapture(str(video)).read()
        x, y, w, h = roi or (0, 0, f.shape[1], f.shape[0])
        f = f[y:y + h, x:x + w]
        g = cv2.cvtColor(cv2.resize(f, (PROC_W, round(h * PROC_W / w)), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        self.ref = cv2.dilate(solid_dark(g), np.ones((15, 15), np.uint8))

    def __call__(self, img: np.ndarray) -> tuple[bool, bool]:
        h, w = img.shape[:2]
        small = cv2.resize(img, (PROC_W, round(h * PROC_W / w)), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        occ = np.zeros(g.shape, np.uint8)
        for x1, y1, x2, y2 in self.det(small):
            cv2.rectangle(occ, (x1, y1), (x2, y2), 255, -1)
        dark_board = is_dark_board(g)
        dark = np.zeros_like(g) if dark_board else solid_dark(g)
        if self.ref is not None and self.ref.shape == dark.shape:
            dark = cv2.bitwise_and(dark, cv2.bitwise_not(self.ref))
        occluded = (occ > 0).mean() > 0.05 or (dark > 0).mean() > 0.02
        ink = ink_map(g, dark_board)
        blurry = (ink > 0).mean() > Params.ink_empty and sharpness(g, ink) < self.sharp_min
        return bool(occluded), bool(blurry)


# ----------------------------------------------------------------------------- configs
def run_interval(video: Path, roi, out: Path, every_s: float = 10.0):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = int(round(every_s * fps))
    files, idx, compute = [], 0, 0.0
    (out / "captures").mkdir(parents=True, exist_ok=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx > 0 and idx % step == 0:
            t0 = time.perf_counter()
            x, y, w, h = roi or (0, 0, frame.shape[1], frame.shape[0])
            f = out / f"captures/frame_{idx / fps:05.1f}s.png"
            cv2.imwrite(str(f), frame[y:y + h, x:x + w])
            files.append(f)
            compute += time.perf_counter() - t0
        idx += 1
    return files, compute, [], files


def run_ours(video: Path, roi, out: Path, mode: str, det: PersonDetector, sharp_min: float):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ok, frame = cap.read()
    c = Catcher(roi, frame.shape, out, Params(mode=mode, sharp_min=sharp_min), det, notes=False)
    idx = 0
    while ok:
        c.process(frame, idx / fps, idx)
        ok, frame = cap.read()
        idx += 1
    c.close()
    files = [out / f for f in c.saved_files]
    return files, c.proc_s, c.det_ms, files  # the VLM gets the raw frame, like --notes


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="*", default=None)
    ap.add_argument("--configs", nargs="*", default=ALL_CONFIGS)
    ap.add_argument("--model", default="qwen3-vl:4b-instruct")
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--sharp-min", type=float, default=Params.sharp_min)
    a = ap.parse_args()

    videos = [Path(v) for v in a.videos] if a.videos else sorted(Path("test_videos").glob("*.mp4"))
    videos = [v for v in videos if v.with_suffix(".json").exists()]
    if not videos:
        raise SystemExit("No test_videos/*.mp4 with a matching .json ground truth")
    vlm = VLMCache(a.model)
    from vlm import warm

    warm(a.model)  # so the first call's timing doesn't include loading the model
    det = PersonDetector("yolo")
    judge = Judge(a.sharp_min)
    rows, cap_rows = [], []
    for video in videos:
        gt = json.loads(video.with_suffix(".json").read_text())
        gt_texts = [v["text"] for v in gt.get("versions", [])]
        roi = tuple(gt["roi"]) if gt.get("roi") else None
        interval_cache = None
        judge.set_reference(video, roi)
        for cfg in a.configs:
            out = Path("runs") / cfg.replace("+", "_") / video.stem
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            print(f"[{video.name}] {cfg} ...", flush=True)
            if cfg.startswith("INTERVAL"):
                if interval_cache is None:
                    interval_cache = run_interval(video, roi, out, a.interval)
                else:  # same frames: copy them over
                    src = interval_cache[0][0].parent if interval_cache[0] else None
                    if src:
                        shutil.copytree(src, out / "captures", dirs_exist_ok=True)
                files, compute, det_ms, _ = interval_cache
                files = [out / "captures" / f.name for f in files]
                vlm_files = files
            else:
                mode = "composite" if cfg == "OURS-COMPOSITE" else "frame"
                files, compute, det_ms, vlm_files = run_ours(video, roi, out, mode, det, a.sharp_min)

            counts_vlm = cfg != "INTERVAL"
            vlm_calls, vlm_s = 0, 0.0
            best = [0.0] * len(gt_texts)
            n_occ = n_blur = 0
            for f, vf in zip(files, vlm_files):  # every config transcribes the raw saved frame
                png = vf.read_bytes()
                text, secs = vlm.get(png)
                if counts_vlm:
                    vlm_calls += 1
                    vlm_s += secs
                occ, blur = judge(cv2.imread(str(f)))
                n_occ += occ
                n_blur += blur
                sims = [sim(text, g) for g in gt_texts]
                bv = int(np.argmax(sims)) if sims else -1
                if bv >= 0:
                    best[bv] = max(best[bv], sims[bv])
                cap_rows.append(dict(video=video.name, config=cfg, file=str(f), occluded=int(occ),
                                     blurry=int(blur), best_version=bv + 1,
                                     similarity=round(sims[bv], 3) if sims else "",
                                     transcript=text.replace("\n", " / ")))
            captured = sum(b >= READABLE for b in best)
            rows.append(dict(
                video=video.name, config=cfg,
                versions_captured=captured, versions_expected=len(gt_texts),
                images_saved=len(files), unnecessary=len(files) - captured,
                occluded_or_blurry=n_occ + n_blur,
                vlm_calls=vlm_calls,
                compute_s=round(compute + vlm_s, 1),
                det_median_ms=round(float(np.median(det_ms)), 1) if det_ms else "",
                det_p90_ms=round(float(np.percentile(det_ms, 90)), 1) if det_ms else "",
                readability=round(float(np.mean(best)), 3) if best else "",
                per_version=" ".join(f"{b:.2f}" for b in best),
            ))
            print("   ", rows[-1], flush=True)

    # totals over all videos
    for cfg in a.configs:
        rs = [r for r in rows if r["config"] == cfg]
        if len(videos) > 1 and rs:
            dm = [r["det_median_ms"] for r in rs if r["det_median_ms"] != ""]
            dp = [r["det_p90_ms"] for r in rs if r["det_p90_ms"] != ""]
            rows.append(dict(
                video="ALL", config=cfg,
                **{k: sum(r[k] for r in rs) for k in ("versions_captured", "versions_expected", "images_saved",
                                                    "unnecessary", "occluded_or_blurry", "vlm_calls")},
                compute_s=round(sum(r["compute_s"] for r in rs), 1),
                det_median_ms=round(float(np.mean(dm)), 1) if dm else "",
                det_p90_ms=round(float(np.mean(dp)), 1) if dp else "",
                readability=round(float(np.mean([r["readability"] for r in rs])), 3),
                per_version="",
            ))

    Path("results").mkdir(exist_ok=True)
    with open("results/bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open("results/bench_captures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cap_rows[0]))
        w.writeheader()
        w.writerows(cap_rows)
    hdr = ["Video", "Config", "Versions captured", "Images saved", "Unnecessary", "Occluded/blurry",
           "VLM calls", "Compute s", "Detector ms (med/p90)", "Readability"]
    md = ["# BoardCatcher benchmark", "",
          f"VLM `{a.model}`, interval {a.interval:g} s, readable = difflib ratio >= {READABLE}. "
          "Readability = mean over versions of the best difflib similarity between a capture's "
          "VLM transcription and the ground-truth text.", "",
          "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        dms = f"{r['det_median_ms']} / {r['det_p90_ms']}" if r["det_median_ms"] != "" else "-"
        md.append(f"| {r['video']} | {r['config']} | {r['versions_captured']}/{r['versions_expected']} | "
                  f"{r['images_saved']} | {r['unnecessary']} | {r['occluded_or_blurry']} | {r['vlm_calls']} | "
                  f"{r['compute_s']} | {dms} | {r['readability']} |")
    Path("results/bench.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
