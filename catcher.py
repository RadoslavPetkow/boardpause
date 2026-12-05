"""BoardCatcher: watch a whiteboard, save ONE clean image of each board version before it's erased.

  python catcher.py                      # webcam 0, select the board with the mouse (ENTER = full frame)
  python catcher.py --video test_videos/synthetic_easy.mp4
  python catcher.py --notes              # + one VLM transcription per capture -> notes/lesson.md
  python catcher.py --mode composite     # build the board from unoccluded tiles (person never leaves)

Keys: q/ESC quit (commits the current candidate), s force-save the candidate.
"""

from __future__ import annotations

import argparse
import csv
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PROC_W = 640  # processing width
SSIM_W = 320  # width at which SSIM is computed (robust to 1-px camera jitter)


@dataclass
class Params:
    mode: str = "frame"  # "frame" (spec) or "composite"
    person_overlap: float = 0.05  # person box covering > 5% of ROI = occluded
    stable_s: float = 0.7  # no motion / occlusion for this long
    motion_diff: int = 25  # gray-level change that counts as motion
    motion_frac: float = 0.002  # fraction of ROI pixels moving = MOVING
    sharp_min: float = 80.0  # Laplacian variance around ink strokes
    dark_min: float = 50.0  # mean ROI brightness
    ink_empty: float = 0.004  # ink fraction below which the board is "empty"
    ink_drop: float = 0.30  # (a) erasing started
    ssim_replace: float = 0.60  # (b) content replaced
    ssim_dup: float = 0.90  # skip commit: already saved
    det_every: int = 2  # run the person detector every N frames
    cell: int = 32  # composite tile size (px at PROC_W)
    observe_every_s: float = 0.25  # composite: how often to update + evaluate the board
    baseline: bool = True  # ignore static "ink" (board frame, room clutter) seen since the start
    board: str = "auto"  # "dark" (chalk on blackboard), "light" (marker on whiteboard), "auto"
    seated_frac: float = 0.15  # ignore person boxes whose top edge is in the lowest 15% of the ROI
    debounce_s: float = 8.0  # minimum time between saved captures
    ssim_dup_mask: float = 0.85  # skip commit: SSIM of ink masks vs last saved capture
    buffer_s: float = 10.0  # rolling buffer of real frames to pick the saved image from
    buffer_hz: float = 4.0
    chalk_c: int = -30  # dark boards: top-hat must exceed local mean by 30 to count as chalk
    ink_empty_dark: float = 0.002  # chalk is thin: "empty" threshold on dark boards


# ----------------------------------------------------------------------------- vision helpers


def is_dark_board(gray: np.ndarray) -> bool:
    return float(np.median(gray)) < 110


def ink_map(gray: np.ndarray, dark: bool = False, chalk_c: int = -30) -> np.ndarray:
    """Binary map of strokes: dark marker on a light board, or bright chalk on a dark board."""
    if dark:  # top-hat keeps thin bright strokes and drops smooth board / smudge gradients
        th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        # chalk must be clearly brighter than its surroundings: eraser smudge streaks are not
        return cv2.adaptiveThreshold(th, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 25, chalk_c)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15
    )


def clean_image(bgr: np.ndarray, dark: bool) -> np.ndarray:
    """Readable version of a capture: CLAHE + binarized strokes as black text on white."""
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    k = max(9, (bgr.shape[1] // 75) | 1)  # top-hat size ~ a bit thicker than a stroke
    op = cv2.MORPH_TOPHAT if dark else cv2.MORPH_BLACKHAT
    th = cv2.morphologyEx(g, op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    b = cv2.adaptiveThreshold(th, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 51, -12)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return 255 - b


def mask_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM of two ink masks, averaged over where either has ink (empty board would dominate)."""
    if a.shape != b.shape:
        return 0.0
    h, w = a.shape
    size = (SSIM_W, max(1, round(h * SSIM_W / w)))
    fa = cv2.GaussianBlur(cv2.resize(a, size, interpolation=cv2.INTER_AREA).astype(np.float32), (3, 3), 0.8)
    fb = cv2.GaussianBlur(cv2.resize(b, size, interpolation=cv2.INTER_AREA).astype(np.float32), (3, 3), 0.8)
    m = cv2.dilate(((fa > 40) | (fb > 40)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if m.sum() < 30:
        return 1.0
    return float(ssim_map(fa, fb)[m].mean())


def solid_dark(gray: np.ndarray) -> np.ndarray:
    """Large solid dark regions (bodies, sleeves) that are NOT thin marker strokes."""
    thr = 0.45 * float(np.median(gray))
    m = (gray < thr).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, k)


def sharpness(gray: np.ndarray, ink: np.ndarray) -> float:
    """Laplacian variance measured around the strokes (a blank board is not 'blurry')."""
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    near = cv2.dilate(ink, np.ones((5, 5), np.uint8)) > 0
    if near.sum() < 200:
        return float(lap.var())
    return float(lap[near].var())


def _ssim_prep(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    g = cv2.resize(gray, (SSIM_W, max(1, round(h * SSIM_W / w))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g.astype(np.float32), (3, 3), 0.8)


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (7, 7), 1.5)  # noqa: E731
    mu_a, mu_b = blur(a), blur(b)
    saa = blur(a * a) - mu_a**2
    sbb = blur(b * b) - mu_b**2
    sab = blur(a * b) - mu_a * mu_b
    return ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a**2 + mu_b**2 + C1) * (saa + sbb + C2))


def preserved(a: "Obs", b: "Obs") -> float:
    """SSIM between a and b, averaged over a's ink: ~1 if a's content is still there in b.
    Plain SSIM is dominated by the empty white board, so we only look where a has writing."""
    if a.ssim_img.shape != b.ssim_img.shape:
        return 0.0
    m = cv2.resize(a.ink, (a.ssim_img.shape[1], a.ssim_img.shape[0]), interpolation=cv2.INTER_AREA)
    m = cv2.dilate((m > 40).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if m.sum() < 30:
        return 1.0
    return float(ssim_map(a.ssim_img, b.ssim_img)[m].mean())


# ----------------------------------------------------------------------------- person detector


class PersonDetector:
    """'yolo' (ultralytics yolov8n), 'focoos' (fai-detr-m-coco, separate venv) or 'none'."""

    def __init__(self, backend: str = "yolo", imgsz: int = 416):
        self.backend = backend
        self.imgsz = imgsz
        self.model = None
        if backend == "yolo":
            from ultralytics import YOLO

            self.model = YOLO("yolov8n.pt")
        elif backend == "focoos":
            from focoos import ModelManager

            self.model = ModelManager.get("fai-detr-m-coco")

    def __call__(self, bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self.model is None:
            return []
        if self.backend == "yolo":
            r = self.model(bgr, verbose=False, classes=[0], conf=0.35, imgsz=self.imgsz)[0]
            return [tuple(map(int, b)) for b in r.boxes.xyxy.cpu().numpy()]
        res = self.model.infer(bgr, threshold=0.4)
        out = []
        for d in res.detections:
            if getattr(d, "cls_id", None) == 0 or getattr(d, "label", "") == "person":
                out.append(tuple(map(int, d.bbox)))
        return out


# ----------------------------------------------------------------------------- core


@dataclass
class Obs:
    """One clean view of the board."""

    t: float
    frame_idx: int
    gray: np.ndarray  # ROI at PROC_W scale
    ink: np.ndarray
    ink_score: float
    sharp: float
    full: np.ndarray  # full-res ROI (BGR); a mosaic in composite mode, never saved then
    ssim_img: np.ndarray = field(default=None)
    real: bool = True  # full is one real camera frame

    def __post_init__(self):
        if self.ssim_img is None:
            self.ssim_img = _ssim_prep(self.gray)


class Catcher:
    def __init__(self, roi_full, frame_shape, out_dir: Path, params: Params | None = None,
                 detector: PersonDetector | None = None, notes: bool = False,
                 vlm_model: str = "qwen3-vl:4b-instruct", sync_vlm: bool = False):
        self.p = params or Params()
        self.det = detector or PersonDetector("none")
        H, W = frame_shape[:2]
        self.scale = PROC_W / W
        self.small_size = (PROC_W, round(H * self.scale))
        x, y, w, h = roi_full or (0, 0, W, H)
        self.roi_full = (x, y, w, h)
        s = self.scale
        self.roi_s = (round(x * s), round(y * s), max(8, round(w * s)), max(8, round(h * s)))
        self.out = Path(out_dir)
        for d in ("captures", "logs", "notes"):
            (self.out / d).mkdir(parents=True, exist_ok=True)
        self.frames_f = open(self.out / "logs/frames.csv", "w", newline="")
        self.frames_w = csv.writer(self.frames_f)
        self.frames_w.writerow(["t", "frame", "state", "person_overlap", "motion", "sharp",
                                "bright", "ink", "det_ms", "proc_ms", "action"])
        self.caps_f = open(self.out / "logs/captures.csv", "w", newline="")
        self.caps_w = csv.writer(self.caps_f)
        self.caps_w.writerow(["time", "frame", "file", "reason", "ink", "sharpness", "ssim_prev",
                              "saved", "src_t", "coverage"])
        self.prev_blur = None
        self.last_dirty_t = -1e9
        self.boxes: list = []
        self.cand: Obs | None = None
        self.static: np.ndarray | None = None  # background "ink" present since the start
        self.dark: bool | None = None if self.p.board == "auto" else self.p.board == "dark"
        self.buffer: deque = deque()  # recent real frames: dict(t, idx, full, ink, occ, sharp)
        self.keeper: dict | None = None  # best real frame for the current candidate
        self.last_buf_t = -1e9
        self.last_commit_t = -1e9
        self.now = 0.0
        self.saved_clean: list[str] = []
        self.last_saved: Obs | None = None
        self.n_saved = 0
        self.saved_files: list[str] = []
        self.det_ms: list[float] = []
        self.proc_s = 0.0
        self.state = "START"
        self.metrics: dict = {}
        # composite mode
        rx, ry, rw, rh = self.roi_s
        gh, gw = -(-rh // self.p.cell), -(-rw // self.p.cell)
        self.cell_dirty_t = np.full((gh, gw), -1e9)
        self.cell_seen = np.zeros((gh, gw), bool)
        self.comp_small = None
        self.comp_full = None
        self.last_observe_t = -1e9
        # VLM
        self.notes = notes
        self.vlm_model = vlm_model
        self.sync_vlm = sync_vlm
        self.vlm_calls = 0
        self.vlm_s = 0.0
        self.transcripts: dict[str, str] = {}
        self._q: queue.Queue | None = None
        if notes and not sync_vlm:
            self._q = queue.Queue()
            self._worker = threading.Thread(target=self._vlm_loop, daemon=True)
            self._worker.start()

    @property
    def _empty(self) -> float:
        return self.p.ink_empty_dark if self.dark else self.p.ink_empty

    # ------------------------------------------------------------------ per frame
    def process(self, frame: np.ndarray, t: float, idx: int) -> dict:
        t0 = time.perf_counter()
        p = self.p
        small = cv2.resize(frame, self.small_size, interpolation=cv2.INTER_AREA)
        rx, ry, rw, rh = self.roi_s
        gray = cv2.cvtColor(small[ry:ry + rh, rx:rx + rw], cv2.COLOR_BGR2GRAY)
        self.now = t
        if self.dark is None:
            self.dark = is_dark_board(gray)
            print("board:", "dark (chalk)" if self.dark else "light (marker)")

        # 1. person detector (on the whole frame: people often stand partly outside the ROI)
        det_ms = None
        if idx % p.det_every == 0:
            td = time.perf_counter()
            # seated students: boxes starting in the lowest seated_frac of the ROI are ignored
            self.boxes = [b for b in self.det(small) if b[1] - ry < (1 - p.seated_frac) * rh]
            det_ms = (time.perf_counter() - td) * 1000
            self.det_ms.append(det_ms)
        occ = np.zeros((rh, rw), np.uint8)
        for x1, y1, x2, y2 in self.boxes:
            cv2.rectangle(occ, (x1 - rx, y1 - ry), (x2 - rx, y2 - ry), 255, -1)
        person_overlap = float((occ > 0).mean())

        # 2. motion mask (frame difference) catches hands / arms / anything moving
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        if self.prev_blur is None:
            motion = np.zeros_like(gray)
        else:
            motion = (cv2.absdiff(blur, self.prev_blur) > p.motion_diff).astype(np.uint8) * 255
        self.prev_blur = blur
        motion_frac = float((motion > 0).mean())
        dark = np.zeros_like(gray) if self.dark else solid_dark(gray)  # bodies on a light board
        dark_frac = float((dark > 0).mean())

        bright = float(gray.mean())
        raw_ink = ink_map(gray, self.dark, p.chalk_c)
        sharp = sharpness(gray, raw_ink)
        if self.static is None and p.baseline:
            self.static = cv2.dilate(raw_ink, np.ones((5, 5), np.uint8))
        ink = self._content(raw_ink)
        ink_score = float((ink > 0).mean())

        occluded = person_overlap > p.person_overlap or dark_frac > p.person_overlap
        if occluded or motion_frac > p.motion_frac:
            self.last_dirty_t = t
        stable = (t - self.last_dirty_t) >= p.stable_s
        too_dark = bright < (15 if self.dark else p.dark_min)
        if too_dark:
            state = "DARK"
        elif occluded:
            state = "OCCLUDED"
        elif not stable:
            state = "MOVING"
        elif ink_score > self._empty and sharp < p.sharp_min:
            state = "BLURRY"
        else:
            state = "CLEAN"
        self.state = state

        mask_occ = cv2.dilate(cv2.bitwise_or(cv2.bitwise_or(occ, motion), dark),
                              np.ones((25, 25), np.uint8))
        if t - self.last_buf_t >= 1.0 / p.buffer_hz and not too_dark:
            self._buffer_frame(dict(t=t, idx=idx, full=self._full_roi(frame), ink=raw_ink,
                                    occ=mask_occ, sharp=sharp))
        action = ""
        if p.mode == "frame":
            if state == "CLEAN":
                full = self._full_roi(frame)
                action = self._observe(Obs(t, idx, gray, raw_ink, 0.0, sharp, full))
        else:
            action = self._composite(frame, gray, mask_occ, t, idx, too_dark)

        proc_ms = (time.perf_counter() - t0) * 1000
        self.proc_s += proc_ms / 1000
        self.frames_w.writerow([f"{t:.3f}", idx, state, f"{person_overlap:.3f}", f"{motion_frac:.4f}",
                                f"{sharp:.0f}", f"{bright:.0f}", f"{ink_score:.4f}",
                                "" if det_ms is None else f"{det_ms:.1f}", f"{proc_ms:.1f}", action])
        self.metrics = dict(state=state, ink=ink_score, sharp=sharp, overlap=person_overlap,
                            motion=motion_frac, det_ms=det_ms, small=small, motion_mask=motion)
        return self.metrics

    def _full_roi(self, frame):
        x, y, w, h = self.roi_full
        return frame[y:y + h, x:x + w].copy()

    # ------------------------------------------------------------------ best real frame
    def _buffer_frame(self, e: dict) -> None:
        self.last_buf_t = e["t"]
        self.buffer.append(e)
        while self.buffer and e["t"] - self.buffer[0]["t"] > self.p.buffer_s:
            self.buffer.popleft()
        if self.cand is not None:  # remember the best frame for this board even if it leaves the buffer
            if self.keeper is None or self._score(e, self.cand)[0] >= self._score(self.keeper, self.cand)[0]:
                self.keeper = e

    def _score(self, e: dict, c: "Obs") -> tuple[float, float]:
        """sharpness x fraction of the candidate's ink visible (present, not occluded) in frame e."""
        n = int((c.ink > 0).sum())
        if n == 0:
            return 0.0, 0.0
        vis = (c.ink > 0) & (cv2.dilate(e["ink"], np.ones((3, 3), np.uint8)) > 0) & (e["occ"] == 0)
        cov = float(vis.sum()) / n
        return cov * min(e["sharp"], 4 * self.p.sharp_min), cov

    def _best_frame(self, c: "Obs") -> tuple[dict, float]:
        pool = list(self.buffer) + ([self.keeper] if self.keeper is not None else [])
        if c.real:
            pool.append(dict(t=c.t, idx=c.frame_idx, full=c.full, ink=c.ink,
                             occ=np.zeros_like(c.ink), sharp=c.sharp))
        best, best_key, best_cov = None, None, 0.0
        for e in pool:
            sc, cov = self._score(e, c)
            key = (round(sc, 1), -float((e["occ"] > 0).mean()))  # tie-break: least occluded frame
            if best_key is None or key > best_key:
                best, best_key, best_cov = e, key, cov
        return best, best_cov

    def _composite(self, frame, gray, mask_occ, t, idx, too_dark) -> str:
        """Per-tile background model: copy tiles that have been unoccluded for stable_s."""
        p = self.p
        rh, rw = gray.shape
        gh, gw = self.cell_dirty_t.shape
        pad = np.zeros((gh * p.cell, gw * p.cell), np.uint8)
        pad[:rh, :rw] = mask_occ
        dirty = pad.reshape(gh, p.cell, gw, p.cell).max(axis=(1, 3)) > 0
        if too_dark:
            dirty[:] = True
        self.cell_dirty_t[dirty] = t
        upd = (t - self.cell_dirty_t) >= p.stable_s
        # Copy stable tiles only every observe_every_s: a tile that is stable now has been
        # stable for >= stable_s, so skipping frames in between loses nothing.
        if not upd.any() or t - self.last_observe_t < p.observe_every_s:
            return ""
        self.last_observe_t = t
        full = self._full_roi(frame)
        if self.comp_small is None:
            self.comp_small, self.comp_full = gray.copy(), full.copy()
        m_small = cv2.resize(upd.astype(np.uint8), (gw * p.cell, gh * p.cell),
                             interpolation=cv2.INTER_NEAREST)[:rh, :rw]
        fh, fw = full.shape[:2]
        m_full = cv2.resize(m_small, (fw, fh), interpolation=cv2.INTER_NEAREST)
        np.copyto(self.comp_small, gray, where=m_small > 0)
        np.copyto(self.comp_full, full, where=(m_full > 0)[..., None])
        self.cell_seen |= upd
        if not self.cell_seen.all():
            return ""
        g = self.comp_small.copy()
        raw = ink_map(g, self.dark, p.chalk_c)
        return self._observe(Obs(t, idx, g, raw, 0.0, sharpness(g, raw), self.comp_full.copy(),
                                 real=False))

    def _content(self, raw_ink: np.ndarray) -> np.ndarray:
        """Ink minus the static background (board frame, posters, room edges)."""
        if self.static is None:
            return raw_ink
        return cv2.bitwise_and(raw_ink, cv2.bitwise_not(self.static))

    # ------------------------------------------------------------------ commit logic
    def _observe(self, new: Obs) -> str:
        p = self.p
        # new.ink arrives raw. Background = ink present at start AND in every clean view (only shrinks).
        if self.static is not None:
            self.static = cv2.bitwise_and(self.static, cv2.dilate(new.ink, np.ones((5, 5), np.uint8)))
        new.ink = self._content(new.ink)
        new.ink_score = float((new.ink > 0).mean())
        c = self.cand
        if c is None or c.ink_score <= self._empty:
            if new.ink_score > self._empty:
                self.cand = new
                return "candidate"
            return ""
        drop = (c.ink_score - new.ink_score) / max(c.ink_score, 1e-9)
        if drop > p.ink_drop:
            r = self.commit("erase")
            self.cand = new if new.ink_score > self._empty else None
            return r
        s = preserved(c, new)
        if s < p.ssim_replace:
            r = self.commit(f"replaced(ssim={s:.2f})")
            self.cand = new
            return r
        if drop > 0.05:
            return "keep"  # partially erased: keep the richer candidate
        self.cand = new
        return "candidate"

    def commit(self, reason: str) -> str:
        """Save the best real frame for the candidate unless empty, duplicate or too soon."""
        c = self.cand
        if c is None:
            return ""
        last = self.last_saved
        ssim_prev = mask_ssim(c.ink, last.ink) if last is not None else float("nan")
        subset = preserved(c, last) if last is not None else 0.0  # e.g. a half-erased copy
        saved, fname, src_t, cov = 0, "", c.t, 0.0
        if c.ink_score <= self._empty:
            reason += "|skip:empty"
        elif last is not None and (ssim_prev > self.p.ssim_dup_mask or subset > self.p.ssim_dup):
            reason += "|skip:duplicate"
        elif reason not in ("quit", "manual") and self.now - self.last_commit_t < self.p.debounce_s:
            reason += "|skip:debounce"
        else:
            best, cov = self._best_frame(c)
            if best is None:
                reason += "|skip:no-frame"
            else:
                self.n_saved += 1
                fname = f"captures/version_{self.n_saved}.png"
                clean = f"captures/version_{self.n_saved}_clean.png"
                cv2.imwrite(str(self.out / fname), best["full"])
                cv2.imwrite(str(self.out / clean), clean_image(best["full"], bool(self.dark)))
                self.saved_files.append(fname)
                self.saved_clean.append(clean)
                self.last_saved = c
                self.last_commit_t = self.now
                self.keeper = None
                saved, src_t = 1, best["t"]
                if self.notes:
                    if self._q is not None:
                        self._q.put((fname, clean, src_t))
                    else:
                        self._transcribe(fname, clean, src_t)
        self.caps_w.writerow([f"{time.time():.2f}", c.frame_idx, fname, reason, f"{c.ink_score:.4f}",
                              f"{c.sharp:.0f}", f"{ssim_prev:.3f}", saved, f"{src_t:.2f}", f"{cov:.2f}"])
        self.caps_f.flush()
        self.cand = None if saved else self.cand
        return ("COMMIT " if saved else "") + reason

    # ------------------------------------------------------------------ VLM notes
    def _transcribe(self, fname: str, clean: str, src_t: float) -> None:
        from vlm import transcribe

        # The raw frame transcribes better than _clean (eraser smudge becomes noise when binarized);
        # _clean.png is kept for display only.
        text, secs = transcribe((self.out / fname).read_bytes(), self.vlm_model)
        self.vlm_calls += 1
        self.vlm_s += secs
        self.transcripts[fname] = text
        with open(self.out / "notes/lesson.md", "a") as f:
            n = Path(fname).stem.split("_")[-1]
            f.write(f"## Board {n} (t={src_t:.0f}s)\n\n![board {n}](../{fname})\n\n{text}\n\n---\n\n")

    def _vlm_loop(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            try:
                self._transcribe(*item)
            except Exception as e:  # never kill the capture loop
                print("VLM error:", e)
            self._q.task_done()

    def close(self) -> None:
        self.commit("quit")
        if self._q is not None:
            self._q.put(None)
            self._worker.join()
        self.frames_f.close()
        self.caps_f.close()


# ----------------------------------------------------------------------------- UI

COLORS = {"CLEAN": (0, 180, 0), "OCCLUDED": (0, 0, 230), "MOVING": (0, 140, 255),
          "BLURRY": (200, 0, 200), "DARK": (90, 90, 90), "START": (90, 90, 90)}


def draw_overlay(c: Catcher, m: dict) -> np.ndarray:
    img = m["small"].copy()
    rx, ry, rw, rh = c.roi_s
    tint = np.zeros_like(img[ry:ry + rh, rx:rx + rw])
    tint[m["motion_mask"] > 0] = (0, 140, 255)
    img[ry:ry + rh, rx:rx + rw] = cv2.addWeighted(img[ry:ry + rh, rx:rx + rw], 1, tint, 0.6, 0)
    col = COLORS.get(m["state"], (255, 255, 255))
    cv2.rectangle(img, (rx, ry), (rx + rw - 1, ry + rh - 1), col, 2)
    for x1, y1, x2, y2 in c.boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
    med = np.median(c.det_ms) if c.det_ms else 0
    lines = [f"{m['state']}  [{c.p.mode}, {'dark' if c.dark else 'light'} board]",
             f"ink {m['ink'] * 100:.2f}%  sharp {m['sharp']:.0f}",
             f"captures saved: {c.n_saved}   cand: {'yes' if c.cand is not None else '-'}",
             f"detector {c.det.backend}: {med:.0f} ms/frame",
             f"VLM calls {c.vlm_calls}" if c.notes else ""]
    lines = [s for s in lines if s]
    y0 = img.shape[0] - 22 * len(lines) - 8  # bottom-left: boards are written from the top-left
    panel = img[y0:, :330]
    img[y0:, :330] = cv2.addWeighted(panel, 0.35, np.zeros_like(panel), 0.65, 0)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (8, y0 + 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    col if i == 0 else (255, 255, 255), 1, cv2.LINE_AA)
    if c.last_saved is not None:  # thumbnail of the last capture
        th = cv2.resize(c.last_saved.full, (160, max(1, round(160 * c.last_saved.full.shape[0]
                                                               / c.last_saved.full.shape[1]))))
        h = min(th.shape[0], img.shape[0] - 10)
        img[img.shape[0] - h - 5:img.shape[0] - 5, img.shape[1] - 165:img.shape[1] - 5] = th[:h]
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="video file instead of the webcam")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--roi", help="x,y,w,h in full-res pixels (skips mouse selection)")
    ap.add_argument("--full-roi", action="store_true", help="use the whole frame, no selection")
    ap.add_argument("--mode", choices=["frame", "composite"], default="frame")
    ap.add_argument("--detector", choices=["yolo", "focoos", "none"], default="yolo")
    ap.add_argument("--notes", action="store_true", help="VLM transcription of each capture")
    ap.add_argument("--model", default="qwen3-vl:4b-instruct")
    ap.add_argument("--out", default=".", help="folder for captures/ logs/ notes/")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--sharp-min", type=float, default=Params.sharp_min, help="blur threshold")
    ap.add_argument("--imgsz", type=int, default=416, help="YOLO input size")
    ap.add_argument("--board", choices=["auto", "dark", "light"], default="auto",
                    help="dark = chalk on blackboard, light = marker on whiteboard")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video if a.video else a.cam)
    if not a.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Could not read from the camera/video (camera permission for the terminal?)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    H, W = frame.shape[:2]
    roi = None
    if a.roi:
        roi = tuple(int(v) for v in a.roi.split(","))
    elif not (a.full_roi or a.headless):
        s = PROC_W / W
        small = cv2.resize(frame, (PROC_W, round(H * s)))
        r = cv2.selectROI("Select the board, ENTER (empty = full frame)", small, False)
        cv2.destroyAllWindows()
        if r[2] > 10 and r[3] > 10:
            roi = tuple(round(v / s) for v in r)
    print("ROI:", roi or "full frame")

    if a.notes:
        from vlm import warm
        warm(a.model)
    c = Catcher(roi, frame.shape, Path(a.out), Params(mode=a.mode, sharp_min=a.sharp_min, board=a.board),
                PersonDetector(a.detector, a.imgsz),
                notes=a.notes, vlm_model=a.model)
    idx, t0 = 0, time.monotonic()
    try:
        while ok:
            t = idx / fps if a.video else time.monotonic() - t0
            m = c.process(frame, t, idx)
            if not a.headless:
                cv2.imshow("BoardCatcher", draw_overlay(c, m))
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("s"):
                    print(c.commit("manual"))
            ok, frame = cap.read()
            idx += 1
    except KeyboardInterrupt:
        pass
    c.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"frames {idx}  captures {c.n_saved}: {c.saved_files}")
    if c.det_ms:
        print(f"detector median {np.median(c.det_ms):.1f} ms, p90 {np.percentile(c.det_ms, 90):.1f} ms")
    if a.notes:
        print(f"VLM calls {c.vlm_calls} ({c.vlm_s:.1f} s) -> {Path(a.out) / 'notes/lesson.md'}")


if __name__ == "__main__":
    main()
