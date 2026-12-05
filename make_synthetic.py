"""Generate a synthetic whiteboard lecture video + ground-truth JSON.

A dark "person" blob writes 3 versions of content, each is erased by wiping.
  --scenario easy : the person steps out of the frame after writing and after erasing
  --scenario hard : the person never leaves the board (stands aside, still in view, still moving)

Usage: python make_synthetic.py --scenario easy --out test_videos/synthetic_easy.mp4
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 1280, 720, 15
FONT = cv2.FONT_HERSHEY_SIMPLEX
SCALE, THICK, LINE_H = 1.5, 3, 80
X0, Y0 = 70, 130
INK = np.array([40, 30, 25], np.float32)  # BGR dark marker
BLOB = (48, 46, 52)

VERSIONS = [
    ["Derivatives", "f(x) = x^2", "f'(x) = 2x", "slope of the tangent line"],
    ["Newton's second law", "F = m * a", "units: N = kg m / s^2"],
    ["TODO for Friday", "1. read chapter 4", "2. solve problems 3, 5, 7", "3. hand in lab report"],
]


def board_bg() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vign = 1.0 - 0.10 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4
    bg = np.empty((H, W, 3), np.float32)
    for c, v in enumerate((232, 236, 238)):
        bg[..., c] = v * vign
    return bg


def char_positions(lines: list[str]) -> list[tuple[int, int, int]]:
    """(line, n_chars, x_end) for every revealed character, in writing order."""
    out = []
    for li, line in enumerate(lines):
        for k in range(1, len(line) + 1):
            if line[k - 1] == " ":
                continue
            (tw, _), _ = cv2.getTextSize(line[:k], FONT, SCALE, THICK)
            out.append((li, k, X0 + tw))
    return out


def ink_mask(lines: list[str], li_done: int, k_done: int) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    for li, line in enumerate(lines):
        if li < li_done:
            txt = line
        elif li == li_done:
            txt = line[:k_done]
        else:
            break
        if txt:
            cv2.putText(m, txt, (X0, Y0 + li * LINE_H), FONT, SCALE, 255, THICK, cv2.LINE_AA)
    return m


def draw_person(img: np.ndarray, cx: float, t: float, hand=None) -> None:
    cx = int(cx + 18 * math.sin(2 * math.pi * 1.3 * t))  # never perfectly still
    cy = int(560 + 8 * math.sin(2 * math.pi * 0.9 * t))
    cv2.ellipse(img, (cx, cy), (115, 300), 0, 0, 360, BLOB, -1)
    cv2.circle(img, (cx, cy - 340), 62, BLOB, -1)
    if hand is not None:
        cv2.line(img, (cx - 50, cy - 220), (int(hand[0]), int(hand[1])), BLOB, 34)
        cv2.circle(img, (int(hand[0]), int(hand[1])), 24, BLOB, -1)


def lerp(a, b, u):
    u = min(max(u, 0.0), 1.0)
    return a + (b - a) * u


def make_room(seed: int = 1) -> np.ndarray:
    """A cluttered 'classroom' around the board (tests a full-frame ROI)."""
    rng = np.random.default_rng(seed)
    room = np.full((H, W, 3), (150, 140, 120), np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        col = tuple(int(v) for v in rng.integers(30, 220, 3))
        cv2.rectangle(room, (x, y), (x + int(rng.integers(20, 200)), y + int(rng.integers(20, 200))),
                      col, int(rng.choice([-1, 2, 4])))
    cv2.rectangle(room, (150, 90), (1130, 630), (90, 90, 90), 10)  # board frame
    return room


def build(scenario: str, out: Path, seed: int = 0, room: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    room_img = make_room() if room else None
    bg = board_bg()
    OFF = W + 250  # x where the person is fully out of frame
    SIDE = 1130 if scenario == "hard" else OFF  # where the person waits after writing / erasing
    frames_meta = []  # per-frame: is the board fully visible & static?
    gt_versions = []
    events = []  # (duration_s, kind, payload)
    for v, lines in enumerate(VERSIONS):
        events += [(1.5, "enter_write", v), (None, "write", v), (1.5, "leave", v), (5.0, "hold", v),
                   (1.5, "enter_erase", v), (4.0, "erase", v), (1.5, "leave_erase", v), (2.5, "empty", v)]

    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    t = 0.0
    erased_x = {}  # v -> x up to which the board is wiped
    for dur, kind, v in events:
        lines = VERSIONS[v]
        chars = char_positions(lines)
        if kind == "write":
            dur = len(chars) / 9.0  # 9 chars per second
        n = int(round(dur * FPS))
        if kind == "enter_write":
            ver = {"index": v + 1, "text": "\n".join(lines), "write_start_t": round(t, 2)}
        for i in range(n):
            u = (i + 1) / n
            tt = t + i / FPS
            li, k, wiped = -1, 0, 0
            hand, px = None, OFF
            visible_person = True
            if kind == "enter_write":
                px = lerp(SIDE if v else OFF, X0 + 180, u)
            elif kind == "write":
                ci = min(int(u * len(chars)), len(chars) - 1)
                li, k, xe = chars[ci]
                hand = (xe + 8, Y0 + li * LINE_H - 15)
                px = xe + 190
            elif kind in ("leave", "hold"):
                li = len(lines)
                last_x = chars[-1][2] + 190
                px = lerp(last_x, SIDE, u) if kind == "leave" else SIDE
            elif kind == "enter_erase":
                li = len(lines)
                px = lerp(SIDE, X0 + 150, u)
            elif kind == "erase":
                li = len(lines)
                wiped = int(lerp(X0 - 40, W - 120, u))
                hand = (wiped, Y0 + 100 + 120 * math.sin(2 * math.pi * 2.0 * tt))
                px = wiped + 160
            elif kind in ("leave_erase", "empty"):
                li = len(lines)
                wiped = W
                px = lerp(W - 120 + 160, SIDE, u) if kind == "leave_erase" else SIDE
            mask = ink_mask(lines, li, k) if li >= 0 else np.zeros((H, W), np.uint8)
            if kind == "enter_write" and v > 0:
                mask = np.zeros((H, W), np.uint8)
            alpha = mask.astype(np.float32) / 255.0
            if wiped:
                residue = np.ones(W, np.float32)
                residue[:wiped] = 0.04  # faint ghost of erased marker
                alpha *= residue[None, :]
            img = bg * (1 - alpha[..., None]) + INK * alpha[..., None]
            img *= 1.0 + 0.008 * math.sin(2 * math.pi * 0.3 * tt)  # slight exposure flicker
            img += rng.normal(0, 2.0, img.shape).astype(np.float32)
            img = np.clip(img, 0, 255).astype(np.uint8)
            if px < W + 200:
                draw_person(img, px, tt, hand)
            else:
                visible_person = False
            if room_img is not None:
                framed = room_img.copy()
                framed[95:625, 155:1125] = cv2.resize(img, (970, 530), interpolation=cv2.INTER_AREA)
                img = framed
            writer.write(img)
            frames_meta.append(0 if visible_person else 1)
        t += n / FPS
        if kind == "write":
            ver["complete_t"] = round(t, 2)
        if kind == "enter_erase":
            ver["erase_start_t"] = round(t, 2)
        if kind == "erase":
            ver["erase_end_t"] = round(t, 2)
            gt_versions.append(ver)
    writer.release()
    gt = {
        "video": out.name,
        "scenario": scenario + ("+room" if room else ""),
        "fps": FPS,
        "duration_s": round(t, 2),
        "roi": None,  # full frame
        "num_versions": len(gt_versions),
        "versions": gt_versions,
        "board_unoccluded_per_frame": "".join(map(str, frames_meta)),
    }
    out.with_suffix(".json").write_text(json.dumps(gt, indent=2))
    return gt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["easy", "hard"], default="easy")
    ap.add_argument("--room", action="store_true", help="board inside a cluttered room (full-frame ROI)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or Path(f"test_videos/synthetic_{a.scenario}{'_room' if a.room else ''}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    gt = build(a.scenario, out, room=a.room)
    print(f"wrote {out} ({gt['duration_s']} s, {gt['num_versions']} versions) + {out.with_suffix('.json')}")
