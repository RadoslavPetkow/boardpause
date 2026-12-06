"""Token/latency cost per VLM call: OURS (--notes settings) vs a naive full-frame, thinking-on call.

  python measure_tokens.py
"""

from __future__ import annotations

import cv2

import llm
from vlm import PROMPT

OURS_MODEL = "qwen3-vl:4b-instruct"  # exactly what --notes uses (vlm.transcribe)
OURS_OPTS = {"temperature": 0, "num_predict": 512}
NAIVE_MODEL = "qwen3-vl:4b"  # thinking build: the instruct model has no thinking mode
NAIVE_OPTS = {"temperature": 0, "num_predict": 4096}  # room for the thinking tokens
TIMER_CALLS = 16.2  # photo every 2 s on official2 (results/interval_sweep.md)


def run(png: bytes, model: str, max_side, think: bool, opts: dict) -> llm.CallStats:
    st = llm.CallStats()
    st.answer = llm.ask(png, PROMPT, model, max_side=max_side, think=think, options=opts, stats=st)
    return st


def main():
    rows = []
    llm.warm_up(OURS_MODEL)
    for i in (1, 2, 3):
        png = open(f"runs/OURS/official2/captures/version_{i}.png", "rb").read()
        rows.append((f"OURS version_{i}", run(png, OURS_MODEL, llm.MAX_SIDE, False, OURS_OPTS)))

    cap = cv2.VideoCapture("test_videos/official2.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(9.0 * (cap.get(cv2.CAP_PROP_FPS) or 30)))  # "a+b=c" board
    ok, frame = cap.read()
    png = cv2.imencode(".png", frame)[1].tobytes()
    llm.warm_up(NAIVE_MODEL)
    naive = run(png, NAIVE_MODEL, None, True, NAIVE_OPTS)
    rows.append(("NAIVE full frame, thinking", naive))

    print(f"{'call':<28} {'image px':>10} {'prompt tok':>10} {'output tok':>10} {'latency s':>9}  note")
    for name, s in rows:
        note = "TRUNCATED" if s.truncated else ""
        print(f"{name:<28} {s.image_px:>10} {s.prompt_tokens:>10} {s.output_tokens:>10} {s.total_s:>9.1f}  {note}")

    ours = [s for n, s in rows if n.startswith("OURS")]
    o_p, o_o, o_s = (sum(s.prompt_tokens for s in ours), sum(s.output_tokens for s in ours),
                     sum(s.total_s for s in ours))
    t_p, t_o, t_s = TIMER_CALLS * naive.prompt_tokens, TIMER_CALLS * naive.output_tokens, TIMER_CALLS * naive.total_s
    print()
    print(f"{'whole lecture (official2)':<34} {'calls':>6} {'prompt tok':>11} {'output tok':>11} {'total tok':>10} {'VLM s':>7}")
    print(f"{'OURS (3 captures)':<34} {3:>6} {o_p:>11.0f} {o_o:>11.0f} {o_p + o_o:>10.0f} {o_s:>7.1f}")
    print(f"{'Timer every 2 s, naive calls':<34} {TIMER_CALLS:>6} {t_p:>11.0f} {t_o:>11.0f} {t_p + t_o:>10.0f} {t_s:>7.1f}")
    print(f"{'ratio timer / OURS':<34} {TIMER_CALLS / 3:>6.1f} {t_p / o_p:>11.1f} {t_o / max(o_o, 1):>11.1f} "
          f"{(t_p + t_o) / (o_p + o_o):>10.1f} {t_s / o_s:>7.1f}")
    print()
    for name, s in rows:
        print(f"{name}: {s.answer.strip()[:80]!r}")


if __name__ == "__main__":
    main()
