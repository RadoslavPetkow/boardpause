# BoardCatcher

Offline app that watches a whiteboard through the MacBook webcam and saves **one clean image of each
board version right before it is erased**, so students don't have to keep taking photos. It can also
transcribe each saved board to Markdown notes with a local VLM (Ollama). Everything runs on the laptop.

## Setup

```bash
source .venv/bin/activate
pip install -r requirements.txt       # opencv, ultralytics (yolov8n), ollama, pillow, pydantic
ollama serve                          # or open the Ollama app; model: qwen3-vl:4b-instruct
```

The first run downloads `yolov8n.pt` (6 MB). After that nothing needs the network.

## Run on the webcam

```bash
python catcher.py --board dark --notes      # blackboard demo (frame mode = default)
```

1. A window shows the first frame. Drag a box around the board and press ENTER (ENTER with no box = full frame).
2. Write, step aside, erase, and repeat. The overlay shows the state (`OCCLUDED / MOVING / BLURRY / CLEAN`),
   the ink score, the number of captures saved, and the detector's ms per frame. The last capture appears as a thumbnail.
3. Keys: `s` saves the current candidate now, `q`/ESC quits (and saves the last board if it is new).

Output: `captures/version_N.png` (always one real camera frame), `captures/version_N_clean.png`
(binarized: black strokes on white), `notes/lesson.md` (with `--notes`), `logs/frames.csv`, `logs/captures.csv`.

Options: `--board auto|dark|light` (auto: median board brightness < 110 = blackboard with chalk; chalk must be 30 levels brighter than its surroundings after a top-hat, so eraser smudge is ignored), `--mode frame` (the spec: a whole frame must be clean) vs `--mode composite` (see below),
`--detector yolo|focoos|none`, `--sharp-min 80` (blur threshold; the overlay shows the live `sharp` value),
`--imgsz 416` (YOLO input size), `--model qwen3-vl:2b`, `--cam 1`, `--out DIR`, `--roi x,y,w,h`.

On macOS, the terminal app needs camera permission (System Settings → Privacy & Security → Camera).

## Test on video files

```bash
python make_synthetic.py --scenario easy    # person steps out of view after writing and after erasing
python make_synthetic.py --scenario hard    # person never leaves the board (stands to the side, keeps moving)
python make_synthetic.py --scenario easy --room   # same, board inside a cluttered room (tests full-frame ROI)
python catcher.py --video test_videos/synthetic_easy.mp4 --full-roi          # with the window
python catcher.py --video test_videos/synthetic_hard.mp4 --headless --mode composite --notes --out runs/demo

python record.py --name board1 --gt "text of board 1" --gt "text of board 2" --gt "text of board 3"
python bench.py                       # every test_videos/*.mp4 that has a .json ground truth
python bench.py --videos test_videos/board1.mp4 --configs OURS OURS-COMPOSITE
```

`bench.py` writes `results/bench.md` (table for the slides), `results/bench.csv`, and
`results/bench_captures.csv` (one row per saved image with its transcription and similarity).

## How it works

Every frame is downscaled to 640 px wide. Captures are saved from the full-resolution board region.

- **Occlusion**: yolov8n person boxes (every 2nd frame) covering more than 5% of the board, plus a
  frame-difference **motion mask** for hands and arms, plus large solid dark regions (light boards only).
  Boxes whose top edge is in the lowest 15% of the board region (seated students' heads) are ignored.
- **Clean** = not occluded, no motion for 0.7 s, sharp (Laplacian variance around the strokes ≥ 80), not dark.
- **Ink score** = fraction of stroke pixels after an adaptive threshold: dark marker on a light board, or
  bright chalk on a dark board (top-hat first). Ink present since the start and never gone (board frame,
  clutter) is ignored.
- **Candidate** = the most recent clean view of the board. It is committed to `captures/version_N.png` when
  (a) a new clean view has more than 30% less ink (erasing started), (b) SSIM(candidate, new) < 0.6 (content
  replaced), or (c) on quit. A commit is skipped if the board is near empty, if it is under 8 s after the
  last saved capture, or if it duplicates the last capture: SSIM of the ink masks > 0.85, or the candidate's
  writing is > 0.9 contained in it (a half-erased copy).
  - SSIM is computed only over the candidate's ink pixels: "is the candidate's writing still there?".
    Plain SSIM is dominated by the empty white board.
  - A clean view with 5–30% less ink does not replace the candidate, so a partial erase never overwrites
    the full version.
- **`--mode composite`** builds the board from 32 px tiles. A tile is updated only after it has been free of
  people and motion for 0.7 s, so a clean board image exists even when the teacher never leaves the frame.
  The composite only decides *when* to commit; it is never saved.
  On the real blackboard test (official2) composite mode is not reliable yet (eraser smudge and short
  step-aside windows); frame mode gets 3/3 there, so it is the default.
- **Saved image** = the best *real* frame from a 10 s rolling buffer (4 frames/s) plus the best frame kept for
  the current board: score = sharpness × fraction of the board's ink that is visible (present and not covered
  by a person box or motion). Ties go to the least occluded frame.
- **Notes**: exactly one VLM call per saved capture (on the raw frame; `_clean.png` is for display), run in a background thread. The VLM never sees other frames.

## Detector: Focoos vs yolov8n

The Focoos SDK (`fai-detr-m-coco`) installed and ran within the 10-minute timebox, but only in a separate
venv. It needs torch 2.7, numpy 2.2 and opencv 4.11, which would downgrade this venv. On this MacBook's CPU
it took about 180 ms per frame, against about 20 ms for yolov8n at 416 px, so yolov8n is the default.
`--detector focoos` works in a venv that has Focoos installed:
`pip install "focoos @ git+https://github.com/FocoosAI/focoos.git"`.

## Benchmark (synthetic videos)

See `results/bench.md`.

## Team

- [Helin Uluğtürken](https://github.com/hildahelin): presentation slides and project pitch
