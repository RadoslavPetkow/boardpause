# BoardCatcher benchmark

VLM `qwen3-vl:4b-instruct`, interval 10 s, readable = difflib ratio >= 0.8. Readability = mean over versions of the best difflib similarity between a capture's VLM transcription and the ground-truth text.

| Video | Config | Versions captured | Images saved | Unnecessary | Occluded/blurry | VLM calls | Compute s | Detector ms (med/p90) | Readability |
|---|---|---|---|---|---|---|---|---|---|
| official2.mp4 | INTERVAL | 3/3 | 3 | 0 | 0 | 0 | 0.1 | - | 1.0 |
| official2.mp4 | INTERVAL+VLM | 3/3 | 3 | 0 | 0 | 3 | 18.0 | - | 1.0 |
| official2.mp4 | OURS | 3/3 | 3 | 0 | 0 | 3 | 52.7 | 16.4 / 19.0 | 1.0 |
| official2.mp4 | OURS-COMPOSITE | 2/3 | 3 | 1 | 1 | 3 | 52.4 | 16.0 / 18.0 | 0.667 |
