# BoardCatcher benchmark

VLM `qwen3-vl:4b-instruct`, interval 10 s, readable = difflib ratio >= 0.8. Readability = mean over versions of the best difflib similarity between a capture's VLM transcription and the ground-truth text.

| Video | Config | Versions captured | Images saved | Unnecessary | Occluded/blurry | VLM calls | Compute s | Detector ms (med/p90) | Readability |
|---|---|---|---|---|---|---|---|---|---|
| official2.mp4 | INTERVAL | 3/3 | 3 | 0 | 0 | 0 | 0.1 | - | 1.0 |
| official2.mp4 | INTERVAL+VLM | 3/3 | 3 | 0 | 0 | 3 | 18.0 | - | 1.0 |
| official2.mp4 | OURS | 3/3 | 3 | 0 | 0 | 3 | 51.4 | 15.8 / 17.4 | 0.97 |
| official2.mp4 | OURS-COMPOSITE | 2/3 | 3 | 1 | 1 | 3 | 51.5 | 15.6 / 16.7 | 0.667 |
