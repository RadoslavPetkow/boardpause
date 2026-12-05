# BoardCatcher benchmark

VLM `qwen3-vl:4b-instruct`, interval 10 s, readable = difflib ratio >= 0.8. Readability = mean over versions of the best difflib similarity between a capture's VLM transcription and the ground-truth text.

| Video | Config | Versions captured | Images saved | Unnecessary | Occluded/blurry | VLM calls | Compute s | Detector ms (med/p90) | Readability |
|---|---|---|---|---|---|---|---|---|---|
| synthetic_easy.mp4 | INTERVAL | 3/3 | 6 | 3 | 3 | 0 | 0.1 | - | 1.0 |
| synthetic_easy.mp4 | INTERVAL+VLM | 3/3 | 6 | 3 | 3 | 6 | 103.4 | - | 1.0 |
| synthetic_easy.mp4 | OURS | 3/3 | 3 | 0 | 0 | 3 | 64.6 | 29.0 / 59.3 | 1.0 |
| synthetic_easy.mp4 | OURS-COMPOSITE | 3/3 | 3 | 0 | 0 | 3 | 71.7 | 20.0 / 22.0 | 0.996 |
| synthetic_hard.mp4 | INTERVAL | 3/3 | 6 | 3 | 6 | 0 | 0.0 | - | 1.0 |
| synthetic_hard.mp4 | INTERVAL+VLM | 3/3 | 6 | 3 | 6 | 6 | 69.9 | - | 1.0 |
| synthetic_hard.mp4 | OURS | 0/3 | 0 | 0 | 0 | 0 | 13.7 | 19.7 / 22.5 | 0.0 |
| synthetic_hard.mp4 | OURS-COMPOSITE | 3/3 | 3 | 0 | 0 | 3 | 70.3 | 18.9 / 20.6 | 0.996 |
| ALL | INTERVAL | 6/6 | 12 | 6 | 9 | 0 | 0.1 | - | 1.0 |
| ALL | INTERVAL+VLM | 6/6 | 12 | 6 | 9 | 12 | 173.3 | - | 1.0 |
| ALL | OURS | 3/6 | 3 | 0 | 0 | 3 | 78.3 | 24.4 / 40.9 | 0.5 |
| ALL | OURS-COMPOSITE | 6/6 | 6 | 0 | 0 | 6 | 142.0 | 19.4 / 21.3 | 0.996 |
