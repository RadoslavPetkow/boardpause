# BoardCatcher benchmark

VLM `qwen3-vl:4b-instruct`, interval 10 s, readable = difflib ratio >= 0.8. Readability = mean over versions of the best difflib similarity between a capture's VLM transcription and the ground-truth text.

| Video | Config | Versions captured | Images saved | Unnecessary | Occluded/blurry | VLM calls | Compute s | Detector ms (med/p90) | Readability |
|---|---|---|---|---|---|---|---|---|---|
| synthetic_easy.mp4 | INTERVAL | 3/3 | 6 | 3 | 3 | 0 | 0.0 | - | 1.0 |
| synthetic_easy.mp4 | INTERVAL+VLM | 3/3 | 6 | 3 | 3 | 6 | 7.4 | - | 1.0 |
| synthetic_easy.mp4 | OURS | 3/3 | 3 | 0 | 0 | 3 | 18.3 | 18.2 / 32.4 | 1.0 |
| synthetic_easy.mp4 | OURS-COMPOSITE | 3/3 | 3 | 0 | 0 | 3 | 34.7 | 17.2 / 19.8 | 1.0 |
| synthetic_easy_room.mp4 | INTERVAL | 3/3 | 6 | 3 | 3 | 0 | 0.0 | - | 1.0 |
| synthetic_easy_room.mp4 | INTERVAL+VLM | 3/3 | 6 | 3 | 3 | 6 | 43.0 | - | 1.0 |
| synthetic_easy_room.mp4 | OURS | 3/3 | 3 | 0 | 0 | 3 | 41.6 | 16.2 / 21.3 | 1.0 |
| synthetic_easy_room.mp4 | OURS-COMPOSITE | 3/3 | 3 | 0 | 0 | 3 | 42.4 | 16.1 / 17.4 | 1.0 |
| synthetic_hard.mp4 | INTERVAL | 3/3 | 6 | 3 | 6 | 0 | 0.0 | - | 1.0 |
| synthetic_hard.mp4 | INTERVAL+VLM | 3/3 | 6 | 3 | 6 | 6 | 6.5 | - | 1.0 |
| synthetic_hard.mp4 | OURS | 0/3 | 0 | 0 | 0 | 0 | 13.1 | 18.0 / 22.1 | 0.0 |
| synthetic_hard.mp4 | OURS-COMPOSITE | 3/3 | 3 | 0 | 0 | 3 | 50.9 | 17.6 / 23.5 | 1.0 |
| synthetic_hard_room.mp4 | INTERVAL | 3/3 | 6 | 3 | 6 | 0 | 0.1 | - | 1.0 |
| synthetic_hard_room.mp4 | INTERVAL+VLM | 3/3 | 6 | 3 | 6 | 6 | 65.9 | - | 1.0 |
| synthetic_hard_room.mp4 | OURS | 0/3 | 0 | 0 | 0 | 0 | 18.7 | 24.4 / 34.3 | 0.0 |
| synthetic_hard_room.mp4 | OURS-COMPOSITE | 3/3 | 3 | 0 | 0 | 3 | 54.5 | 20.2 / 30.2 | 1.0 |
| ALL | INTERVAL | 12/12 | 24 | 12 | 18 | 0 | 0.1 | - | 1.0 |
| ALL | INTERVAL+VLM | 12/12 | 24 | 12 | 18 | 24 | 122.8 | - | 1.0 |
| ALL | OURS | 6/12 | 6 | 0 | 0 | 6 | 91.7 | 19.2 / 27.5 | 0.5 |
| ALL | OURS-COMPOSITE | 12/12 | 12 | 0 | 0 | 12 | 182.5 | 17.8 / 22.7 | 1.0 |
