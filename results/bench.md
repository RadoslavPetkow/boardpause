# BoardCatcher benchmark

VLM `qwen3-vl:4b-instruct`, interval 10 s, readable = difflib ratio >= 0.8. Readability = mean over versions of the best difflib similarity between a capture's VLM transcription and the ground-truth text.

| Video | Config | Versions captured | Images saved | Unnecessary | Occluded/blurry | VLM calls | Compute s | Detector ms (med/p90) | Readability |
|---|---|---|---|---|---|---|---|---|---|
| additive.mp4 | INTERVAL | 0/1 | 6 | 6 | 6 | 0 | 0.1 | - | 0.775 |
| additive.mp4 | INTERVAL+VLM | 0/1 | 6 | 6 | 6 | 6 | 44.3 | - | 0.775 |
| additive.mp4 | OURS | 0/1 | 0 | 0 | 0 | 0 | 20.1 | 14.8 / 15.8 | 0.0 |
| additive.mp4 | OURS-COMPOSITE | 1/1 | 1 | 0 | 1 | 1 | 31.0 | 15.0 / 16.9 | 0.882 |
| synthetic_easy.mp4 | INTERVAL | 3/3 | 6 | 3 | 3 | 0 | 0.0 | - | 1.0 |
| synthetic_easy.mp4 | INTERVAL+VLM | 3/3 | 6 | 3 | 3 | 6 | 7.4 | - | 1.0 |
| synthetic_easy.mp4 | OURS | 3/3 | 3 | 0 | 0 | 3 | 30.9 | 15.4 / 17.1 | 1.0 |
| synthetic_easy.mp4 | OURS-COMPOSITE | 3/3 | 3 | 0 | 0 | 3 | 33.1 | 15.4 / 16.9 | 1.0 |
| synthetic_easy_room.mp4 | INTERVAL | 3/3 | 6 | 3 | 3 | 0 | 0.0 | - | 1.0 |
| synthetic_easy_room.mp4 | INTERVAL+VLM | 3/3 | 6 | 3 | 3 | 6 | 43.0 | - | 1.0 |
| synthetic_easy_room.mp4 | OURS | 3/3 | 3 | 0 | 0 | 3 | 31.5 | 15.7 / 17.7 | 1.0 |
| synthetic_easy_room.mp4 | OURS-COMPOSITE | 3/3 | 3 | 0 | 0 | 3 | 34.0 | 16.4 / 17.7 | 1.0 |
| synthetic_hard.mp4 | INTERVAL | 3/3 | 6 | 3 | 6 | 0 | 0.0 | - | 1.0 |
| synthetic_hard.mp4 | INTERVAL+VLM | 3/3 | 6 | 3 | 6 | 6 | 6.5 | - | 1.0 |
| synthetic_hard.mp4 | OURS | 0/3 | 0 | 0 | 0 | 0 | 11.7 | 16.9 / 19.0 | 0.0 |
| synthetic_hard.mp4 | OURS-COMPOSITE | 3/3 | 3 | 0 | 3 | 3 | 34.3 | 16.1 / 19.0 | 1.0 |
| synthetic_hard_room.mp4 | INTERVAL | 3/3 | 6 | 3 | 6 | 0 | 0.0 | - | 1.0 |
| synthetic_hard_room.mp4 | INTERVAL+VLM | 3/3 | 6 | 3 | 6 | 6 | 65.9 | - | 1.0 |
| synthetic_hard_room.mp4 | OURS | 0/3 | 0 | 0 | 0 | 0 | 12.5 | 17.3 / 21.1 | 0.0 |
| synthetic_hard_room.mp4 | OURS-COMPOSITE | 3/3 | 3 | 0 | 3 | 3 | 35.4 | 17.2 / 20.3 | 1.0 |
| ALL | INTERVAL | 12/13 | 30 | 18 | 24 | 0 | 0.1 | - | 0.955 |
| ALL | INTERVAL+VLM | 12/13 | 30 | 18 | 24 | 30 | 167.1 | - | 0.955 |
| ALL | OURS | 6/13 | 6 | 0 | 0 | 6 | 106.7 | 16.0 / 18.1 | 0.4 |
| ALL | OURS-COMPOSITE | 13/13 | 13 | 0 | 7 | 13 | 167.8 | 16.0 / 18.2 | 0.976 |
