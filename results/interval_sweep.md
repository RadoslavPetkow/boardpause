# INTERVAL start-offset sweep on `official2.mp4`

For each interval, every start offset from 0 to the interval in 0.5 s steps (captures at offset + k × interval). A version counts as captured if a saved frame's VLM transcription matches its ground truth with difflib ratio ≥ 0.8. Numbers are averages over offsets; INTERVAL+VLM makes one VLM call per image.

| Config | Offsets tried | 3/3 versions captured | Avg versions | Avg images saved | Avg unnecessary | Avg occluded/blurry | VLM calls (with VLM) | Readability |
|---|---|---|---|---|---|---|---|---|
| INTERVAL 1 s | 2 | **100%** | 3.00/3 | 33.5 | 30.5 | 23.5 | 33.5 | 1.000 |
| INTERVAL 2 s | 4 | **100%** | 3.00/3 | 16.2 | 13.2 | 11.8 | 16.2 | 1.000 |
| INTERVAL 5 s | 10 | **70%** | 2.50/3 | 5.9 | 3.4 | 4.2 | 5.9 | 0.822 |
| INTERVAL 10 s | 20 | **15%** | 1.10/3 | 2.5 | 1.4 | 1.7 | 2.5 | 0.363 |
| OURS (frame mode) | any (no clock) | **100%** | 3/3 | 3 | 0 | 0 | 3 | 1.0 |

Offsets where INTERVAL missed at least one version: 1 s → none; 2 s → none; 5 s → [1.5, 2.5, 3.0]; 10 s → [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5]
