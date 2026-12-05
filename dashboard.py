"""BoardCatcher live hackathon demo dashboard (Streamlit)."""

from __future__ import annotations

import csv
import html
import math
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
CAPTURES_DIR = BASE_DIR / "captures"
NOTES_PATH = BASE_DIR / "notes" / "lesson.md"
CAPTURES_CSV = BASE_DIR / "logs" / "captures.csv"
FRAMES_CSV = BASE_DIR / "logs" / "frames.csv"
BENCH_CSV = BASE_DIR / "results" / "bench.csv"
BENCH_MD = BASE_DIR / "results" / "bench.md"

VERSION_RE = re.compile(r"version_(\d+)\.png$")
BOARD_HDR_RE = re.compile(r"^##\s+Board\s+(\d+)\b.*$")
IMG_LINK_RE = re.compile(r"!\[[^\]]*\]\([^)]*version_(\d+)\.png\)")

st.set_page_config(
    page_title="BoardCatcher",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROJECTOR_CSS = """
<style>
:root {
    --bc-bg: #0b0f17;
    --bc-card: #131a26;
    --bc-card-2: #0f1520;
    --bc-border: #243146;
    --bc-text: #f8fafc;
    --bc-muted: #94a3b8;
    --bc-cyan: #22d3ee;
    --bc-green: #10b981;
    --bc-amber: #f59e0b;
    --bc-blue: #60a5fa;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: var(--bc-bg) !important;
    color: var(--bc-text) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    max-width: 1440px;
    padding-top: 1.6rem !important;
    padding-bottom: 3rem !important;
}

/* Header */
.bc-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    padding-bottom: 1.1rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--bc-border);
}

.bc-title {
    font-size: 3.1rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.05;
    margin: 0;
    color: #ffffff;
}

.bc-subtitle {
    font-size: 1.3rem;
    color: #cbd5e1;
    margin: 0.35rem 0 0 0;
    font-weight: 400;
}

.bc-badges {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem;
}

.bc-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.38rem 0.85rem;
    border-radius: 999px;
    background: #172030;
    border: 1px solid #2b3b55;
    color: #e2e8f0;
    font-size: 0.95rem;
    font-weight: 600;
    white-space: nowrap;
}

.bc-badge-live {
    background: rgba(16, 185, 129, 0.14);
    border-color: rgba(16, 185, 129, 0.45);
    color: #6ee7b7;
}

.bc-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 8px #10b981;
    display: inline-block;
}

/* KPI Metrics */
div[data-testid="stMetric"] {
    background: var(--bc-card);
    border: 1px solid var(--bc-border);
    border-radius: 14px;
    padding: 1rem 1.15rem;
}

div[data-testid="stMetricLabel"] p {
    font-size: 1.02rem !important;
    font-weight: 600 !important;
    color: var(--bc-muted) !important;
}

div[data-testid="stMetricValue"] {
    font-size: 2.35rem !important;
    font-weight: 800 !important;
    color: #ffffff !important;
    line-height: 1.15 !important;
}

div[data-testid="stMetricDelta"] {
    font-size: 0.92rem !important;
}

/* Section headings */
.bc-section-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: #ffffff;
    margin: 1.6rem 0 0.9rem 0;
    letter-spacing: -0.01em;
}

/* Capture cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bc-card) !important;
    border: 1px solid var(--bc-border) !important;
    border-radius: 16px !important;
    padding: 0.35rem 0.55rem !important;
}

.bc-card-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.65rem;
}

.bc-card-left {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.75rem;
}

.bc-version-tag {
    font-size: 1.45rem;
    font-weight: 800;
    color: #ffffff;
}

.bc-time-tag {
    font-size: 1.08rem;
    color: #cbd5e1;
    font-weight: 500;
}

.bc-reason {
    display: inline-block;
    padding: 0.25rem 0.72rem;
    border-radius: 999px;
    font-size: 0.95rem;
    font-weight: 700;
    text-transform: lowercase;
    letter-spacing: 0.01em;
}

.bc-reason-erased {
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(245, 158, 11, 0.45);
    color: #fcd34d;
}

.bc-reason-replaced {
    background: rgba(96, 165, 250, 0.16);
    border: 1px solid rgba(96, 165, 250, 0.45);
    color: #93c5fd;
}

.bc-reason-manual {
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #6ee7b7;
}

.bc-reason-other {
    background: rgba(148, 163, 184, 0.16);
    border: 1px solid rgba(148, 163, 184, 0.4);
    color: #cbd5e1;
}

.bc-img-label {
    font-size: 0.98rem;
    font-weight: 600;
    color: #94a3b8;
    margin-bottom: 0.35rem;
}

.bc-placeholder {
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 220px;
    border-radius: 10px;
    background: var(--bc-card-2);
    border: 1px dashed #334155;
    color: #94a3b8;
    font-size: 1.05rem;
    padding: 1rem;
    text-align: center;
}

.bc-transcript-label {
    font-size: 0.98rem;
    font-weight: 600;
    color: #94a3b8;
    margin: 0.75rem 0 0.3rem 0;
}

/* Code-styled transcription box */
div[data-testid="stCode"] pre, .bc-code-box {
    background: #090d14 !important;
    border: 1px solid #263449 !important;
    border-radius: 10px !important;
    padding: 0.95rem 1.1rem !important;
    font-size: 1.12rem !important;
    line-height: 1.55 !important;
    color: #f1f5f9 !important;
    white-space: pre-wrap !important;
    word-break: break-word !important;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    margin: 0 !important;
}

/* Comparison table */
.bc-table {
    width: 100%;
    border-collapse: collapse;
    background: var(--bc-card);
    border: 1px solid var(--bc-border);
    border-radius: 12px;
    overflow: hidden;
    font-size: 1.08rem;
}

.bc-table th {
    background: #172030;
    color: #cbd5e1;
    font-weight: 700;
    text-align: left;
    padding: 0.85rem 1rem;
    border-bottom: 1px solid var(--bc-border);
}

.bc-table td {
    padding: 0.85rem 1rem;
    color: #f8fafc;
    border-bottom: 1px solid #1e293b;
}

.bc-table tr:last-child td {
    border-bottom: none;
}

.bc-table tr.bc-row-ours td {
    background: rgba(34, 211, 238, 0.08);
    font-weight: 700;
}

.bc-table th.num, .bc-table td.num {
    text-align: right;
    font-variant-numeric: tabular-nums;
}
</style>
"""


def read_csv_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read a CSV file defensively, tolerating missing or half-written files."""
    if not path.is_file():
        return [], []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], []
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return [], []
    try:
        rows = list(csv.reader(lines))
    except csv.Error:
        return [], []
    if not rows:
        return [], []
    header = [h.strip() for h in rows[0]]
    data: list[list[str]] = []
    for row in rows[1:]:
        if len(row) < len(header):
            # Likely a half-written trailing line; skip safely
            continue
        data.append(row[: len(header)])
    return header, data


def parse_float(val: str | None) -> float | None:
    """Parse a finite float, returning None for empty/NaN/invalid values."""
    if val is None:
        return None
    s = val.strip()
    if not s or s.lower() == "nan":
        return None
    try:
        num = float(s)
        return num if math.isfinite(num) else None
    except ValueError:
        return None


def normalize_reason(raw_reason: str) -> tuple[str, str, str]:
    """Map raw catcher reason into (label, detail, css_class)."""
    r = (raw_reason or "").strip()
    low = r.lower()
    if low.startswith("erase"):
        return "erased", "", "bc-reason-erased"
    if low.startswith("replaced"):
        detail = ""
        m = re.search(r"ssim=([0-9.]+)", low)
        if m:
            detail = f"ssim {m.group(1)}"
        return "replaced", detail, "bc-reason-replaced"
    if low.startswith("manual"):
        return "manual", "", "bc-reason-manual"
    if low.startswith("quit"):
        return "quit", "end of stream", "bc-reason-other"
    return (r or "captured"), "", "bc-reason-other"


def format_duration_ago(seconds: float) -> str:
    """Format elapsed seconds for the projector KPI metric."""
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs}s ago"
    mins, rem_s = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem_s:02d}s ago"
    hrs, rem_m = divmod(mins, 60)
    if hrs < 24:
        return f"{hrs}h {rem_m:02d}m ago"
    days, rem_h = divmod(hrs, 24)
    return f"{days}d {rem_h}h ago"


def parse_lesson_notes(path: Path) -> dict[int, str]:
    """Parse VLM transcriptions per board version from notes/lesson.md."""
    if not path.is_file():
        return {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}

    notes: dict[int, str] = {}
    current_ver: int | None = None
    buf: list[str] = []

    def flush() -> None:
        if current_ver is None:
            return
        cleaned_lines = [ln for ln in buf if ln.strip() != "---"]
        body = "\n".join(cleaned_lines).strip()
        if body:
            notes[current_ver] = body

    for line in text.splitlines():
        hdr_m = BOARD_HDR_RE.match(line.strip())
        if hdr_m:
            flush()
            current_ver = int(hdr_m.group(1))
            buf = []
            continue
        if current_ver is None:
            continue
        img_m = IMG_LINK_RE.match(line.strip())
        if img_m:
            if current_ver is None:
                current_ver = int(img_m.group(1))
            continue
        buf.append(line)

    flush()
    return notes


def parse_captures() -> tuple[list[dict], int]:
    """Load saved captures from logs/captures.csv + captures/ directory."""
    header, rows = read_csv_rows(CAPTURES_CSV)
    col = {name: i for i, name in enumerate(header)}

    by_version: dict[int, dict] = {}
    for row in rows:
        saved_val = row[col["saved"]].strip() if "saved" in col else "1"
        if saved_val != "1":
            continue
        rel_file = row[col["file"]].strip() if "file" in col else ""
        if not rel_file:
            continue
        m = VERSION_RE.search(rel_file)
        if not m:
            continue
        ver = int(m.group(1))
        orig_path = BASE_DIR / rel_file
        clean_path = CAPTURES_DIR / f"version_{ver}_clean.png"
        ts = parse_float(row[col["time"]]) if "time" in col else None
        src_t = parse_float(row[col["src_t"]]) if "src_t" in col else None
        sharp = parse_float(row[col["sharpness"]]) if "sharpness" in col else None
        reason = row[col["reason"]] if "reason" in col else ""
        by_version[ver] = {
            "version": ver,
            "orig_path": orig_path,
            "clean_path": clean_path,
            "ts": ts,
            "src_t": src_t,
            "sharp": sharp,
            "reason": reason,
        }

    total_pngs = 0
    if CAPTURES_DIR.is_dir():
        for png in CAPTURES_DIR.glob("*.png"):
            total_pngs += 1
            if png.name.endswith("_clean.png"):
                continue
            m = VERSION_RE.match(png.name)
            if not m:
                continue
            ver = int(m.group(1))
            if ver not in by_version:
                try:
                    mtime = png.stat().st_mtime
                except OSError:
                    mtime = None
                by_version[ver] = {
                    "version": ver,
                    "orig_path": png,
                    "clean_path": CAPTURES_DIR / f"version_{ver}_clean.png",
                    "ts": mtime,
                    "src_t": None,
                    "sharp": None,
                    "reason": "captured",
                }

    captures = sorted(
        by_version.values(),
        key=lambda item: (item["version"], item["ts"] or 0.0),
        reverse=True,
    )
    return captures, total_pngs


def read_detector_median_ms() -> tuple[float | None, int]:
    """Compute median detector ms/frame from logs/frames.csv."""
    header, rows = read_csv_rows(FRAMES_CSV)
    if not header or "det_ms" not in header:
        return None, len(rows)
    idx = header.index("det_ms")
    vals: list[float] = []
    for row in rows:
        v = parse_float(row[idx])
        if v is not None:
            vals.append(v)
    if not vals:
        return None, len(rows)
    return statistics.median(vals), len(rows)


def load_image_safe(path: Path) -> tuple[Image.Image | None, str | None]:
    """Open and fully decode an image so half-written files never crash the UI."""
    if not path.is_file():
        return None, "missing"
    try:
        if path.stat().st_size == 0:
            return None, "writing"
        with Image.open(path) as im:
            im.load()
            return im.copy(), None
    except OSError:
        return None, "writing"


def load_benchmark_data() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load summary comparison (INTERVAL vs OURS) and full table from results/bench.csv."""
    header, rows = read_csv_rows(BENCH_CSV)
    if not header or not rows:
        return None, None
    col = {name: i for i, name in enumerate(header)}
    required = {"video", "config", "versions_captured", "images_saved", "unnecessary", "vlm_calls"}
    if not required.issubset(col.keys()):
        return None, None

    records = []
    for row in rows:
        records.append(
            {
                "video": row[col["video"]].strip(),
                "config": row[col["config"]].strip(),
                "versions_captured": parse_float(row[col["versions_captured"]]) or 0.0,
                "versions_expected": parse_float(row[col["versions_expected"]]) if "versions_expected" in col else None,
                "images_saved": parse_float(row[col["images_saved"]]) or 0.0,
                "unnecessary": parse_float(row[col["unnecessary"]]) or 0.0,
                "vlm_calls": parse_float(row[col["vlm_calls"]]) or 0.0,
                "readability": parse_float(row[col["readability"]]) if "readability" in col else None,
            }
        )
    full_df = pd.DataFrame(records)
    if full_df.empty:
        return None, None

    all_rows = full_df[full_df["video"] == "ALL"].copy()
    if all_rows.empty:
        all_rows = (
            full_df.groupby("config", as_index=False)[
                ["versions_captured", "images_saved", "unnecessary", "vlm_calls"]
            ]
            .sum()
        )

    pair = all_rows[all_rows["config"].isin(["INTERVAL", "OURS"])].copy()
    if pair.empty:
        return None, full_df

    label_map = {
        "INTERVAL": "INTERVAL (every 10 s)",
        "OURS": "OURS (BoardCatcher)",
    }
    pair["Config"] = pair["config"].map(lambda c: label_map.get(c, c))
    order = {"INTERVAL": 0, "OURS": 1}
    pair["_ord"] = pair["config"].map(lambda c: order.get(c, 99))
    pair = pair.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    return pair, full_df


def render_header() -> None:
    """Render static projector-friendly header with device/model badges."""
    st.markdown(
        """
        <div class="bc-header">
            <div>
                <h1 class="bc-title">BoardCatcher</h1>
                <p class="bc-subtitle">Never miss the board &mdash; 100% on-device, no internet</p>
            </div>
            <div class="bc-badges">
                <span class="bc-badge bc-badge-live"><span class="bc-dot"></span>Live &bull; 2s refresh</span>
                <span class="bc-badge">Local VLM: qwen3-vl:4b</span>
                <span class="bc-badge">Detector: YOLOv8n</span>
                <span class="bc-badge">Offline</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(
    captures: list[dict],
    total_pngs: int,
    notes: dict[int, str],
    det_median_ms: float | None,
) -> None:
    """Render top KPI row using st.metric."""
    versions_count = len(captures)
    vlm_calls = len(notes)

    latest_ts: float | None = None
    for cap in captures:
        if cap["ts"] is not None:
            latest_ts = cap["ts"]
            break
    since_str = format_duration_ago(time.time() - latest_ts) if latest_ts is not None else "—"
    det_str = f"{det_median_ms:.1f} ms" if det_median_ms is not None else "—"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Board versions captured", f"{versions_count}")
    c2.metric("Images saved", f"{total_pngs}")
    c3.metric("VLM calls", f"{vlm_calls}")
    c4.metric("Detector median / frame", det_str)
    c5.metric("Time since last capture", since_str)


def render_timeline(captures: list[dict], notes: dict[int, str]) -> None:
    """Render newest-first capture cards with raw vs clean images and VLM notes."""
    st.markdown('<div class="bc-section-title">Captured Board Timeline</div>', unsafe_allow_html=True)
    if not captures:
        st.info("Waiting for the first board capture in captures/ and logs/captures.csv...")
        return

    for cap in captures:
        ver = cap["version"]
        reason_label, reason_detail, reason_cls = normalize_reason(cap["reason"])
        time_parts: list[str] = []
        if cap["ts"] is not None:
            time_parts.append(datetime.fromtimestamp(cap["ts"]).strftime("%H:%M:%S"))
        if cap["src_t"] is not None:
            time_parts.append(f"t = {cap['src_t']:.0f}s")
        time_str = " · ".join(time_parts) if time_parts else "time unknown"
        reason_text = f"{reason_label} ({reason_detail})" if reason_detail else reason_label

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="bc-card-head">
                    <div class="bc-card-left">
                        <span class="bc-version-tag">Version {ver}</span>
                        <span class="bc-time-tag">{html.escape(time_str)}</span>
                    </div>
                    <span class="bc-reason {reason_cls}">{html.escape(reason_text)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_raw, col_clean = st.columns(2, gap="medium")
            with col_raw:
                st.markdown('<div class="bc-img-label">Original Camera Frame</div>', unsafe_allow_html=True)
                raw_img, raw_err = load_image_safe(cap["orig_path"])
                if raw_img is not None:
                    st.image(raw_img, width="stretch")
                else:
                    msg = "Saving original image..." if raw_err == "writing" else "Original image unavailable"
                    st.markdown(f'<div class="bc-placeholder">{msg}</div>', unsafe_allow_html=True)

            with col_clean:
                st.markdown('<div class="bc-img-label">Clean Black-on-White</div>', unsafe_allow_html=True)
                clean_img, clean_err = load_image_safe(cap["clean_path"])
                if clean_img is not None:
                    st.image(clean_img, width="stretch")
                else:
                    msg = (
                        "Saving clean image..."
                        if clean_err == "writing"
                        else f"Clean image not generated ({cap['clean_path'].name})"
                    )
                    st.markdown(f'<div class="bc-placeholder">{html.escape(msg)}</div>', unsafe_allow_html=True)

            transcript = notes.get(ver)
            st.markdown('<div class="bc-transcript-label">Local VLM Transcription (notes/lesson.md)</div>', unsafe_allow_html=True)
            if transcript:
                st.markdown(
                    f'<pre class="bc-code-box">{html.escape(transcript)}</pre>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<pre class="bc-code-box" style="color:#94a3b8;">Pending transcription in notes/lesson.md...</pre>',
                    unsafe_allow_html=True,
                )


def render_benchmark_section() -> None:
    """Render Ours vs baseline comparison from results/bench.csv if present."""
    pair_df, full_df = load_benchmark_data()
    if pair_df is None and full_df is None:
        return

    st.markdown('<div class="bc-section-title">Ours vs Baseline (10 s Interval)</div>', unsafe_allow_html=True)

    if pair_df is not None and not pair_df.empty:
        display_df = pd.DataFrame(
            {
                "Method": pair_df["Config"],
                "Versions captured": pair_df["versions_captured"].astype(int),
                "Images saved": pair_df["images_saved"].astype(int),
                "Unnecessary images": pair_df["unnecessary"].astype(int),
                "VLM calls": pair_df["vlm_calls"].astype(int),
            }
        )

        chart_df = display_df.melt(
            id_vars=["Method"],
            value_vars=["Versions captured", "Images saved", "Unnecessary images", "VLM calls"],
            var_name="Metric",
            value_name="Count",
        )

        chart = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X(
                    "Metric:N",
                    sort=["Versions captured", "Images saved", "Unnecessary images", "VLM calls"],
                    axis=alt.Axis(labelAngle=0, labelFontSize=14, title=None, labelColor="#e2e8f0"),
                ),
                xOffset="Method:N",
                y=alt.Y(
                    "Count:Q",
                    axis=alt.Axis(labelFontSize=13, titleFontSize=14, titleColor="#94a3b8", labelColor="#cbd5e1", gridColor="#243146"),
                ),
                color=alt.Color(
                    "Method:N",
                    scale=alt.Scale(
                        domain=["INTERVAL (every 10 s)", "OURS (BoardCatcher)"],
                        range=["#64748b", "#22d3ee"],
                    ),
                    legend=alt.Legend(orient="top", title=None, labelFontSize=14, labelColor="#f8fafc"),
                ),
                tooltip=["Method", "Metric", "Count"],
            )
            .properties(height=320)
            .configure(background="#131a26")
            .configure_view(strokeWidth=0)
        )

        col_chart, col_table = st.columns([1.2, 1.0], gap="large")
        with col_chart:
            st.altair_chart(chart, width="stretch", theme=None)
        with col_table:
            rows_html = []
            for _, r in display_df.iterrows():
                is_ours = "OURS" in str(r["Method"])
                cls = ' class="bc-row-ours"' if is_ours else ""
                rows_html.append(
                    f"<tr{cls}>"
                    f"<td>{html.escape(str(r['Method']))}</td>"
                    f"<td class='num'>{int(r['Versions captured'])}</td>"
                    f"<td class='num'>{int(r['Images saved'])}</td>"
                    f"<td class='num'>{int(r['Unnecessary images'])}</td>"
                    f"<td class='num'>{int(r['VLM calls'])}</td>"
                    f"</tr>"
                )
            table_html = (
                "<table class='bc-table'>"
                "<thead><tr>"
                "<th>Method</th>"
                "<th class='num'>Versions captured</th>"
                "<th class='num'>Images saved</th>"
                "<th class='num'>Unnecessary images</th>"
                "<th class='num'>VLM calls</th>"
                "</tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody>"
                "</table>"
            )
            st.markdown(table_html, unsafe_allow_html=True)

    if full_df is not None and not full_df.empty:
        extra_configs = set(full_df["config"].unique()) - {"INTERVAL", "OURS"}
        if extra_configs or BENCH_MD.is_file():
            with st.expander("Full benchmark breakdown (results/bench.csv)"):
                st.dataframe(full_df, width="stretch", hide_index=True)


st.markdown(PROJECTOR_CSS, unsafe_allow_html=True)
render_header()


@st.fragment(run_every="2s")
def live_dashboard() -> None:
    captures, total_pngs = parse_captures()
    notes = parse_lesson_notes(NOTES_PATH)
    det_median_ms, _ = read_detector_median_ms()

    render_kpis(captures, total_pngs, notes, det_median_ms)
    render_timeline(captures, notes)
    render_benchmark_section()


live_dashboard()
