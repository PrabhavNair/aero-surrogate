"""File loaders for ingest.py.

Each returns a list of {"text", "metadata"} dicts, optionally with "embed_text".
To add a file type, register a loader in LOADER_REGISTRY.
"""

import csv
import statistics
from pathlib import Path

import numpy as np

import config


def _parse_lednicer_dat(text: str):
    """Parse an airfoil .dat file into (title, upper, lower).

    Also handles single-loop Selig files.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    title = lines[0].strip() if lines else "Unknown airfoil"

    body = lines[2:] if len(lines) > 2 else []
    blocks, current = [], []
    for ln in body:
        if ln == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(ln)
    if current:
        blocks.append(current)

    def parse_pairs(block_lines):
        pairs = []
        for ln in block_lines:
            parts = ln.split()
            if len(parts) < 2:
                continue
            try:
                x, y = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            pairs.append((x, y))
        return pairs

    if len(blocks) >= 2:
        upper = parse_pairs(blocks[0])
        lower = parse_pairs(blocks[1])
    elif len(blocks) == 1:
        # Selig format: one loop, so split at the leading edge (minimum x).
        pairs = parse_pairs(blocks[0])
        if not pairs:
            upper, lower = [], []
        else:
            le_idx = min(range(len(pairs)), key=lambda i: pairs[i][0])
            upper = list(reversed(pairs[: le_idx + 1]))
            lower = pairs[le_idx:]
    else:
        upper, lower = [], []

    return title, upper, lower


def _airfoil_stats(upper, lower):
    """Max thickness and camber, as % of chord."""
    if len(upper) < 2 or len(lower) < 2:
        return None

    xu, yu = zip(*sorted(upper))
    xl, yl = zip(*sorted(lower))
    xu, yu, xl, yl = np.array(xu), np.array(yu), np.array(xl), np.array(yl)

    lo = max(xu.min(), xl.min())
    hi = min(xu.max(), xl.max())
    if hi <= lo:
        return None

    common_x = np.linspace(lo, hi, 200)
    yu_i = np.interp(common_x, xu, yu)
    yl_i = np.interp(common_x, xl, yl)

    thickness = yu_i - yl_i
    camber = (yu_i + yl_i) / 2.0

    t_idx = int(np.argmax(thickness))
    c_idx = int(np.argmax(np.abs(camber)))

    return {
        "max_thickness_pct": round(float(thickness[t_idx]) * 100, 2),
        "max_thickness_loc_pct": round(float(common_x[t_idx]) * 100, 1),
        "max_camber_pct": round(float(camber[c_idx]) * 100, 2),
        "max_camber_loc_pct": round(float(common_x[c_idx]) * 100, 1),
    }


def load_dat(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    title, upper, lower = _parse_lednicer_dat(text)
    stats = _airfoil_stats(upper, lower)

    # Words like "sailplane" are often only in the filename, not the title,
    # so put both in the summary.
    filename_desc = path.stem
    summary_lines = [
        f"{filename_desc} ({title}) airfoil coordinate data.",
        f"{len(upper)} upper-surface points, {len(lower)} lower-surface points.",
    ]
    if stats:
        summary_lines.append(
            "Max thickness {t:.1f}% chord at {tl:.0f}% chord. "
            "Max camber {c:+.1f}% chord at {cl:.0f}% chord.".format(
                t=stats["max_thickness_pct"],
                tl=stats["max_thickness_loc_pct"],
                c=stats["max_camber_pct"],
                cl=stats["max_camber_loc_pct"],
            )
        )
    summary = " ".join(summary_lines)

    body = "Upper surface (x, y):\n"
    body += "\n".join(f"{x:.6f} {y:.6f}" for x, y in upper)
    body += "\nLower surface (x, y):\n"
    body += "\n".join(f"{x:.6f} {y:.6f}" for x, y in lower)

    chunk_text = f"{summary}\n\n{body}"

    metadata = {
        "filename": path.name,
        "title": title,
        "kind": "airfoil",
        "num_points_upper": len(upper),
        "num_points_lower": len(lower),
    }
    if stats:
        metadata.update(stats)

    # Embed only the summary: coordinate blocks look alike across files and
    # drown out what tells them apart.
    return [{"text": chunk_text, "embed_text": summary, "metadata": metadata}]


def _split_text(text: str, size: int, overlap: int):
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def load_text(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    pieces = _split_text(text, config.TEXT_CHUNK_SIZE, config.TEXT_CHUNK_OVERLAP)
    chunks = []
    for i, piece in enumerate(pieces):
        chunks.append(
            {
                "text": piece,
                "metadata": {
                    "filename": path.name,
                    "title": path.stem,
                    "kind": "text",
                    "chunk_index": i,
                    "num_chunks": len(pieces),
                },
            }
        )
    return chunks


def load_csv(path: Path):
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        return []

    header, data_rows = rows[0], rows[1:]

    col_summaries = []
    for col_idx, col_name in enumerate(header):
        values = []
        for row in data_rows:
            if col_idx < len(row):
                try:
                    values.append(float(row[col_idx]))
                except ValueError:
                    pass
        if values:
            col_summaries.append(
                f"{col_name}: min={min(values):.4g}, max={max(values):.4g}, "
                f"mean={statistics.fmean(values):.4g}"
            )
        else:
            col_summaries.append(f"{col_name}: non-numeric")

    summary = (
        f"CSV file '{path.name}' with {len(data_rows)} rows and "
        f"{len(header)} columns: {', '.join(header)}.\n"
        + "\n".join(col_summaries)
    )

    base_metadata = {
        "filename": path.name,
        "title": path.stem,
        "kind": "csv",
        "num_rows": len(data_rows),
        "columns": ", ".join(header),
    }

    chunks = [
        {
            "text": summary,
            "embed_text": summary,
            "metadata": {**base_metadata, "chunk_index": 0},
        }
    ]

    batch_size = 50
    for batch_start in range(0, len(data_rows), batch_size):
        batch = data_rows[batch_start : batch_start + batch_size]
        row_text = "\n".join(", ".join(row) for row in batch)
        row_end = batch_start + len(batch) - 1
        text = (
            f"Rows {batch_start}-{row_end} of "
            f"'{path.name}' (columns: {', '.join(header)}):\n{row_text}"
        )
        # Embed a description, not the rows: raw numbers embed poorly.
        embed_text = f"Data rows {batch_start}-{row_end} from '{path.name}', columns: {', '.join(header)}"
        chunks.append(
            {
                "text": text,
                "embed_text": embed_text,
                "metadata": {
                    **base_metadata,
                    "chunk_index": len(chunks),
                    "row_start": batch_start,
                    "row_end": row_end,
                },
            }
        )

    return chunks


LOADER_REGISTRY = {
    ".dat": load_dat,
    ".txt": load_text,
    ".md": load_text,
    ".csv": load_csv,
}
