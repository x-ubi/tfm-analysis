"""Overlap of the evaluated tasks with GiftEvalPretrain, a pretraining source of TimesFM 2.5.

The model card of TimesFM 2.5 names the collection ``Salesforce/GiftEvalPretrain`` among
its pretraining data. This script downloads the folders of that collection that could
contain evaluated series and compares the values with the benchmark files:

- ``cdc_fluview_ilinet`` against the ILI panel (weekly; the item ``national``),
- ``traffic_hourly`` against the Traffic panel (hourly, 862 series),
- ``weather`` and ``oikolab_weather``, the two folders with weather in their name, whose
  frequency, number of series and length are recorded (the Weather panel has 21 series of
  52,695 ten-minute observations).

It also stores the list of the folders of the collection. No forecasting model is run.

    uv run python scripts/check_pretraining_overlap.py

Downloads go to data/pretraining_overlap (kept, not downloaded again), results to
outputs/pretraining_overlap:

- ``summary.json``: source, file sizes and checksums, and the results per task,
- ``collection_folders.csv``: the folders of the collection,
- ``ili_series.csv``: for every ILI series the best matching variate of the item
  ``national`` and the differences, over the whole series and over the test weeks,
- ``traffic_windows.csv``: the number of observations of every forecast window that lie
  inside the pretraining file.

The ILI values are compared by relative difference because the surveillance data are
revised after publication; a series counts as matched if the median relative difference
is below ``ILI_MEDIAN_TOLERANCE`` and the correlation above ``ILI_MIN_CORRELATION``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = "Salesforce/GiftEvalPretrain"
BASE = f"https://huggingface.co/datasets/{COLLECTION}/resolve/main"
TREE = f"https://huggingface.co/api/datasets/{COLLECTION}/tree/main?recursive=false&limit=1000"
FOLDERS = ["cdc_fluview_ilinet", "traffic_hourly", "weather", "oikolab_weather"]
BENCHMARK = ROOT / "data/longhorizon2/all_six_datasets"
# Forecast windows of the stages after the benchmark (configs/combination.yaml): horizon 48,
# 20 windows for Traffic and 10 for ILI; window 0 is the last one.
HORIZON = 48
WINDOWS = {"ili": 10, "traffic": 20}
ILI_MEDIAN_TOLERANCE = 0.01
ILI_MIN_CORRELATION = 0.999
TRAFFIC_TOLERANCE = 1e-5


def download(folder: str, directory: Path) -> Path:
    target = directory / folder / "data.arrow"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{BASE}/{folder}/data-00000-of-00001.arrow", target)
    return target


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_arrow(path: Path) -> pa.Table:
    try:
        return pa.ipc.open_stream(path).read_all()
    except pa.ArrowInvalid:
        return pa.ipc.open_file(path).read_all()


def collection_folders() -> list[str]:
    with urllib.request.urlopen(TREE) as response:
        entries = json.load(response)
    return sorted(entry["path"] for entry in entries if entry["type"] == "directory")


def check_ili(path: Path) -> tuple[dict, pd.DataFrame]:
    table = read_arrow(path)
    items = table.column("item_id").to_pylist()
    row = table.slice(items.index("national"), 1).to_pylist()[0]
    variates = np.array([np.asarray(v, dtype=float) for v in row["target"]])
    start = pd.Timestamp(row["start"])
    frame = pd.read_csv(BENCHMARK / "ILI/Y_df.csv")
    n = len(frame)
    test = WINDOWS["ili"] * HORIZON
    rows = []
    for name in [c for c in frame.columns if c != "date"]:
        y = frame[name].to_numpy(dtype=float)
        best = None
        for index, values in enumerate(variates):
            for offset in range(len(values) - n + 1):
                segment = values[offset:offset + n]
                if np.isnan(segment).any():
                    continue
                median = float(np.median(np.abs(segment - y) / (np.abs(y) + 1e-9)))
                if best is None or median < best[0]:
                    best = (median, index, offset)
        median, index, offset = best
        segment = variates[index][offset:offset + n]
        relative = np.abs(segment - y) / (np.abs(y) + 1e-9)
        correlation = float(np.corrcoef(segment, y)[0, 1])
        rows.append({
            "series": name,
            "variate": index,
            "offset_weeks": offset,
            "label_start": frame["date"].iloc[0][:10],
            "label_end": frame["date"].iloc[-1][:10],
            "week_start": (start + pd.Timedelta(weeks=offset)).date().isoformat(),
            "week_end": (start + pd.Timedelta(weeks=offset + n - 1)).date().isoformat(),
            "n_weeks": n,
            "median_relative_difference": median,
            "max_relative_difference": float(relative.max()),
            "max_relative_difference_test_weeks": float(relative[-test:].max()),
            "correlation": correlation,
            "matched": bool(median < ILI_MEDIAN_TOLERANCE and correlation > ILI_MIN_CORRELATION),
        })
    result = pd.DataFrame(rows)
    matched = result[result["matched"]]
    summary = {
        "pretraining_item": "national",
        "pretraining_start": start.date().isoformat(),
        "pretraining_end": (start + pd.Timedelta(weeks=variates.shape[1] - 1)).date().isoformat(),
        "pretraining_variates": int(variates.shape[0]),
        "pretraining_weeks": int(variates.shape[1]),
        "benchmark_series": int(len(result)),
        "matched_series": int(len(matched)),
        "matched_names": matched["series"].tolist(),
        "test_weeks": test,
        "test_weeks_inside_pretraining_file": test if len(matched) else 0,
    }
    return summary, result


def check_traffic(path: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    table = read_arrow(path)
    items = table.column("item_id").to_pylist()
    pretraining = np.stack([np.asarray(v, dtype=float) for v in table.column("target").to_pylist()])
    frame = pd.read_csv(BENCHMARK / "TrafficL/Y_df.csv")
    names = [c for c in frame.columns if c != "date"]
    benchmark = frame[names].to_numpy(dtype=float).T
    n, length = benchmark.shape[1], pretraining.shape[1]
    # Alignment: pretraining index = benchmark index + offset, found on a stretch near the end
    # of the pretraining series with the first benchmark series.
    stretch = (length - 600, length - 100)
    candidates = []
    for offset in range(-400, 401):
        low, high = stretch[0] - offset, stretch[1] - offset
        if low < 0 or high > n:
            continue
        distance = np.abs(pretraining[:, stretch[0]:stretch[1]] - benchmark[0, low:high]).max(axis=1).min()
        candidates.append((float(distance), offset))
    offset = min(candidates)[1]
    first, last = max(0, -offset), min(n, length - offset)  # benchmark range inside the file
    rows = []
    for index, name in enumerate(names):
        distance = np.abs(pretraining[:, first + offset:last + offset] - benchmark[index, first:last]).max(axis=1)
        match = int(distance.argmin())
        rows.append({"series": name, "pretraining_item": items[match], "pretraining_row": match,
                     "max_abs_difference": float(distance[match]),
                     "matched": bool(distance[match] < TRAFFIC_TOLERANCE)})
    series = pd.DataFrame(rows)
    windows = []
    for window in range(WINDOWS["traffic"]):
        low, high = n - (window + 1) * HORIZON, n - window * HORIZON
        windows.append({"window": window, "first_observation": low, "last_observation": high - 1,
                        "observations_inside_pretraining_file": int(max(0, min(high, last) - max(low, first)))})
    windows = pd.DataFrame(windows)
    starts = sorted({str(s) for s in table.column("start").to_pylist()})
    summary = {
        "pretraining_series": int(pretraining.shape[0]),
        "pretraining_length": int(length),
        "pretraining_start": starts,
        "benchmark_series": int(len(names)),
        "benchmark_length": int(n),
        "offset": int(offset),
        "benchmark_observations_inside_pretraining_file": [int(first), int(last - 1)],
        "benchmark_observations_after_pretraining_file": int(n - last),
        "matched_series": int(series["matched"].sum()),
        "distinct_pretraining_series_matched": int(series["pretraining_row"].nunique()),
        "largest_abs_difference": float(series["max_abs_difference"].max()),
        "windows_fully_inside": windows.loc[windows["observations_inside_pretraining_file"] == HORIZON, "window"].tolist(),
        "windows_partly_inside": windows.loc[windows["observations_inside_pretraining_file"].between(1, HORIZON - 1), "window"].tolist(),
        "windows_outside": windows.loc[windows["observations_inside_pretraining_file"] == 0, "window"].tolist(),
    }
    return summary, series, windows


def describe(path: Path) -> dict:
    table = read_arrow(path)
    lengths = [len(v) for v in table.column("target").to_pylist()]
    starts = table.column("start").to_pylist()
    return {
        "series": int(table.num_rows),
        "frequencies": sorted(set(table.column("freq").to_pylist())),
        "first_start": str(min(starts)),
        "last_start": str(max(starts)),
        "shortest": int(min(lengths)),
        "longest": int(max(lengths)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=str(ROOT / "data/pretraining_overlap"))
    parser.add_argument("--outputs-dir", default=str(ROOT / "outputs/pretraining_overlap"))
    args = parser.parse_args()
    data, out = Path(args.data_dir), Path(args.outputs_dir)
    out.mkdir(parents=True, exist_ok=True)

    folders = collection_folders()
    pd.DataFrame({"folder": folders}).to_csv(out / "collection_folders.csv", index=False)
    paths = {folder: download(folder, data) for folder in FOLDERS}

    ili, ili_series = check_ili(paths["cdc_fluview_ilinet"])
    traffic, _, traffic_windows = check_traffic(paths["traffic_hourly"])
    ili_series.to_csv(out / "ili_series.csv", index=False)
    traffic_windows.to_csv(out / "traffic_windows.csv", index=False)

    weather = pd.read_csv(BENCHMARK / "Weather/Y_df.csv", usecols=["date"])
    summary = {
        "collection": COLLECTION,
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "collection_folders": len(folders),
        "files": {folder: {"bytes": path.stat().st_size, "sha256": sha256(path)} for folder, path in paths.items()},
        "ili": ili,
        "traffic": traffic,
        "weather": {
            "benchmark": {"series": 21, "frequency": "10min", "length": int(len(weather)),
                          "first": weather["date"].iloc[0], "last": weather["date"].iloc[-1]},
            "weather": describe(paths["weather"]),
            "oikolab_weather": describe(paths["oikolab_weather"]),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("ili", "traffic", "weather")}, indent=2))
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
