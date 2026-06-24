from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class PairKlines:
    leg1: str
    leg2: str
    frame: pd.DataFrame


def load_symbol_klines(kline_dir: str | Path, symbol: str, interval: str) -> pd.DataFrame:
    path = Path(kline_dir) / symbol / f"{interval}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing kline file: {path}")
    df = pd.read_csv(path, low_memory=False)
    required = {"timestamp", "open", "high", "low", "close", "quote_volume"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    keep = ["timestamp", "open", "high", "low", "close", "quote_volume", "trades"]
    keep = [col for col in keep if col in df.columns]
    df = df[keep].set_index("timestamp")
    return df.astype(float)


def load_pair_klines(
    kline_dir: str | Path,
    leg1: str,
    leg2: str,
    interval: str,
    start: str | None = None,
    end: str | None = None,
) -> PairKlines:
    left = load_symbol_klines(kline_dir, leg1, interval)
    right = load_symbol_klines(kline_dir, leg2, interval)
    frame = left.add_prefix(f"{leg1}_").join(right.add_prefix(f"{leg2}_"), how="inner")
    if start:
        frame = frame.loc[pd.Timestamp(start).tz_convert("UTC") :]
    if end:
        frame = frame.loc[: pd.Timestamp(end).tz_convert("UTC")]
    frame = frame.dropna()
    if frame.empty:
        raise ValueError(f"No overlapping data for {leg1}/{leg2}")
    return PairKlines(leg1=leg1, leg2=leg2, frame=frame)
