from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PairKlines


def rolling_beta_intercept(y: pd.Series, x: pd.Series, window: int) -> tuple[pd.Series, pd.Series]:
    mean_y = y.rolling(window).mean()
    mean_x = x.rolling(window).mean()
    mean_xy = (x * y).rolling(window).mean()
    mean_x2 = (x * x).rolling(window).mean()
    cov_xy = mean_xy - mean_x * mean_y
    var_x = mean_x2 - mean_x * mean_x
    beta = cov_xy / var_x.replace(0.0, np.nan)
    intercept = mean_y - beta * mean_x
    return beta.shift(1), intercept.shift(1)


def robust_z(series: pd.Series, window: int) -> pd.Series:
    median = series.rolling(window, min_periods=max(5, window // 4)).median()
    mad = (series - median).abs().rolling(window, min_periods=max(5, window // 4)).median()
    return ((series - median) / (1.4826 * mad.replace(0.0, np.nan))).clip(-8.0, 8.0)


def zero_cross_count(series: pd.Series, window: int) -> pd.Series:
    sign = np.sign(series.fillna(0.0))
    crossed = (sign * sign.shift(1) < 0).astype(float)
    return crossed.rolling(window, min_periods=1).sum()


def build_pair_features(pair: PairKlines, config: dict[str, object]) -> pd.DataFrame:
    leg1 = pair.leg1
    leg2 = pair.leg2
    df = pair.frame.copy()
    hedge_window = int(config.get("hedge_lookback", 192))
    z_window = int(config.get("z_lookback", 192))
    short_window = int(config.get("short_window", 20))
    long_window = int(config.get("long_window", 96))
    min_history = int(config.get("min_history", max(hedge_window, z_window)))

    y = np.log(df[f"{leg1}_close"].astype(float))
    x = np.log(df[f"{leg2}_close"].astype(float))
    beta, intercept = rolling_beta_intercept(y, x, hedge_window)
    spread = y - (intercept + beta * x)
    center = spread.rolling(z_window, min_periods=max(20, z_window // 2)).mean()
    scale = spread.rolling(z_window, min_periods=max(20, z_window // 2)).std(ddof=0)
    z = (spread - center) / scale.replace(0.0, np.nan)
    dz = z.diff()
    abs_z = z.abs()
    z_accel = dz.diff()
    signed_reversion = -np.sign(z) * dz
    signed_adverse = np.sign(z) * dz
    spread_ret = spread.diff()
    spread_vol = spread_ret.rolling(z_window, min_periods=max(20, z_window // 2)).std(ddof=0)
    beta_drift = (beta / beta.shift(short_window) - 1.0).abs()
    qv = np.log1p(df[f"{leg1}_quote_volume"] + df[f"{leg2}_quote_volume"])
    qv_z = robust_z(qv, long_window)
    short_trend = z.rolling(short_window, min_periods=max(5, short_window // 2)).mean()
    long_trend = z.rolling(long_window, min_periods=max(20, long_window // 2)).mean()
    trend_gap = short_trend - long_trend
    cross_count = zero_cross_count(z, long_window)

    out = pd.DataFrame(
        {
            "open1": df[f"{leg1}_open"],
            "open2": df[f"{leg2}_open"],
            "close1": df[f"{leg1}_close"],
            "close2": df[f"{leg2}_close"],
            "beta": beta,
            "intercept": intercept,
            "spread": spread,
            "z": z,
            "abs_z": abs_z,
            "dz": dz,
            "z_accel": z_accel,
            "signed_reversion": signed_reversion,
            "signed_adverse": signed_adverse,
            "spread_vol": spread_vol,
            "beta_drift": beta_drift,
            "volume_z": qv_z,
            "trend_gap": trend_gap,
            "zero_cross_count": cross_count,
        },
        index=df.index,
    )

    feature_cols = [
        "z",
        "abs_z",
        "dz",
        "z_accel",
        "signed_reversion",
        "signed_adverse",
        "spread_vol",
        "beta_drift",
        "volume_z",
        "trend_gap",
        "zero_cross_count",
    ]
    for col in feature_cols:
        out[f"f_{col}"] = robust_z(out[col], long_window).fillna(0.0).clip(-8.0, 8.0)

    out = out.iloc[min_history:].replace([np.inf, -np.inf], np.nan).dropna(
        subset=["open1", "open2", "close1", "close2", "beta", "z"]
    )
    return out

