from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Protocol

import numpy as np
import pandas as pd


FEATURES = [
    "f_z",
    "f_abs_z",
    "f_dz",
    "f_z_accel",
    "f_signed_reversion",
    "f_signed_adverse",
    "f_spread_vol",
    "f_beta_drift",
    "f_volume_z",
    "f_trend_gap",
    "f_zero_cross_count",
]


class Node(Protocol):
    def evaluate(self, frame: pd.DataFrame) -> pd.Series:
        ...

    def to_expr(self) -> str:
        ...

    def size(self) -> int:
        ...


@dataclass(frozen=True)
class FeatureNode:
    name: str

    def evaluate(self, frame: pd.DataFrame) -> pd.Series:
        return frame[self.name].astype(float)

    def to_expr(self) -> str:
        return self.name

    def size(self) -> int:
        return 1


@dataclass(frozen=True)
class UnaryNode:
    op: str
    child: Node

    def evaluate(self, frame: pd.DataFrame) -> pd.Series:
        x = self.child.evaluate(frame)
        if self.op == "NEG":
            out = -x
        elif self.op == "ABS":
            out = x.abs()
        elif self.op == "TANH":
            out = np.tanh(x)
        elif self.op == "SIGN":
            out = np.sign(x)
        elif self.op == "DELAY1":
            out = x.shift(1)
        elif self.op == "DELTA1":
            out = x.diff()
        elif self.op == "DECAY3":
            out = x + 0.8 * x.shift(1) + 0.6 * x.shift(2)
        elif self.op == "JUMP":
            out = (x - x.rolling(96, min_periods=20).mean()) / x.rolling(96, min_periods=20).std(ddof=0)
            out = (out - 2.5).clip(lower=0.0)
        else:
            raise ValueError(f"Unsupported unary op: {self.op}")
        return clean_series(out, frame.index)

    def to_expr(self) -> str:
        return f"{self.op}({self.child.to_expr()})"

    def size(self) -> int:
        return 1 + self.child.size()


@dataclass(frozen=True)
class BinaryNode:
    op: str
    left: Node
    right: Node

    def evaluate(self, frame: pd.DataFrame) -> pd.Series:
        x = self.left.evaluate(frame)
        y = self.right.evaluate(frame)
        if self.op == "ADD":
            out = x + y
        elif self.op == "SUB":
            out = x - y
        elif self.op == "MUL":
            out = x * y
        elif self.op == "DIV":
            denom = y.where(y.abs() > 1e-6, np.sign(y) * 1e-6 + 1e-6)
            out = x / denom
        elif self.op == "MAX":
            out = pd.concat([x, y], axis=1).max(axis=1)
        elif self.op == "MIN":
            out = pd.concat([x, y], axis=1).min(axis=1)
        else:
            raise ValueError(f"Unsupported binary op: {self.op}")
        return clean_series(out, frame.index)

    def to_expr(self) -> str:
        return f"{self.op}({self.left.to_expr()},{self.right.to_expr()})"

    def size(self) -> int:
        return 1 + self.left.size() + self.right.size()


UNARY_OPS = ["NEG", "ABS", "TANH", "SIGN", "DELAY1", "DELTA1", "DECAY3", "JUMP"]
BINARY_OPS = ["ADD", "SUB", "MUL", "DIV", "MAX", "MIN"]


def clean_series(series: pd.Series, index: pd.Index) -> pd.Series:
    out = pd.Series(series, index=index).replace([np.inf, -np.inf], np.nan)
    return out.clip(-50.0, 50.0)


def random_formula(rng: random.Random, max_depth: int) -> Node:
    if max_depth <= 0 or rng.random() < 0.25:
        return FeatureNode(rng.choice(FEATURES))
    if rng.random() < 0.45:
        return UnaryNode(rng.choice(UNARY_OPS), random_formula(rng, max_depth - 1))
    return BinaryNode(
        rng.choice(BINARY_OPS),
        random_formula(rng, max_depth - 1),
        random_formula(rng, max_depth - 1),
    )


def formula_complexity_penalty(node: Node) -> float:
    return math.log1p(float(node.size())) * 0.05

