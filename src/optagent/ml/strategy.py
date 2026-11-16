"""The trained model as a backtest/paper-trading Strategy.

At each 5-minute decision minute it scores the same candidates, with the same feature functions, as the
training dataset, and signals the best one only if its predicted net return clears the validation threshold.
The 1.5:1 reward:risk filter is not used here (expected_return_pct stays None): the model predicts a mean
outcome, and the validation-chosen threshold is its quality gate.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from optagent.backtest.strategy import MinuteContext, Signal
from optagent.config import Settings
from optagent.ml.dataset import VIX_NAME
from optagent.ml.features import FEATURE_COLUMNS, DayData, candidate_features, expiry_for, index_features
from optagent.ml.labels import DECISION_END, DECISION_START, DECISION_STEP_MIN, atm_and_step

Predictor = Callable[[pd.DataFrame], np.ndarray]


def is_decision_minute(ctx: MinuteContext) -> bool:
    t = ctx.ts.time()
    return DECISION_START <= t <= DECISION_END and (t.hour * 60 + t.minute - 570) % DECISION_STEP_MIN == 0


class ModelStrategy:
    name = "model"

    def __init__(self, predictor: Predictor, threshold: float, settings: Settings, lot_size: int, md,
                 trading_days: set[date]):
        self._predict = predictor
        self.threshold = threshold
        self._settings = settings
        self._lot_size = lot_size
        self._md = md
        self._trading = set(trading_days)
        self._sorted_days = sorted(self._trading)
        self._days: dict[tuple[str, date], DayData] = {}

    @classmethod
    def from_dir(cls, model_dir: Path, settings: Settings, lot_size: int, md, trading_days: set[date]):
        model_dir = Path(model_dir)
        columns = json.loads((model_dir / "feature_columns.json").read_text())
        if columns != FEATURE_COLUMNS:
            raise ValueError("model was trained on different features; retrain it")
        booster = lgb.Booster(model_file=str(model_dir / "model.txt"))
        threshold = json.loads((model_dir / "threshold.json").read_text())["threshold"]
        return cls(lambda X: booster.predict(X[FEATURE_COLUMNS]), threshold, settings, lot_size, md, trading_days)

    def _day(self, underlying: str, day: date) -> DayData:
        key = (underlying, day)
        if key not in self._days:
            self._days.clear()  # one day at a time keeps memory flat over long backtests
            earlier = [d for d in self._sorted_days if d < day]
            md = self._md
            self._days[key] = DayData(
                underlying, day, md.index_bars(underlying, day), md.contract_bars(underlying, day),
                md.index_bars(underlying, earlier[-1]) if earlier else None, md.index_bars(VIX_NAME, day),
                expiry_for(day, underlying, self._trading, self._settings.holidays), self._lot_size,
                self._settings.risk.capital,
                self._settings.risk.max_risk_per_trade_pct)
        return self._days[key]

    def candidates(self, ctx: MinuteContext) -> pd.DataFrame:
        """Feature rows for every allowed candidate at ctx.ts (same rules as the training labels)."""
        dd = self._day(ctx.underlying, ctx.ts.date())
        t = ctx.ts
        chain = dd.chain_at.get(t)
        if chain is None or chain.empty or t not in dd.pos:
            return pd.DataFrame(columns=["strike", "option_type", "offset"] + FEATURE_COLUMNS)
        atm, step = atm_and_step(list(chain["strike"]), dd.spot(t))
        base = index_features(dd, t)
        rows = []
        for off in self._settings.risk.strike_offsets_allowed:
            if off != 0 and step is None:
                continue
            strike = atm + off * (step or 0.0)
            for typ in ("CE", "PE"):
                if (strike, typ, t) not in dd.quote:
                    continue
                rows.append({"strike": strike, "option_type": typ, "offset": off,
                             **candidate_features(dd, t, strike, typ, off, base)})
        return pd.DataFrame(rows, columns=["strike", "option_type", "offset"] + FEATURE_COLUMNS)

    def signal(self, ctx: MinuteContext) -> Signal | None:
        if not is_decision_minute(ctx):
            return None
        cands = self.candidates(ctx)
        if cands.empty:
            return None
        pred = np.asarray(self._predict(cands[FEATURE_COLUMNS]), dtype=float)
        i = int(np.argmax(pred))
        if pred[i] < self.threshold:
            return None
        best = cands.iloc[i]
        return Signal(str(best["option_type"]), int(best["offset"]), f"model {pred[i]:.3f}", score=float(pred[i]))
