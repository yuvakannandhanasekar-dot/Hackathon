"""FloodGuard ML river model: gradient-boosted trees, written in pure Python.

For each watched place, FloodGuard learns how *its* river responds to rain, from
10 years of daily river discharge (GloFAS) and rainfall (ERA5):

  inputs   today's flow, how fast it has been changing, rain over the past 1-30 days,
           rain forecast over the coming days, and the season
  target   the change in log(flow) 1, 3, 5 and 7 days ahead

The model is a histogram gradient-boosting regressor (the same idea as LightGBM /
scikit-learn's HistGradientBoosting), implemented here so FloodGuard needs no extra
libraries. It is backtested on the last two years, which it never saw in training,
and compared with "persistence" (assuming the river stays as it is today).
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import threading
import time
from bisect import bisect_right
from datetime import date, timedelta
from pathlib import Path

HORIZONS = (1, 3, 5, 7)
TEST_DAYS = 730
MODEL_VERSION = 1

FEATURES = [
    ("log_q", "Today's river flow"),
    ("dq_1", "Change since yesterday"),
    ("dq_3", "Change over 3 days"),
    ("dq_7", "Change over 7 days"),
    ("q_rel", "Flow compared with normal"),
    ("rain_1", "Rain today"),
    ("rain_3", "Rain, past 3 days"),
    ("rain_7", "Rain, past 7 days"),
    ("rain_14", "Rain, past 14 days"),
    ("rain_30", "Rain, past 30 days"),
    ("rain_next", "Forecast rain ahead"),
    ("doy_sin", "Season (sine)"),
    ("doy_cos", "Season (cosine)"),
]


class ModelError(RuntimeError):
    pass


# =====================================================================================
# Gradient boosting
# =====================================================================================
class HistGradientBoosting:
    """Least-squares gradient boosting with depth-limited trees on binned features."""

    def __init__(self, n_estimators: int = 80, learning_rate: float = 0.1, max_depth: int = 3,
                 min_leaf: int = 25, n_bins: int = 32, subsample: float = 0.7, l2: float = 1.0, seed: int = 7):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_bins = n_bins
        self.subsample = subsample
        self.l2 = l2
        self.seed = seed
        self.edges: list[list[float]] = []
        self.trees: list = []
        self.base = 0.0
        self.importance: list[float] = []

    # ---- binning -------------------------------------------------------------
    def _fit_bins(self, X: list[list[float]]) -> None:
        self.edges = []
        for f in range(len(X[0])):
            values = sorted(row[f] for row in X)
            cuts = []
            for k in range(1, self.n_bins):
                v = values[int(k * (len(values) - 1) / self.n_bins)]
                if not cuts or v > cuts[-1]:
                    cuts.append(v)
            self.edges.append(cuts)

    def _bin_columns(self, X: list[list[float]]) -> list[list[int]]:
        return [[bisect_right(edges, row[f]) for row in X] for f, edges in enumerate(self.edges)]

    # ---- training ------------------------------------------------------------
    def fit(self, X: list[list[float]], y: list[float], progress=None) -> "HistGradientBoosting":
        if len(X) < 4 * self.min_leaf:
            raise ModelError("Not enough data to train.")
        self._fit_bins(X)
        cols = self._bin_columns(X)
        n = len(y)
        self.base = statistics.fmean(y)
        self.importance = [0.0] * len(self.edges)
        self.trees = []
        pred = [self.base] * n
        rng = random.Random(self.seed)
        sample_size = max(2 * self.min_leaf, int(n * self.subsample))
        for m in range(self.n_estimators):
            resid = [y[i] - pred[i] for i in range(n)]
            idx = rng.sample(range(n), sample_size)
            tree = self._grow(idx, resid, cols, 0)
            self.trees.append(tree)
            for i in range(n):
                pred[i] += self._value_binned(tree, cols, i)
            if progress and (m % 10 == 9 or m == self.n_estimators - 1):
                progress((m + 1) / self.n_estimators)
        return self

    def _grow(self, idx: list[int], resid: list[float], cols: list[list[int]], depth: int):
        n = len(idx)
        total = 0.0
        for i in idx:
            total += resid[i]
        leaf = self.learning_rate * total / (n + self.l2)
        if depth >= self.max_depth or n < 2 * self.min_leaf:
            return leaf
        parent = total * total / (n + self.l2)
        best_gain, best_f, best_b = 1e-12, -1, -1
        for f, col in enumerate(cols):
            nb = len(self.edges[f]) + 1
            if nb < 2:
                continue
            sums = [0.0] * nb
            counts = [0] * nb
            for i in idx:
                b = col[i]
                sums[b] += resid[i]
                counts[b] += 1
            s_left, c_left = 0.0, 0
            for b in range(nb - 1):
                s_left += sums[b]
                c_left += counts[b]
                if c_left < self.min_leaf:
                    continue
                c_right = n - c_left
                if c_right < self.min_leaf:
                    break
                s_right = total - s_left
                gain = s_left * s_left / (c_left + self.l2) + s_right * s_right / (c_right + self.l2) - parent
                if gain > best_gain:
                    best_gain, best_f, best_b = gain, f, b
        if best_f < 0:
            return leaf
        self.importance[best_f] += best_gain
        col = cols[best_f]
        left = [i for i in idx if col[i] <= best_b]
        right = [i for i in idx if col[i] > best_b]
        return [best_f, best_b, self._grow(left, resid, cols, depth + 1), self._grow(right, resid, cols, depth + 1)]

    @staticmethod
    def _value_binned(node, cols, i) -> float:
        while isinstance(node, list):
            node = node[2] if cols[node[0]][i] <= node[1] else node[3]
        return node

    # ---- prediction ------------------------------------------------------------
    def predict_one(self, row: list[float]) -> float:
        bins = [bisect_right(edges, row[f]) for f, edges in enumerate(self.edges)]
        out = self.base
        for tree in self.trees:
            node = tree
            while isinstance(node, list):
                node = node[2] if bins[node[0]] <= node[1] else node[3]
            out += node
        return out

    def predict(self, X: list[list[float]]) -> list[float]:
        return [self.predict_one(row) for row in X]

    # ---- persistence -----------------------------------------------------------
    def to_dict(self) -> dict:
        return {"base": self.base, "edges": self.edges, "trees": self.trees, "importance": self.importance,
                "params": {"n_estimators": self.n_estimators, "learning_rate": self.learning_rate,
                           "max_depth": self.max_depth, "min_leaf": self.min_leaf, "n_bins": self.n_bins,
                           "subsample": self.subsample, "l2": self.l2, "seed": self.seed}}

    @classmethod
    def from_dict(cls, data: dict) -> "HistGradientBoosting":
        model = cls(**data["params"])
        model.base = data["base"]
        model.edges = data["edges"]
        model.trees = data["trees"]
        model.importance = data.get("importance", [])
        return model


# =====================================================================================
# Features
# =====================================================================================
class Series:
    """Daily values aligned to a list of dates, with fast window sums."""

    def __init__(self, dates: list[str], values_by_date: dict):
        self.dates = dates
        self.values = [values_by_date.get(d) for d in dates]
        self._sum = [0.0]
        self._missing = [0]
        for v in self.values:
            self._sum.append(self._sum[-1] + (v or 0.0))
            self._missing.append(self._missing[-1] + (v is None))

    def window(self, start: int, end: int) -> float | None:
        """Sum of values[start:end]; None if any value is missing or out of range."""
        if start < 0 or end > len(self.values) or start >= end:
            return None
        if self._missing[end] - self._missing[start]:
            return None
        return self._sum[end] - self._sum[start]


def daterange(start: str, end: str) -> list[str]:
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    return [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


def feature_row(dates: list[str], q: list, rain: Series, t: int, horizon: int, log_median: float) -> list[float] | None:
    """Features at day index t for a forecast `horizon` days ahead, or None if data is missing."""
    if t < 30:
        return None
    qt = q[t]
    needed = (q[t - 1], q[t - 3], q[t - 7])
    if qt is None or any(v is None for v in needed):
        return None
    lq = math.log1p(max(qt, 0.0))
    windows = [rain.window(t - k + 1, t + 1) for k in (1, 3, 7, 14, 30)]
    ahead = rain.window(t + 1, t + 1 + horizon)
    if any(w is None for w in windows) or ahead is None:
        return None
    doy = date.fromisoformat(dates[t]).timetuple().tm_yday
    angle = 2 * math.pi * doy / 365.25
    return [
        lq,
        lq - math.log1p(max(q[t - 1], 0.0)),
        lq - math.log1p(max(q[t - 3], 0.0)),
        lq - math.log1p(max(q[t - 7], 0.0)),
        lq - log_median,
        *windows,
        ahead,
        math.sin(angle),
        math.cos(angle),
    ]


def build_dataset(dates, q, rain: Series, horizon: int, log_median: float):
    X, y, target_dates, base_q = [], [], [], []
    for t in range(30, len(dates) - horizon):
        future = q[t + horizon]
        if future is None:
            continue
        row = feature_row(dates, q, rain, t, horizon, log_median)
        if row is None:
            continue
        X.append(row)
        y.append(math.log1p(max(future, 0.0)) - row[0])
        target_dates.append(dates[t + horizon])
        base_q.append(q[t])
    return X, y, target_dates, base_q


# =====================================================================================
# Evaluation
# =====================================================================================
def nse(observed: list[float], predicted: list[float]) -> float | None:
    """Nash–Sutcliffe efficiency: 1 is perfect, 0 is no better than the average flow."""
    if len(observed) < 2:
        return None
    mean = statistics.fmean(observed)
    denom = sum((o - mean) ** 2 for o in observed)
    if denom <= 0:
        return None
    return 1 - sum((o - p) ** 2 for o, p in zip(observed, predicted)) / denom


def evaluate(observed, predicted, persistence, threshold) -> dict:
    mse_model = statistics.fmean((o - p) ** 2 for o, p in zip(observed, predicted))
    mse_persist = statistics.fmean((o - p) ** 2 for o, p in zip(observed, persistence))
    high = [i for i, o in enumerate(observed) if o >= threshold]
    hits = sum(1 for i in high if predicted[i] >= threshold)
    alarms = [i for i, p in enumerate(predicted) if p >= threshold]
    false_alarms = sum(1 for i in alarms if observed[i] < threshold)
    return {
        "nse": round(nse(observed, predicted) or 0, 3),
        "nse_persistence": round(nse(observed, persistence) or 0, 3),
        "mae": round(statistics.fmean(abs(o - p) for o, p in zip(observed, predicted)), 2),
        "mae_persistence": round(statistics.fmean(abs(o - p) for o, p in zip(observed, persistence)), 2),
        "skill": round(1 - mse_model / mse_persist, 3) if mse_persist > 0 else None,
        "high_flow_days": len(high),
        "detection_rate": round(hits / len(high), 3) if high else None,
        "false_alarm_ratio": round(false_alarms / len(alarms), 3) if alarms else None,
        "test_samples": len(observed),
    }


# =====================================================================================
# Model manager
# =====================================================================================
class ModelManager:
    """Trains, stores and applies one river model per river location."""

    def __init__(self, models_dir: Path, river_series_fn, rain_history_fn, n_estimators: int = 80):
        self.dir = Path(models_dir)
        self.river_series_fn = river_series_fn
        self.rain_history_fn = rain_history_fn
        self.n_estimators = n_estimators
        self._jobs: dict[str, dict] = {}
        self._loaded: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def key(lat: float, lon: float) -> str:
        return f"{lat:.3f}_{lon:.3f}".replace("-", "m")

    def path(self, key: str) -> Path:
        return self.dir / f"river_{key}.json"

    # ---- storage --------------------------------------------------------------
    def load(self, key: str) -> dict | None:
        path = self.path(key)
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            return None
        with self._lock:
            hit = self._loaded.get(key)
            if hit and hit[0] == mtime:
                return hit[1]
        try:
            data = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            return None
        if data.get("version") != MODEL_VERSION:
            return None
        data["_models"] = {int(h): HistGradientBoosting.from_dict(m) for h, m in data["models"].items()}
        with self._lock:
            self._loaded[key] = (mtime, data)
        return data

    def info(self, key: str) -> dict | None:
        data = self.load(key)
        if not data:
            return None
        return {k: v for k, v in data.items() if k not in ("models", "_models")}

    def delete(self, key: str) -> bool:
        try:
            self.path(key).unlink()
        except FileNotFoundError:
            return False
        with self._lock:
            self._loaded.pop(key, None)
        return True

    def list_models(self) -> list[dict]:
        out = []
        for path in sorted(self.dir.glob("river_*.json")):
            info = self.info(path.stem[len("river_"):])
            if info:
                out.append({k: info[k] for k in ("key", "lat", "lon", "trained_at", "duration_s", "n_samples")})
        return out

    # ---- training -------------------------------------------------------------
    def status(self, key: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(key)
            return dict(job) if job else None

    def _set_job(self, key: str, **fields) -> None:
        with self._lock:
            self._jobs.setdefault(key, {}).update(fields)

    def train_async(self, lat: float, lon: float, place: str = "") -> dict:
        key = self.key(lat, lon)
        with self._lock:
            job = self._jobs.get(key)
            if job and job.get("state") == "training":
                return dict(job)
            self._jobs[key] = {"state": "training", "progress": 0.0, "message": "Downloading 10 years of data…",
                               "started": time.time(), "place": place}
        threading.Thread(target=self._train_safe, args=(key, lat, lon), name=f"train-{key}", daemon=True).start()
        return self.status(key)

    def _train_safe(self, key: str, lat: float, lon: float) -> None:
        try:
            self.train(key, lat, lon)
            self._set_job(key, state="done", progress=1.0, message="Model ready.")
        except Exception as exc:  # report every failure to the UI
            self._set_job(key, state="error", message=str(exc))
            print(f"[ml] training failed for {key}: {exc}")

    def train(self, key: str, lat: float, lon: float) -> dict:
        started = time.time()
        river = self.river_series_fn(lat, lon)
        rain_hist = self.rain_history_fn(lat, lon)
        if not river:
            raise ModelError("No river history is available for this place.")
        if not rain_hist:
            raise ModelError("No rainfall history is available for this place.")
        dates = daterange(river["dates"][0], river["dates"][-1])
        q_by_date = dict(zip(river["dates"], river["q"]))
        q = [q_by_date.get(d) for d in dates]
        valid_q = [v for v in q if v is not None]
        if len(valid_q) < 3 * 365:
            raise ModelError("Less than 3 years of river data, too little to learn from.")
        median_q = statistics.median(valid_q)
        if max(valid_q) < 1.0:
            raise ModelError("There is no significant river here to model.")
        sorted_q = sorted(valid_q)
        p90 = sorted_q[int(0.9 * (len(sorted_q) - 1))]
        log_median = math.log1p(median_q)
        rain = Series(dates, dict(zip(rain_hist["dates"], rain_hist["rain"])))
        split_date = (date.fromisoformat(dates[-1]) - timedelta(days=TEST_DAYS)).isoformat()

        models, metrics, backtest = {}, {}, None
        importance = [0.0] * len(FEATURES)
        steps = len(HORIZONS) * 2
        for step_i, h in enumerate(HORIZONS):
            X, y, tdates, base_q = build_dataset(dates, q, rain, h, log_median)
            train_idx = [i for i, d in enumerate(tdates) if d < split_date]
            test_idx = [i for i, d in enumerate(tdates) if d >= split_date]
            if len(train_idx) < 365 or len(test_idx) < 60:
                raise ModelError("Not enough overlapping rain and river data.")

            def report(fraction, step=step_i * 2, h=h, phase="Backtesting"):
                self._set_job(key, progress=round((step + fraction) / steps, 3),
                              message=f"{phase} the {h}-day model…")

            # 1) backtest: train on older years, test on the last two
            model = HistGradientBoosting(n_estimators=self.n_estimators).fit(
                [X[i] for i in train_idx], [y[i] for i in train_idx], progress=report)
            pred_change = model.predict([X[i] for i in test_idx])
            observed = [math.expm1(X[i][0] + y[i]) for i in test_idx]
            predicted = [max(0.0, math.expm1(X[i][0] + p)) for i, p in zip(test_idx, pred_change)]
            persistence = [base_q[i] for i in test_idx]
            metrics[str(h)] = evaluate(observed, predicted, persistence, p90)
            if h == 3:
                tail = slice(-365, None)
                backtest = {
                    "horizon": 3,
                    "dates": [tdates[i] for i in test_idx][tail],
                    "observed": [round(v, 2) for v in observed][tail],
                    "predicted": [round(v, 2) for v in predicted][tail],
                }

            # 2) final model: all years, so the newest behaviour is learned too
            final = HistGradientBoosting(n_estimators=self.n_estimators).fit(
                X, y, progress=lambda f, s=step_i * 2 + 1, h=h: report(f, s, h, "Training"))
            models[str(h)] = final.to_dict()
            total_gain = sum(final.importance) or 1.0
            for f, g in enumerate(final.importance):
                importance[f] += g / total_gain / len(HORIZONS)

        result = {
            "version": MODEL_VERSION,
            "key": key,
            "lat": lat,
            "lon": lon,
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_s": round(time.time() - started, 1),
            "data_start": dates[0],
            "data_end": dates[-1],
            "test_start": split_date,
            "n_samples": len(build_dataset(dates, q, rain, 1, log_median)[0]),
            "median_q": median_q,
            "p90": p90,
            "log_median": log_median,
            "horizons": list(HORIZONS),
            "metrics": metrics,
            "importance": sorted(
                [{"feature": FEATURES[f][0], "label": FEATURES[f][1], "share": round(v, 4)}
                 for f, v in enumerate(importance)], key=lambda r: -r["share"]),
            "backtest": backtest,
            "models": models,
        }
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(result, separators=(",", ":")), "utf-8")
        os.replace(tmp, self.path(key))
        print(f"[ml] trained river model {key} in {result['duration_s']} s "
              f"(3-day NSE {metrics['3']['nse']}, skill {metrics['3']['skill']})")
        return result

    # ---- forecasting ------------------------------------------------------------
    def forecast(self, key: str, river_daily: dict | None, weather: dict) -> dict | None:
        """7-day flow forecast from the trained model and the current weather forecast."""
        data = self.load(key)
        if not data or not river_daily:
            return None
        today = weather["today"]
        series = self.river_series_fn(data["lat"], data["lon"]) or {"dates": [], "q": []}
        rain_hist = self.rain_history_fn(data["lat"], data["lon"]) or {"dates": [], "rain": []}

        q_by_date = dict(zip(series["dates"], series["q"]))
        for d, v in zip(river_daily.get("time") or [], river_daily.get("river_discharge") or []):
            if d <= today and isinstance(v, (int, float)):
                q_by_date[d] = v
        rain_by_date = dict(zip(rain_hist["dates"], rain_hist["rain"]))
        daily = weather["daily"]
        for d, v in zip(daily.get("time") or [], daily.get("precipitation_sum") or []):
            rain_by_date[d] = v if isinstance(v, (int, float)) else 0.0

        last_day = (date.fromisoformat(today) + timedelta(days=max(HORIZONS))).isoformat()
        start_day = (date.fromisoformat(today) - timedelta(days=40)).isoformat()
        dates = daterange(start_day, last_day)
        q = [q_by_date.get(d) for d in dates]
        # small gaps in recent history: carry the last known flow forward
        for i in range(1, len(q)):
            if q[i] is None and dates[i] <= today:
                q[i] = q[i - 1]
        rain = Series(dates, {d: (rain_by_date.get(d) if rain_by_date.get(d) is not None else 0.0) for d in dates})
        t = dates.index(today)
        if q[t] is None:
            return None

        log_points = {0: math.log1p(max(q[t], 0.0))}
        for h in HORIZONS:
            row = feature_row(dates, q, rain, t, h, data["log_median"])
            if row is None:
                return None
            log_points[h] = row[0] + data["_models"][h].predict_one(row)
        # linear interpolation in log space for the days between horizons
        values = []
        known = sorted(log_points)
        for day in range(1, max(HORIZONS) + 1):
            if day in log_points:
                lv = log_points[day]
            else:
                lo = max(k for k in known if k < day)
                hi = min(k for k in known if k > day)
                lv = log_points[lo] + (log_points[hi] - log_points[lo]) * (day - lo) / (hi - lo)
            values.append(round(max(0.0, math.expm1(lv)), 2))
        return {
            "dates": dates[t + 1:t + 1 + max(HORIZONS)],
            "q": values,
            "today_q": round(q[t], 2),
            "trained_at": data["trained_at"],
            "skill_3d": data["metrics"]["3"]["skill"],
            "nse_3d": data["metrics"]["3"]["nse"],
        }
