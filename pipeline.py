"""
Daily automatic ML pipeline.
1. ESP32 data MongoDB se padhta hai
2. Forecast aur anomaly ke kai algorithms time-based validation se test karta hai
3. Best algorithm apne aap chunta hai
4. Winner ko poore data par retrain karta hai
5. Model aur leaderboard MongoDB mein save karta hai (backend aur dashboard wahin se padhte hain)
"""
import io
import os
import sys
import warnings
import datetime as dt

import joblib
import numpy as np
import pandas as pd
from bson.binary import Binary
from pymongo import MongoClient
from sklearn.base import clone
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              IsolationForest, RandomForestRegressor)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, precision_score, recall_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

warnings.filterwarnings("ignore")

DEVICE = "esp32-01"
STEP = "5min"
HORIZON = 12            # 12 x 5 min = 1 ghanta aage
MIN_STEPS = 500         # ~2 din ka data
MAX_MODEL_MB = 12       # MongoDB document ki limit 16 MB hai

db = MongoClient(os.environ["MONGO_URI"])["aqi_db"]


def load():
    docs = list(db["readings"].find(
        {"device": DEVICE, "dht_ok": True},
        {"_id": 0, "temp": 1, "hum": 1, "gas_adc": 1, "ts": 1}))
    df = pd.DataFrame(docs)
    if df.empty:
        return None
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_localize(None)
    return (df.set_index("ts")[["temp", "hum", "gas_adc"]].sort_index()
              .resample(STEP).mean().interpolate(limit=3).dropna())


def features(x):
    f = pd.DataFrame(index=x.index)
    f["gas_now"] = x["gas_adc"]
    for lag in (1, 2, 3, 6, 12):
        f[f"gas_lag{lag}"] = x["gas_adc"].shift(lag)
    f["gas_roll6"] = x["gas_adc"].rolling(6).mean()
    f["temp"] = x["temp"]
    f["hum"] = x["hum"]
    hour = x.index.hour + x.index.minute / 60
    f["h_sin"] = np.sin(2 * np.pi * hour / 24)
    f["h_cos"] = np.cos(2 * np.pi * hour / 24)
    return f


def anomaly_frame(x):
    return pd.DataFrame({
        "gas_adc": x["gas_adc"], "temp": x["temp"], "hum": x["hum"],
        "gas_diff": x["gas_adc"].diff(),
    }).dropna()


def forecast_candidates():
    # min_samples_leaf aur max_depth model ka size chhota rakhte hain (MongoDB limit)
    return {
        "Ridge (linear)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=60, min_samples_leaf=20,
                                               max_depth=12, n_jobs=-1, random_state=0),
        "Extra Trees": ExtraTreesRegressor(n_estimators=60, min_samples_leaf=20,
                                           max_depth=12, n_jobs=-1, random_state=0),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=200, random_state=0),
    }


def anomaly_candidates():
    return {
        "Isolation Forest": make_pipeline(StandardScaler(),
                                          IsolationForest(contamination=0.02, random_state=0)),
        "Local Outlier Factor": make_pipeline(StandardScaler(),
                                              LocalOutlierFactor(novelty=True, contamination=0.02)),
        "One-Class SVM": make_pipeline(StandardScaler(), OneClassSVM(nu=0.02, gamma="scale")),
    }


def pick_forecast(d):
    X = features(d)
    y = d["gas_adc"].shift(-HORIZON)
    data = pd.concat([X, y.rename("y")], axis=1).dropna()
    X, y = data.drop(columns="y"), data["y"]

    cands = forecast_candidates()
    maes = {"Naive (current value)": []}
    maes.update({name: [] for name in cands})
    for tr, te in TimeSeriesSplit(n_splits=5).split(X):
        maes["Naive (current value)"].append(
            mean_absolute_error(y.iloc[te], X.iloc[te]["gas_now"]))
        for name, m in cands.items():
            m = clone(m).fit(X.iloc[tr], y.iloc[tr])
            maes[name].append(mean_absolute_error(y.iloc[te], m.predict(X.iloc[te])))

    table = {name: {"mae": round(float(np.mean(v)), 1), "mae_std": round(float(np.std(v)), 1)}
             for name, v in maes.items()}
    best = min(table, key=lambda k: table[k]["mae"])

    if best.startswith("Naive"):
        model = None   # koi ML model naive se behtar nahi: prediction naive hi rahega
    else:
        model = clone(cands[best]).fit(X, y)
    payload = {"model": model, "features": list(X.columns), "step": STEP, "horizon": HORIZON}
    return best, table, payload, len(d)


def pick_anomaly(A):
    split = int(len(A) * 0.7)
    tr, te = A.iloc[:split], A.iloc[split:].copy()
    rng = np.random.default_rng(0)
    n = max(5, int(0.02 * len(te)))
    idx = rng.choice(len(te), n, replace=False)
    spike = rng.uniform(500, 1200, n)
    vals = te.to_numpy(dtype=float).copy()
    cols = list(te.columns)
    vals[idx, cols.index("gas_adc")] += spike
    vals[idx, cols.index("gas_diff")] += spike
    te = pd.DataFrame(vals, index=te.index, columns=cols)
    truth = np.zeros(len(te), dtype=int)
    truth[idx] = 1

    cands = anomaly_candidates()
    table = {}
    for name, m in cands.items():
        m = clone(m).fit(tr)
        pred = (m.predict(te) == -1).astype(int)
        table[name] = {
            "precision": round(float(precision_score(truth, pred, zero_division=0)), 2),
            "recall": round(float(recall_score(truth, pred, zero_division=0)), 2),
            "f1": round(float(f1_score(truth, pred, zero_division=0)), 2),
        }
    best = max(table, key=lambda k: table[k]["f1"])
    model = clone(cands[best]).fit(A)
    payload = {"model": model, "features": list(A.columns)}
    return best, table, payload


def save_model(name, algo, payload, steps):
    buf = io.BytesIO()
    joblib.dump(payload, buf)
    data = buf.getvalue()
    if len(data) > MAX_MODEL_MB * 1024 * 1024:
        raise SystemExit(f"{name} model bahut bada hai ({len(data) / 1e6:.1f} MB). Trees kam karo.")
    db["models"].replace_one(
        {"name": name},
        {"name": name, "algo": algo, "steps": steps,
         "trained_at": dt.datetime.utcnow(), "blob": Binary(data)},
        upsert=True)


def main():
    d = load()
    if d is None or len(d) < MIN_STEPS:
        n = 0 if d is None else len(d)
        print(f"Abhi {n} steps hain, {MIN_STEPS} chahiye. Data jama ho raha hai, skip.")
        sys.exit(0)

    fc_best, fc_table, fc_payload, steps = pick_forecast(d)
    an_best, an_table, an_payload = pick_anomaly(anomaly_frame(d))

    save_model("forecast", fc_best, fc_payload, steps)
    save_model("anomaly", an_best, an_payload, steps)

    run = {
        "trained_at": dt.datetime.utcnow(),
        "device": DEVICE,
        "steps": steps,
        "forecast": {"algo": fc_best},
        "forecast_table": fc_table,
        "anomaly": {"algo": an_best},
        "anomaly_table": an_table,
    }
    db["model_runs"].insert_one(run)
    db["model_runs"].delete_many(
        {"trained_at": {"$lt": dt.datetime.utcnow() - dt.timedelta(days=60)}})

    print(f"Forecast best: {fc_best} | Anomaly best: {an_best} | steps: {steps}")
    print("Forecast table:", fc_table)
    print("Anomaly table:", an_table)


if __name__ == "__main__":
    main()