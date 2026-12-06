import os
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymongo import MongoClient, DESCENDING

# Password code mein nahi rakhte. Laptop pe .env file se, Render pe Environment Variables se aata hai.
try:
    from dotenv import load_dotenv
    load_dotenv()   # .env na ho (jaise Render pe) to kuch nahi hota, koi dikkat nahi
except ImportError:
    pass

MONGO_URI = os.environ.get("MONGO_URI")
if not MONGO_URI:
    raise SystemExit("MONGO_URI environment variable set nahi hai.")
PRED_DEVICE = "synthetic"   # asli data aane par "esp32-01" kar dena

col = MongoClient(MONGO_URI)["aqi_db"]["readings"]
col.create_index([("ts", DESCENDING)])
col.create_index([("device", 1), ("ts", DESCENDING)])

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ---------------- ML models (train.py ne banaye) ----------------


def load_model(path):
    try:
        return joblib.load(path) if os.path.exists(path) else None
    except Exception as e:   # version mismatch etc. pe server crash na ho
        print(f"Model load nahi hua ({path}): {e}")
        return None


FORECAST = load_model("models/forecast.joblib")
ANOMALY = load_model("models/anomaly.joblib")


def make_features(x: pd.DataFrame) -> pd.DataFrame:
    """train.py wale make_features jaisa hi hona chahiye, warna prediction galat aayegi."""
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


# ---------------- API ----------------
@app.get("/")
def root():
    return {"status": "ok", "service": "aqi-backend"}


class Reading(BaseModel):
    device: str
    temp: float
    hum: float
    gas_adc: int
    dht_ok: bool = True


@app.post("/ingest")
def ingest(r: Reading):
    doc = r.model_dump()
    doc["ts"] = datetime.now(timezone.utc)
    col.insert_one(doc)
    return {"ok": True}


@app.get("/latest")
def latest():
    d = col.find_one(sort=[("ts", DESCENDING)], projection={"_id": 0})
    return d or {}


@app.get("/history")
def history(limit: int = 200):
    docs = list(col.find({}, {"_id": 0}).sort("ts", DESCENDING).limit(limit))
    return docs[::-1]


@app.get("/predict")
def predict():
    if FORECAST is None or ANOMALY is None:
        return {"ready": False, "reason": "Model files nahi mili. Pehle python train.py chalao."}

    docs = list(col.find({"device": PRED_DEVICE, "dht_ok": True}, {"_id": 0})
                .sort("ts", DESCENDING).limit(1500))
    if len(docs) < 20:
        return {"ready": False, "reason": f"Device '{PRED_DEVICE}' ka data kam hai."}

    df = pd.DataFrame(docs[::-1])
    df["ts"] = pd.to_datetime(df["ts"])
    d = (df.set_index("ts")[["temp", "hum", "gas_adc"]]
           .resample(FORECAST["step"]).mean()
           .interpolate(limit=3).dropna())

    X = make_features(d).dropna()
    if X.empty:
        return {"ready": False, "reason": "Pichle 1 ghante ka data poora nahi hai."}

    row = X.iloc[[-1]][FORECAST["features"]]
    forecast_gas = float(FORECAST["model"].predict(row)[0])

    a = pd.DataFrame({
        "gas_adc": d["gas_adc"], "temp": d["temp"], "hum": d["hum"],
        "gas_diff": d["gas_adc"].diff(),
    }).dropna()
    arow = a.iloc[[-1]][ANOMALY["features"]]
    is_anomaly = bool(ANOMALY["model"].predict(arow)[0] == -1)
    score = float(ANOMALY["model"].decision_function(arow)[0])

    as_of = X.index[-1].to_pydatetime()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    return {
        "ready": True,
        "device": PRED_DEVICE,
        "as_of": as_of.isoformat(),
        "stale_minutes": round((now - as_of).total_seconds() / 60),
        "current_gas": float(X.iloc[-1]["gas_now"]),
        "forecast_gas": forecast_gas,
        "forecast_for": (as_of + timedelta(hours=1)).isoformat(),
        "anomaly": is_anomaly,
        "anomaly_score": score,
    }
