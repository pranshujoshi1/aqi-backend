import io
import os
import secrets
import time
from datetime import datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pymongo import MongoClient, DESCENDING

# Password code mein nahi rakhte. Laptop pe .env file se, Render pe Environment Variables se aata hai.
try:
    from dotenv import load_dotenv
    load_dotenv()   # .env na ho (jaise Render pe) to kuch nahi hota
except ImportError:
    pass

MONGO_URI = os.environ.get("MONGO_URI")
if not MONGO_URI:
    raise SystemExit("MONGO_URI environment variable set nahi hai.")

API_KEY = os.environ.get("API_KEY")          # ESP32 ye key bhejega, bina key ke /ingest band
PRED_DEVICE = "esp32-01"                     # asli device ka naam (firmware mein bhi yahi hai)
MODEL_CACHE_SECONDS = 600                    # naya model kitni der mein pick up ho

db = MongoClient(MONGO_URI)["aqi_db"]
readings = db["readings"]
models_col = db["models"]        # pipeline.py model file yahan save karta hai
runs_col = db["model_runs"]      # pipeline.py leaderboard yahan save karta hai
readings.create_index([("ts", DESCENDING)])
readings.create_index([("device", 1), ("ts", DESCENDING)])

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ---------------- ML model: MongoDB se load, har 10 minute mein refresh ----------------
_cache = {"at": 0.0, "forecast": None, "anomaly": None}


def get_models():
    if time.time() - _cache["at"] > MODEL_CACHE_SECONDS:
        for name in ("forecast", "anomaly"):
            doc = models_col.find_one({"name": name})
            try:
                _cache[name] = joblib.load(io.BytesIO(bytes(doc["blob"]))) if doc else None
            except Exception as e:   # version mismatch pe server crash na ho
                print(f"Model load nahi hua ({name}): {e}")
                _cache[name] = None
        _cache["at"] = time.time()
    return _cache["forecast"], _cache["anomaly"]


def make_features(x: pd.DataFrame) -> pd.DataFrame:
    """pipeline.py ke features() jaisa hi hona chahiye, warna prediction galat aayegi."""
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
@app.api_route("/", methods=["GET", "HEAD"])
def root():
    return {"status": "ok", "service": "aqi-backend"}


class Reading(BaseModel):
    device: str = Field(min_length=1, max_length=40)
    temp: float = Field(ge=-40, le=85)
    hum: float = Field(ge=0, le=100)
    gas_adc: int = Field(ge=0, le=4095)
    dht_ok: bool = True


@app.post("/ingest")
def ingest(r: Reading, x_api_key: str = Header(default="")):
    if not API_KEY or not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Invalid API key")
    doc = r.model_dump()
    doc["ts"] = datetime.now(timezone.utc)
    readings.insert_one(doc)
    return {"ok": True}


@app.get("/latest")
def latest():
    d = readings.find_one(sort=[("ts", DESCENDING)], projection={"_id": 0})
    return d or {}


@app.get("/history")
def history(limit: int = 200):
    docs = list(readings.find({}, {"_id": 0}).sort("ts", DESCENDING).limit(limit))
    return docs[::-1]


@app.get("/models")
def models_info():
    """Dashboard ke liye: active model ka naam aur dono algorithms ka comparison table."""
    doc = runs_col.find_one(sort=[("trained_at", DESCENDING)], projection={"_id": 0})
    return doc or {}


@app.get("/predict")
def predict():
    forecast_m, anomaly_m = get_models()
    if forecast_m is None or anomaly_m is None:
        return {"ready": False, "reason": "ML model abhi train nahi hua. Data jama ho raha hai."}

    docs = list(readings.find({"device": PRED_DEVICE, "dht_ok": True}, {"_id": 0})
                .sort("ts", DESCENDING).limit(1500))
    if len(docs) < 20:
        return {"ready": False, "reason": f"Device '{PRED_DEVICE}' ka data kam hai."}

    df = pd.DataFrame(docs[::-1])
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_localize(None)
    d = (df.set_index("ts")[["temp", "hum", "gas_adc"]].sort_index()
           .resample(forecast_m["step"]).mean()
           .interpolate(limit=3).dropna())

    X = make_features(d).dropna()
    if X.empty:
        return {"ready": False, "reason": "Pichle 1 ghante ka data poora nahi hai."}

    # Agar koi ML model naive se behtar nahi nikla, to prediction "abhi jaisa hi" rahega
    if forecast_m["model"] is None:
        forecast_gas = float(X.iloc[-1]["gas_now"])
    else:
        row = X.iloc[[-1]][forecast_m["features"]]
        forecast_gas = float(forecast_m["model"].predict(row)[0])

    a = pd.DataFrame({
        "gas_adc": d["gas_adc"], "temp": d["temp"], "hum": d["hum"],
        "gas_diff": d["gas_adc"].diff(),
    }).dropna()
    arow = a.iloc[[-1]][anomaly_m["features"]]
    is_anomaly = bool(anomaly_m["model"].predict(arow)[0] == -1)
    score = float(anomaly_m["model"].decision_function(arow)[0])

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