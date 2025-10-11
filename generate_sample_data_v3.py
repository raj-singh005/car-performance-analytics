import numpy as np, pandas as pd
from datetime import datetime, timedelta
from math import cos, radians
from pathlib import Path

np.random.seed(11)
R_EARTH = 6371000.0  # meters
KM_TO_M = 1000.0

def _step_latlon(lat, lon, meters, bearing_deg):
    # equirectangular step (good enough for small distances)
    dlat = (meters / R_EARTH) * (180/np.pi)
    dlon = (meters / (R_EARTH * cos(radians(lat)))) * (180/np.pi)
    return lat + dlat * np.cos(radians(bearing_deg)), lon + dlon * np.sin(radians(bearing_deg))

def _segment(minutes, speed_mu, speed_sd, **kw):
    t = np.arange(minutes)
    sp = np.clip(np.random.normal(speed_mu, speed_sd, minutes), 0, None)
    for i in range(1, minutes):
        sp[i] = max(0, 0.75*sp[i-1] + 0.25*sp[i] + np.random.normal(0, 0.35))
    rpm = np.clip(1800 + sp*18 + np.random.normal(0, 180, minutes), 700, 6500)
    thr = np.clip(np.random.normal(20, 7, minutes) + sp*0.12, 0, 100)
    clt = np.clip(np.random.normal(88, 3, minutes) + (sp>60)*1.3, 70, 112)
    return sp, rpm, thr, clt

def build_day(start_time, start_lat=52.9548, start_lon=-1.1581):
    blocks = [
        ("city_am", 35, dict(speed_mu=48, speed_sd=12),  30),  # 30 mph zone ~48 km/h
        ("idle",    10, dict(speed_mu=0,  speed_sd=0),    0),
        ("mway1",   60, dict(speed_mu=112, speed_sd=10),  70),
        ("idle",     8, dict(speed_mu=0,  speed_sd=0),    0),
        ("hill",    25, dict(speed_mu=80, speed_sd=12),   25),
        ("mway2",   45, dict(speed_mu=108, speed_sd=10),  110),
        ("city_pm", 30, dict(speed_mu=52, speed_sd=10),  330),
    ]
    rows = []
    cur = start_time
    lat, lon = start_lat, start_lon
    dist_cum = 0.0; fuel_cum = 0.0

    for name, mins, params, bearing in blocks:
        sp, rpm, thr, clt = _segment(mins, **params)
        if name == "hill":
            j = np.random.randint(5, min(15, mins))
            clt[j:j+3] = np.minimum(clt[j:j+3] + 10, 112)
        for i in range(mins):
            # integrate distance & fuel
            dist_cum += sp[i] / 60.0
            lph = 1.0 + (rpm[i]/1000.0)*0.55 + (thr[i]/100.0)*1.5
            fuel_cum += lph / 60.0
            # step lat/lon by minute distance
            meters = (sp[i] * KM_TO_M) / 60.0
            lat, lon = _step_latlon(lat, lon, meters, bearing + np.random.normal(0, 4))
            rows.append({
                "timestamp": cur,
                "phase": name,
                "speed_kmh": sp[i],
                "rpm": rpm[i],
                "throttle_pct": thr[i],
                "coolant_c": clt[i],
                "distance_km_cum": dist_cum,
                "fuel_l_cum": fuel_cum,
                "lat": lat,
                "lon": lon
            })
            cur += timedelta(minutes=1)
    df = pd.DataFrame(rows)
    # add deltas & UK metrics helpers
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    df["distance_km"] = df["distance_km_cum"].diff().clip(lower=0).fillna(0)
    df["fuel_l"] = df["fuel_l_cum"].diff().clip(lower=0).fillna(0)
    KM_TO_MILES = 0.621371; L_PER_UK_GAL = 4.54609
    df["inst_mpg_uk"] = (df["distance_km"]*KM_TO_MILES) / (df["fuel_l"]/L_PER_UK_GAL).replace(0, np.nan)
    df["mpg_uk_roll15"] = df["inst_mpg_uk"].rolling(15, min_periods=5).median()
    df["co2_kg"] = df["fuel_l"] * 2.31
    accel = df["speed_kmh"].diff().fillna(0)
    thr_diff = df["throttle_pct"].diff().abs().fillna(0)
    df["driver_score"] = (100 - (np.abs(accel)/2 + thr_diff/3)).clip(0, 100)
    return df

def simulate_days(days=2):
    start = datetime.now().replace(second=0, microsecond=0)
    # use datetime.timedelta, no need for to_pydatetime()
    start = (start - timedelta(days=days)).replace(hour=7, minute=0)
    frames = []
    cur = start
    for _ in range(days):
        frames.append(build_day(cur))
        cur = (cur + timedelta(days=1)).replace(hour=7, minute=0)
    return pd.concat(frames, ignore_index=True)

if __name__ == "__main__":
    Path("data").mkdir(parents=True, exist_ok=True)
    df = simulate_days(days=3)
    out = Path("data/car_performance_v3.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {out} with {len(df)} rows, columns: {list(df.columns)}")
