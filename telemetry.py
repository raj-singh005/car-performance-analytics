import pandas as pd
import numpy as np

def clean(df):
    required = {"speed_kmh","rpm","coolant_c","fuel_l_cum","distance_km_cum","throttle_pct"}
    missing = required.union({"timestamp"})-set(df.columns)
    if missing:
        raise ValueError("Missing fields: "+", ".join(sorted(missing)))
    result = df.copy()
    result["timestamp"] = pd.to_datetime(result.timestamp, utc=True, errors="coerce").dt.tz_localize(None)
    for name in sorted(required):
        result[name] = pd.to_numeric(result[name],errors="coerce")
    result = result.replace([np.inf,-np.inf],np.nan).dropna(subset=sorted(required)+["timestamp"])
    result = result.loc[(result.speed_kmh>=0)&(result.rpm>=0)&result.throttle_pct.between(0,100)]
    result = result.sort_values("timestamp", kind="stable").drop_duplicates("timestamp",keep="last")
    if result.empty:
        raise ValueError("No usable telemetry")
    return result.reset_index(drop=True)

def add_trips(frame):
    d = frame.copy()
    idle_since = None
    current = 1
    trips = []
    for t, speed in zip(d.timestamp,d.speed_kmh):
        if speed < 1e-6:
            if idle_since is None:
                idle_since = t
        else:
            if idle_since is not None and t-idle_since >= pd.Timedelta(minutes=5):
                current += 1
            idle_since = None
        trips.append(current)
    d["trip_id"] = trips
    return d
