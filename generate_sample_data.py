import numpy as np, pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
np.random.seed(42)

def simulate_car_data(n_minutes=240, start=None):
    if start is None:
        start = datetime.now().replace(second=0, microsecond=0) - timedelta(minutes=n_minutes)
    t = [start + timedelta(minutes=i) for i in range(n_minutes)]
    speed = np.abs(np.random.normal(50, 15, n_minutes)); speed[:5] = 0
    rpm = np.clip(np.random.normal(2200, 500, n_minutes) + speed*18, 700, 6000)
    throttle = np.clip(np.random.normal(20, 8, n_minutes) + speed*0.15, 0, 100)
    coolant = np.clip(np.random.normal(88, 3, n_minutes) + (speed>60)*1.5, 70, 112)
    coolant[90:100] += 8
    distance_km = np.cumsum(speed / 60.0)
    lph = 1.2 + (rpm/1000.0)*0.6 + (throttle/100.0)*1.6
    fuel_l = np.cumsum(lph / 60.0)
    return pd.DataFrame({
        "timestamp": t,
        "speed_kmh": speed,
        "rpm": rpm,
        "throttle_pct": throttle,
        "coolant_c": coolant,
        "distance_km_cum": distance_km,
        "fuel_l_cum": fuel_l
    })

if __name__ == "__main__":
    Path("data").mkdir(parents=True, exist_ok=True)
    df = simulate_car_data()
    out = Path("data/car_performance.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {out} with {len(df)} rows and {df.shape[1]} columns.")
