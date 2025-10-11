import numpy as np, pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

np.random.seed(7)

def segment(minutes, speed_mu, speed_sd, base_rpm=1800, rpm_per_kmh=20, throttle_mu=18, throttle_sd=7,
            coolant_mu=88, coolant_sd=3, accel_noise=0.35):
    t = np.arange(minutes)
    speed = np.clip(np.random.normal(speed_mu, speed_sd, minutes), 0, None)
    # smoother speed with AR(1)-ish effect
    for i in range(1, minutes):
        speed[i] = max(0, 0.75*speed[i-1] + 0.25*speed[i] + np.random.normal(0, accel_noise))
    rpm = np.clip(base_rpm + speed*rpm_per_kmh + np.random.normal(0, 200, minutes), 700, 6500)
    throttle = np.clip(np.random.normal(throttle_mu, throttle_sd, minutes) + speed*0.12, 0, 100)
    coolant = np.clip(np.random.normal(coolant_mu, coolant_sd, minutes) + (speed>60)*1.2, 70, 112)
    return speed, rpm, throttle, coolant

def build_day(start_time: datetime):
    blocks = []

    # City commute AM (30 mph zone ≈ 48 km/h)
    blocks.append(("city_am", 35, dict(speed_mu=28*1.609, speed_sd=10)))
    # Idle 10 min (coffee)
    blocks.append(("idle", 10, dict(speed_mu=0, speed_sd=0, throttle_mu=5, throttle_sd=2)))
    # Motorway 1 (70 mph ≈ 112 km/h) cruise
    blocks.append(("mway1", 60, dict(speed_mu=112, speed_sd=8, base_rpm=1900, rpm_per_kmh=15, throttle_mu=22)))
    # Services stop 8 min
    blocks.append(("idle", 8, dict(speed_mu=0, speed_sd=0, throttle_mu=4, throttle_sd=2)))
    # Hill section (higher load, hotter coolant)
    blocks.append(("hill", 25, dict(speed_mu=80, speed_sd=12, base_rpm=2100, rpm_per_kmh=18, throttle_mu=28, coolant_mu=92)))
    # Motorway 2 back to city
    blocks.append(("mway2", 45, dict(speed_mu=108, speed_sd=10, base_rpm=1900, rpm_per_kmh=15, throttle_mu=22)))
    # City PM
    blocks.append(("city_pm", 30, dict(speed_mu=32*1.609, speed_sd=9)))

    rows = []
    cur = start_time
    dist_cum = 0.0
    fuel_cum = 0.0

    for name, mins, params in blocks:
        speed, rpm, throttle, coolant = segment(mins, **params)
        # occasional overheating spike (detectable anomaly)
        if name == "hill":
            idx = np.random.randint(low=5, high=min(15, mins))
            coolant[idx:idx+3] = np.minimum(coolant[idx:idx+3] + 10, 112)

        for i in range(mins):
            # integrate distance (km)
            dist_cum += speed[i] / 60.0
            # simple fuel proxy: base + rpm + throttle
            lph = 1.0 + (rpm[i]/1000.0)*0.55 + (throttle[i]/100.0)*1.5
            fuel_cum += lph / 60.0
            rows.append({
                "timestamp": cur,
                "phase": name,
                "speed_kmh": speed[i],
                "rpm": rpm[i],
                "throttle_pct": throttle[i],
                "coolant_c": coolant[i],
                "distance_km_cum": dist_cum,
                "fuel_l_cum": fuel_cum
            })
            cur += timedelta(minutes=1)

    return pd.DataFrame(rows)

def simulate_period(days=2, start=None):
    if start is None:
        start = datetime.now().replace(second=0, microsecond=0) - timedelta(days=days)
        start = start.replace(hour=7, minute=0)
    frames = []
    cur = start
    for d in range(days):
        frames.append(build_day(cur))
        cur = (cur + timedelta(days=1)).replace(hour=7, minute=0)
    df = pd.concat(frames, ignore_index=True)
    # add minor GPS-like jitter for future mapping (optional)
    return df

def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    # deltas
    df["distance_km"] = df["distance_km_cum"].diff().clip(lower=0).fillna(0)
    df["fuel_l"] = df["fuel_l_cum"].diff().clip(lower=0).fillna(0)
    # instant MPG (UK)
    KM_TO_MILES = 0.621371
    L_PER_UK_GAL = 4.54609
    df["inst_mpg_uk"] = (df["distance_km"]*KM_TO_MILES) / (df["fuel_l"]/L_PER_UK_GAL).replace(0, np.nan)
    # rolling efficiency (15-min window)
    df["mpg_uk_roll15"] = df["inst_mpg_uk"].rolling(15, min_periods=5).median()
    # CO2 estimate (kg) ~ 2.31 kg CO2 per litre petrol (approx)
    df["co2_kg"] = df["fuel_l"] * 2.31
    # driver behaviour score: penalise high throttle changes & speed variation
    accel = df["speed_kmh"].diff().fillna(0)
    thr_diff = df["throttle_pct"].diff().abs().fillna(0)
    raw = 100 - (np.abs(accel)/2 + thr_diff/3)
    df["driver_score"] = raw.clip(0, 100)
    return df

if __name__ == "__main__":
    Path("data").mkdir(parents=True, exist_ok=True)
    df = simulate_period(days=3)
    df = add_derived(df)
    out = Path("data/car_performance_v2.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {out} with {len(df)} rows and {df.shape[1]} columns.")
