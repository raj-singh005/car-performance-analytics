import streamlit as st, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ==== UK helpers =====
KM_TO_MILES = 0.621371
KMH_TO_MPH = 0.621371
L_PER_UK_GAL = 4.54609

def to_uk(df):
    d = df.copy()
    if "distance_km_cum" in d:
        d["distance_miles_cum"] = d["distance_km_cum"] * KM_TO_MILES
        d["distance_miles"] = d["distance_km"] * KM_TO_MILES if "distance_km" in d else np.nan
    if "speed_kmh" in d:
        d["speed_mph"] = d["speed_kmh"] * KMH_TO_MPH
    if "fuel_l_cum" in d:
        d["fuel_uk_gal_cum"] = d["fuel_l_cum"] / L_PER_UK_GAL
        d["fuel_uk_gal"] = d["fuel_l"] / L_PER_UK_GAL if "fuel_l" in d else np.nan
    if "inst_mpg_uk" not in d and "distance_km" in d and "fuel_l" in d:
        d["inst_mpg_uk"] = (d["distance_km"]*KM_TO_MILES) / (d["fuel_l"]/L_PER_UK_GAL).replace(0, np.nan)
    return d

# ==== Data loading ====
# ==== Data loading ====
st.set_page_config(
    page_title="Car Telemetry Analytics Dashboard",
    layout="wide",
    page_icon="🚗"
)

st.title("🚗 Car Telemetry Analytics Dashboard")

st.markdown("""
### Explore, Analyse, and Detect Anomalies in Vehicle Performance Data  

This project simulates realistic UK driving conditions — **city**, **motorway**, and **hill climbs** —  
to analyse key performance signals such as **speed**, **RPM**, **throttle**, **coolant temperature**,  
**fuel efficiency**, and **CO₂ output**.

Readings are sorted by UTC time. Trips split when movement resumes after five idle minutes.
Flags use speed changes and coolant thresholds.
""")

from telemetry import clean, add_trips
uploaded = st.file_uploader("Upload CSV", type=["csv"])
try:
    raw = pd.read_csv(uploaded if uploaded is not None else Path("data/car_performance_v2.csv"))
    df = clean(raw)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
st.caption(f"{len(df)} usable readings · {len(raw)-len(df)} excluded or superseded")
df = df[["timestamp","speed_kmh","rpm","throttle_pct","coolant_c","distance_km_cum","fuel_l_cum"]].copy()

# if v1 data, derive basics
if "distance_km" not in df.columns and "distance_km_cum" in df.columns:
    df["distance_km"] = df["distance_km_cum"].diff().clip(lower=0).fillna(0)
if "fuel_l" not in df.columns and "fuel_l_cum" in df.columns:
    df["fuel_l"] = df["fuel_l_cum"].diff().clip(lower=0).fillna(0)
if "inst_mpg_uk" not in df.columns:
    df["inst_mpg_uk"] = (df["distance_km"]*KM_TO_MILES) / (df["fuel_l"]/L_PER_UK_GAL).replace(0, np.nan)
if "co2_kg" not in df.columns and "fuel_l" in df.columns:
    df["co2_kg"] = df["fuel_l"] * 2.31
if "driver_score" not in df.columns:
    accel = df["speed_kmh"].diff().fillna(0)
    thr_diff = df["throttle_pct"].diff().abs().fillna(0)
    raw = 100 - (np.abs(accel)/2 + thr_diff/3)
    df["driver_score"] = raw.clip(0, 100)

df["mpg_uk_roll15"] = df.set_index("timestamp").inst_mpg_uk.rolling("15min").mean().to_numpy()
# ==== Filters ====
st.sidebar.header("Filters")
min_t, max_t = df["timestamp"].min(), df["timestamp"].max()
dates = st.sidebar.date_input("Date range", [min_t.date(), max_t.date()])
if len(dates) != 2:
    st.stop()
start_date, end_date = dates
mask = df["timestamp"].between(pd.to_datetime(start_date), pd.to_datetime(end_date) + pd.Timedelta(days=1), inclusive='left')
df_f = df.loc[mask].copy()
if df_f.empty:
    st.info("No data for that range."); st.stop()

use_uk = st.sidebar.toggle("Use UK units (mph, miles, UK MPG)", value=True)
df_disp = to_uk(df_f) if use_uk else df_f.copy()

# ==== Trip segmentation (idle ≥5 min splits trips) ====
df_disp = add_trips(df_disp)

# ==== KPIs (window) ====
def kpis(d):
    if "distance_miles_cum" in d:
        dist = d["distance_miles_cum"].iloc[-1] - d["distance_miles_cum"].iloc[0]
    else:
        dist = (d["distance_km_cum"].iloc[-1] - d["distance_km_cum"].iloc[0]) * KM_TO_MILES
    hours = max((d["timestamp"].iloc[-1]-d["timestamp"].iloc[0]).total_seconds()/3600, 1e-9)
    avg_speed = dist / hours
    if "fuel_uk_gal_cum" in d:
        fuel_gal = d["fuel_uk_gal_cum"].iloc[-1] - d["fuel_uk_gal_cum"].iloc[0]
    else:
        fuel_gal = (d["fuel_l_cum"].iloc[-1] - d["fuel_l_cum"].iloc[0]) / L_PER_UK_GAL
    mpg = dist / fuel_gal if fuel_gal > 0 else np.nan
    co2 = d["co2_kg"].sum() if "co2_kg" in d else np.nan
    score = d["driver_score"].mean() if "driver_score" in d else np.nan

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Distance (miles)", f"{dist:,.1f}")
    c2.metric("Avg speed (mph)", f"{avg_speed:,.1f}")
    c3.metric("UK MPG", "—" if not np.isfinite(mpg) else f"{mpg:,.1f}")
    c4.metric("CO₂ (kg)", f"{co2:,.1f}" if np.isfinite(co2) else "—")
    c5, _ = st.columns(2)
    c5.metric("Driver score (0–100)", f"{score:,.0f}" if np.isfinite(score) else "—")

kpis(df_disp)

# ==== Charts ====
st.subheader("Speed (mph) & RPM")
fig, ax = plt.subplots(figsize=(10,4))
ax.plot(df_disp["timestamp"], df_disp["speed_mph"] if "speed_mph" in df_disp else df_disp["speed_kmh"], label="Speed")
ax2 = ax.twinx()
ax2.plot(df_disp["timestamp"], df_disp["rpm"], linestyle="--", alpha=0.6, label="RPM")
ax.set_xlabel("Time"); ax.set_ylabel("mph" if "speed_mph" in df_disp else "km/h"); ax2.set_ylabel("RPM")
st.pyplot(fig, clear_figure=True)

st.subheader("Coolant (°C) with alert")
fig, ax = plt.subplots(figsize=(10,3.5))
ax.plot(df_disp["timestamp"], df_disp["coolant_c"])
ax.axhline(100, color="tab:red", linestyle=":", label="100°C alert")
ax.legend()
st.pyplot(fig, clear_figure=True)

st.subheader("Instant & Rolling UK MPG (15-min median)")
fig, ax = plt.subplots(figsize=(10,3.5))
ax.plot(df_disp["timestamp"], df_disp["inst_mpg_uk"], alpha=0.35, label="Instant MPG (UK)")
if "mpg_uk_roll15" in df_disp:
    ax.plot(df_disp["timestamp"], df_disp["mpg_uk_roll15"], linewidth=2, label="Rolling MPG (15m)")
ax.set_ylabel("UK MPG"); ax.legend()
st.pyplot(fig, clear_figure=True)

# ==== Trips table ====
st.subheader("Trips (idle ≥ 5 min separates)")
trip_agg = (df_disp.groupby("trip_id", as_index=False)
            .agg(start=("timestamp","min"),
                 end=("timestamp","max"),
                 miles=("distance_miles","sum") if "distance_miles" in df_disp else ("distance_km","sum"),
                 fuel_gal=("fuel_uk_gal","sum") if "fuel_uk_gal" in df_disp else ("fuel_l","sum"),
                 
                 avg_speed=("speed_mph","mean") if "speed_mph" in df_disp else ("speed_kmh","mean"),
                 driver_score=("driver_score","mean")))
factor = 1 if "distance_miles" in df_disp else KM_TO_MILES * L_PER_UK_GAL
trip_agg["mpg_uk"] = trip_agg.miles * factor / trip_agg.fuel_gal.replace(0, np.nan)
# fix labels if metric
if "distance_miles" not in df_disp:
    trip_agg = trip_agg.rename(columns={"miles":"km", "fuel_gal":"fuel_l", "avg_speed":"avg_speed_kmh"})
st.dataframe(trip_agg, width="stretch")

# ==== Anomalies ====
st.subheader("Anomalies")
coolant_high = df_disp[df_disp["coolant_c"] > 100]
speed_col = "speed_mph" if "speed_mph" in df_disp else "speed_kmh"
jump = 40 if speed_col=="speed_mph" else 64
speed_jumps = df_disp[df_disp[speed_col].diff().abs() > jump]
notes = []
if not coolant_high.empty: notes.append(f"Coolant >100°C: {coolant_high.shape[0]} mins")
if not speed_jumps.empty: notes.append(f"Speed jumps >{jump} {('mph' if speed_col=='speed_mph' else 'km/h')}: {speed_jumps.shape[0]}")
st.write("• " + " | ".join(notes) if notes else "No anomalies detected.")

with st.expander("Preview data"):
    st.dataframe(df_disp.head(200), width="stretch")

st.caption("UK units, realistic trips, rolling MPG, CO₂ estimate, driver score, and trip segmentation.")
