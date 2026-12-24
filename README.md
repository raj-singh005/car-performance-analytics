# Trip analytics from simulated vehicle telemetry

How much fuel does a trip use when the input is a stream of cumulative meter readings? This app turns 639 simulated readings into trip summaries, plots and threshold flags.

```mermaid
flowchart LR
    A[Simulated CSV] --> B[Validate and sort]
    B --> C[Meter differences]
    C --> D[Trip boundaries]
    D --> E[Streamlit]
```

## Reproduce

Use Python 3.11 or 3.12 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
streamlit run app.py
```

The default is data/car_performance_v2.csv. Upload a single vehicle at a time. The input needs timestamp, speed_kmh, rpm, throttle_pct, coolant_c, distance_km_cum and fuel_l_cum. Naive timestamps are interpreted as UTC. Invalid readings are excluded and the last valid row wins for repeated timestamps.

## How the calculation works

The app treats negative changes in cumulative counters as resets. It converts litres to UK gallons and divides total miles by total gallons per trip. Zero fuel yields an undefined ratio. The trip boundary occurs when movement resumes after five or more minutes stationary, assuming continuous sampling.

The default file yields one trip. The unit test supplies a second scenario where a stationary interval creates two trips. Coolant and speed flags are simple rules on synthetic data, not vehicle diagnostics.

![Vehicle speed over time](example.png)
