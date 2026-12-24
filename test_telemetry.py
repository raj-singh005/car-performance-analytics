from unittest import TestCase
import pandas as pd
from telemetry import clean, add_trips

class Telemetry(TestCase):
    def test_time_and_quality(self):
        demo = pd.read_csv("data/car_performance_v2.csv")
        self.assertEqual(len(clean(demo)), 639)
        tiny = demo.head(5).copy()
        tiny["speed_kmh"] = [5,0,0,20,-1]
        tiny.loc[3,"timestamp"]="2025-10-07 07:07:00"
        tiny.loc[0:2,"timestamp"]=["2025-10-07 07:00:00","2025-10-07 07:01:00","2025-10-07 07:02:00"]
        result = clean(pd.concat([tiny.iloc[::-1],tiny.head(1)]))
        self.assertEqual(add_trips(result).trip_id.tolist(), [1,1,1,2])
