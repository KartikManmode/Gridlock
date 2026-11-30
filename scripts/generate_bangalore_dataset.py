import csv
import math
import os
import random

BANGALORE_ZONES = [
    {
        "id": 1,
        "geohash": "qp02zt",
        "junction_name": "Silk Board Chokepoint",
        "latitude": 12.9177,
        "longitude": 77.6238,
        "capacity": 3500,
        "tier": "Core City",
        "road_type": "National Highway",
        "lanes": 4,
        "large_vehicles": "Allowed",
        "landmark": "Central Silk Board Junction",
        "morning_peak": 9.2,
        "evening_peak": 18.5,
        "base_scale": 1.25,
    },
    {
        "id": 2,
        "geohash": "qp02z1",
        "junction_name": "MG Road Junction",
        "latitude": 12.9756,
        "longitude": 77.6066,
        "capacity": 2200,
        "tier": "Core City",
        "road_type": "Arterial Boulevard",
        "lanes": 3,
        "large_vehicles": "Restricted",
        "landmark": "Trinity Metro Station",
        "morning_peak": 10.0,
        "evening_peak": 19.2,
        "base_scale": 1.05,
    },
    {
        "id": 3,
        "geohash": "qp08bj",
        "junction_name": "Indiranagar 100ft Rd",
        "latitude": 12.9784,
        "longitude": 77.6408,
        "capacity": 1800,
        "tier": "Mid-Ring",
        "road_type": "Commercial Corridor",
        "lanes": 2,
        "large_vehicles": "Not Allowed",
        "landmark": "12th Main Junction",
        "morning_peak": 9.5,
        "evening_peak": 19.8,
        "base_scale": 0.95,
    },
    {
        "id": 4,
        "geohash": "qp08gt",
        "junction_name": "Hebbal Flyover",
        "latitude": 13.0358,
        "longitude": 77.5970,
        "capacity": 3200,
        "tier": "Mid-Ring",
        "road_type": "Elevated Expressway",
        "lanes": 4,
        "large_vehicles": "Allowed",
        "landmark": "KIA Airport Corridor",
        "morning_peak": 8.8,
        "evening_peak": 18.0,
        "base_scale": 1.15,
    },
    {
        "id": 5,
        "geohash": "qp02zm",
        "junction_name": "Koramangala Sony World",
        "latitude": 12.9345,
        "longitude": 77.6266,
        "capacity": 2000,
        "tier": "Core City",
        "road_type": "Major Arterial",
        "lanes": 2,
        "large_vehicles": "Not Allowed",
        "landmark": "80 Feet Road Hub",
        "morning_peak": 9.6,
        "evening_peak": 19.0,
        "base_scale": 1.12,
    },
    {
        "id": 6,
        "geohash": "qp08fz",
        "junction_name": "Whitefield ITPL Hub",
        "latitude": 12.9855,
        "longitude": 77.7366,
        "capacity": 2800,
        "tier": "Periphery",
        "road_type": "IT Artery",
        "lanes": 3,
        "large_vehicles": "Allowed",
        "landmark": "ITPL Main Gate",
        "morning_peak": 9.0,
        "evening_peak": 17.8,
        "base_scale": 1.10,
    },
    {
        "id": 7,
        "geohash": "qp02zp",
        "junction_name": "BTM Layout 2nd Stage",
        "latitude": 12.9166,
        "longitude": 77.6101,
        "capacity": 1600,
        "tier": "Core City",
        "road_type": "Collector Arterial",
        "lanes": 2,
        "large_vehicles": "Not Allowed",
        "landmark": "Udupi Garden Signal",
        "morning_peak": 9.4,
        "evening_peak": 18.8,
        "base_scale": 0.88,
    },
    {
        "id": 8,
        "geohash": "qp08by",
        "junction_name": "Marathahalli Bridge",
        "latitude": 12.9592,
        "longitude": 77.6974,
        "capacity": 2500,
        "tier": "Mid-Ring",
        "road_type": "Outer Ring Road",
        "lanes": 3,
        "large_vehicles": "Allowed",
        "landmark": "HAL Old Airport Junction",
        "morning_peak": 9.1,
        "evening_peak": 18.3,
        "base_scale": 1.18,
    },
    {
        "id": 9,
        "geohash": "qp02ys",
        "junction_name": "Jayanagar 4th Block",
        "latitude": 12.9299,
        "longitude": 77.5824,
        "capacity": 1500,
        "tier": "Core City",
        "road_type": "Shopping District",
        "lanes": 2,
        "large_vehicles": "Not Allowed",
        "landmark": "Jayanagar BDA Complex",
        "morning_peak": 10.5,
        "evening_peak": 19.5,
        "base_scale": 0.78,
    },
    {
        "id": 10,
        "geohash": "qp08gh",
        "junction_name": "Yeshwantpur Circle",
        "latitude": 13.0250,
        "longitude": 77.5540,
        "capacity": 2400,
        "tier": "Mid-Ring",
        "road_type": "Transit Multi-modal",
        "lanes": 3,
        "large_vehicles": "Allowed",
        "landmark": "Yeshwantpur Railway Station",
        "morning_peak": 8.9,
        "evening_peak": 18.2,
        "base_scale": 0.98,
    },
    {
        "id": 11,
        "geohash": "qp08c1",
        "junction_name": "Bellandur Ecospace",
        "latitude": 12.9279,
        "longitude": 77.6762,
        "capacity": 3100,
        "tier": "Mid-Ring",
        "road_type": "Tech Corridor Expressway",
        "lanes": 4,
        "large_vehicles": "Allowed",
        "landmark": "Ecospace Business Park",
        "morning_peak": 9.0,
        "evening_peak": 18.4,
        "base_scale": 1.28,
    },
    {
        "id": 12,
        "geohash": "qp08dk",
        "junction_name": "KR Puram Tin Factory",
        "latitude": 12.9968,
        "longitude": 77.6695,
        "capacity": 3000,
        "tier": "Mid-Ring",
        "road_type": "Interstate Highway",
        "lanes": 4,
        "large_vehicles": "Allowed",
        "landmark": "Hanging Cable Bridge",
        "morning_peak": 8.7,
        "evening_peak": 18.6,
        "base_scale": 1.22,
    },
    {
        "id": 13,
        "geohash": "qp02ec",
        "junction_name": "Electronic City Toll",
        "latitude": 12.8452,
        "longitude": 77.6602,
        "capacity": 2900,
        "tier": "Periphery",
        "road_type": "Elevated Tollway",
        "lanes": 3,
        "large_vehicles": "Allowed",
        "landmark": "Phase 1 Infosys Gate",
        "morning_peak": 8.6,
        "evening_peak": 17.5,
        "base_scale": 1.14,
    },
    {
        "id": 14,
        "geohash": "qp02mj",
        "junction_name": "Majestic Central Hub",
        "latitude": 12.9767,
        "longitude": 77.5713,
        "capacity": 2700,
        "tier": "Core City",
        "road_type": "Central Transit Interchange",
        "lanes": 3,
        "large_vehicles": "Allowed",
        "landmark": "KSRTC Kempegowda Terminal",
        "morning_peak": 9.3,
        "evening_peak": 18.7,
        "base_scale": 1.10,
    },
    {
        "id": 15,
        "geohash": "qp08mk",
        "junction_name": "Mekhri Circle",
        "latitude": 13.0127,
        "longitude": 77.5830,
        "capacity": 2300,
        "tier": "Core City",
        "road_type": "VIP Corridor Underpass",
        "lanes": 3,
        "large_vehicles": "Restricted",
        "landmark": "Palace Grounds Gate",
        "morning_peak": 9.2,
        "evening_peak": 18.4,
        "base_scale": 0.94,
    },
    {
        "id": 16,
        "geohash": "qp02hs",
        "junction_name": "HSR Agara Junction",
        "latitude": 12.9221,
        "longitude": 77.6435,
        "capacity": 2100,
        "tier": "Mid-Ring",
        "road_type": "ORR Connector",
        "lanes": 3,
        "large_vehicles": "Allowed",
        "landmark": "Agara Lake Flyover",
        "morning_peak": 9.1,
        "evening_peak": 18.5,
        "base_scale": 1.08,
    },
    {
        "id": 17,
        "geohash": "qp08dm",
        "junction_name": "Domlur Flyover",
        "latitude": 12.9610,
        "longitude": 77.6387,
        "capacity": 1900,
        "tier": "Core City",
        "road_type": "Intermediate Ring Road",
        "lanes": 2,
        "large_vehicles": "Not Allowed",
        "landmark": "Embassy GolfLinks Access",
        "morning_peak": 9.4,
        "evening_peak": 18.9,
        "base_scale": 0.98,
    },
    {
        "id": 18,
        "geohash": "qp02sj",
        "junction_name": "Sarjapur Iblur Signal",
        "latitude": 12.9196,
        "longitude": 77.6612,
        "capacity": 2600,
        "tier": "Mid-Ring",
        "road_type": "Outer Ring Confluence",
        "lanes": 3,
        "large_vehicles": "Allowed",
        "landmark": "Iblur Army Camp Junction",
        "morning_peak": 9.1,
        "evening_peak": 18.7,
        "base_scale": 1.20,
    },
    {
        "id": 19,
        "geohash": "qp02bg",
        "junction_name": "Bannerghatta Meenakshi",
        "latitude": 12.8772,
        "longitude": 77.5955,
        "capacity": 1800,
        "tier": "Periphery",
        "road_type": "Suburban Highway",
        "lanes": 2,
        "large_vehicles": "Allowed",
        "landmark": "Meenakshi Mall Cross",
        "morning_peak": 9.0,
        "evening_peak": 18.3,
        "base_scale": 0.86,
    },
    {
        "id": 20,
        "geohash": "qp08py",
        "junction_name": "Peenya Industrial Hub",
        "latitude": 13.0285,
        "longitude": 77.5197,
        "capacity": 2500,
        "tier": "Periphery",
        "road_type": "Heavy Industrial Arterial",
        "lanes": 3,
        "large_vehicles": "Allowed",
        "landmark": "Peenya 1st Stage Circle",
        "morning_peak": 8.5,
        "evening_peak": 17.6,
        "base_scale": 1.02,
    },
    {
        "id": 21,
        "geohash": "qp02vj",
        "junction_name": "Vijayanagar TTMC",
        "latitude": 12.9716,
        "longitude": 77.5407,
        "capacity": 2300,
        "tier": "Core City",
        "road_type": "Transit Multi-modal Artery",
        "lanes": 3,
        "large_vehicles": "Allowed",
        "landmark": "Vijayanagar Metro & Bus Terminal",
        "morning_peak": 9.3,
        "evening_peak": 18.8,
        "base_scale": 1.05,
    },
]

def generate_bangalore_dataset():
    random.seed(42)
    output_dir = os.path.join(os.path.dirname(__file__), "../gridlock_app/data/dataset")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "bangalore_traffic_dataset.csv")

    rows = []
    idx = 0

    # 96 slots per day across 2 days (Day 48: Baseline Anchor, Day 49: Evaluation Target)
    days = [48, 49]

    for day in days:
        for slot in range(96):
            h = slot // 4
            m = (slot % 4) * 15
            time_str = f"{h}:{m}"
            time_float = h + m / 60.0

            # Diurnal temperature cycle in Bangalore (18.5 C night up to 30.5 C afternoon)
            temp_c = 19.0 + 11.0 * math.exp(-((time_float - 14.5) ** 2) / 28.0)
            temp_c += random.uniform(-0.8, 0.8)

            # Weather distribution: Afternoon rains common in Bangalore (15:00 - 18:30)
            if 15.0 <= time_float <= 18.5 and random.random() < 0.65:
                weather = "Rainy"
            elif 5.0 <= time_float <= 7.0 and random.random() < 0.40:
                weather = "Foggy"
            else:
                weather = "Sunny"

            for zone in BANGALORE_ZONES:
                m_peak = zone["morning_peak"]
                e_peak = zone["evening_peak"]
                scale = zone["base_scale"]

                # Double-Gaussian rush hour peaks
                morning_wave = math.exp(-((time_float - m_peak) ** 2) / 3.2)
                evening_wave = math.exp(-((time_float - e_peak) ** 2) / 4.0)

                # Base flow during daytime
                midday_flow = 0.18 * math.exp(-((time_float - 13.5) ** 2) / 16.0)

                # Night quiet period
                night_floor = 0.04 if time_float < 5.5 or time_float > 23.0 else 0.12

                raw_demand = night_floor + midday_flow + (0.62 * scale * max(morning_wave, evening_wave * 1.08))

                # Day 49 slightly higher volume (+3%) reflecting weekday progression
                if day == 49:
                    raw_demand *= 1.03

                # Rain paradox impact:
                if weather == "Rainy":
                    if zone["tier"] == "Core City":
                        raw_demand *= 0.94  # Caution spacing dampening
                    else:
                        raw_demand *= 1.08  # Outer mode-shift car surge

                # Micro stochastic noise
                raw_demand += random.uniform(-0.025, 0.025)
                final_demand = max(0.02, min(0.98, raw_demand))

                rows.append({
                    "Index": idx,
                    "geohash": zone["geohash"],
                    "day": day,
                    "timestamp": time_str,
                    "demand": f"{final_demand:.8f}",
                    "RoadType": zone["road_type"],
                    "NumberofLanes": zone["lanes"],
                    "LargeVehicles": zone["large_vehicles"],
                    "Landmarks": zone["landmark"],
                    "Temperature": f"{temp_c:.2f}",
                    "Weather": weather,
                })
                idx += 1

    fieldnames = [
        "Index",
        "geohash",
        "day",
        "timestamp",
        "demand",
        "RoadType",
        "NumberofLanes",
        "LargeVehicles",
        "Landmarks",
        "Temperature",
        "Weather",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"✓ Generated {len(rows)} records in {output_path}")

if __name__ == "__main__":
    generate_bangalore_dataset()
