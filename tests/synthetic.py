"""Synthetic race builder shaped like ``SessionLoader`` output.

Real FastF1 data cannot be downloaded in CI (and the live-timing host blocks
many networks), so tests use a generated race that reproduces the awkward
parts of real data: a safety-car period, pit in/out laps, a used set of tyres,
a retirement, missing timestamps and a stand-in driver.

``make_race`` returns ``(laps, weather, results)`` exactly as
``SessionLoader.laps / .weather / .results`` would.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TEAMS = {
    "VER": ("Max Verstappen", "Red Bull Racing", "3671C6", 1, 1),
    "PER": ("Sergio Perez", "Red Bull Racing", "3671C6", 2, 2),
    "LEC": ("Charles Leclerc", "Ferrari", "E80020", 3, 5),
    "SAI": ("Carlos Sainz", "Ferrari", "E80020", 4, 4),
    "NOR": ("Lando Norris", "McLaren", "FF8000", 5, 3),
    "PIA": ("Oscar Piastri", "McLaren", "FF8000", 6, None),  # retires
}

# driver -> list of (compound, stint length)
STRATEGIES = {
    "VER": [("MEDIUM", 20), ("HARD", 37)],
    "PER": [("MEDIUM", 22), ("HARD", 35)],
    "LEC": [("SOFT", 14), ("HARD", 22), ("MEDIUM", 21)],
    "SAI": [("MEDIUM", 18), ("HARD", 39)],
    "NOR": [("HARD", 25), ("MEDIUM", 32)],
    "PIA": [("MEDIUM", 20), ("HARD", 14)],  # retires on lap 34
}
DEG = {"SOFT": 0.10, "MEDIUM": 0.06, "HARD": 0.035}
BASE = {"SOFT": 89.2, "MEDIUM": 89.8, "HARD": 90.3}
TEAM_OFFSET = {"Red Bull Racing": 0.0, "Ferrari": 0.35, "McLaren": 0.6}


def make_race(
    *,
    total_laps: int = 57,
    sc_laps: tuple[int, ...] = (),
    true_fuel: float = 0.03,
    noise: float = 0.12,
    seed: int = 7,
    deg: dict[str, float] | None = None,
    with_results: bool = True,
):
    rng = np.random.default_rng(seed)
    deg = deg or DEG
    burn = (110.0 - 1.0) / total_laps
    rows = []
    for drv, plan in STRATEGIES.items():
        name, team, _, _, _ = TEAMS[drv]
        lap = 0
        for stint, (compound, length) in enumerate(plan, start=1):
            used_offset = 3 if (drv == "NOR" and stint == 1) else 0  # used set
            for age in range(1, length + 1):
                lap += 1
                if lap > total_laps or (drv == "PIA" and lap > 34):
                    break
                fuel = max(110.0 - burn * (lap - 1), 1.0)
                tyre_age = age + used_offset
                t = BASE[compound] + TEAM_OFFSET[team] + true_fuel * fuel + deg[compound] * tyre_age
                t += rng.normal(0, noise)
                in_lap = age == length and stint < len(plan)
                out_lap = age == 1 and stint > 1
                accurate = True
                if lap in sc_laps:
                    t += 28.0
                if in_lap or out_lap:
                    t += 6.0 if in_lap else 15.0
                    accurate = False
                rows.append(
                    {
                        "Driver": drv,
                        "Team": team,
                        "LapNumber": float(lap),
                        "LapTimeSeconds": t,
                        "Stint": float(stint),
                        "Compound": compound,
                        "TyreLife": float(tyre_age),
                        "FreshTyre": used_offset == 0,
                        "PitInTime": pd.Timedelta(seconds=lap * 95) if in_lap else pd.NaT,
                        "PitOutTime": pd.Timedelta(seconds=lap * 95 - 20) if out_lap else pd.NaT,
                        "TrackStatus": "4" if lap in sc_laps else "1",
                        "IsAccurate": accurate,
                        "Time": pd.Timedelta(seconds=lap * 95),
                    }
                )
    laps = pd.DataFrame(rows)
    laps["LapTime"] = pd.to_timedelta(laps["LapTimeSeconds"], unit="s")
    # a couple of laps without a timestamp, as in real retirements/deleted laps
    laps.loc[laps.index[5], "Time"] = pd.NaT

    secs = np.arange(0, (total_laps + 2) * 95, 60)
    weather = pd.DataFrame(
        {
            "Time": pd.to_timedelta(secs, unit="s"),
            "AirTemp": 26.0,
            "TrackTemp": 38.0 - np.arange(len(secs)) * 0.04,
            "Humidity": 40.0,
            "Rainfall": False,
        }
    )

    if with_results:
        results = pd.DataFrame(
            [
                {
                    "Driver": d,
                    "FullName": v[0],
                    "DriverNumber": str(i + 1),
                    "TeamName": v[1],
                    "TeamColor": v[2],
                    "GridPosition": float(v[3]),
                    "Position": float(v[4]) if v[4] else 6.0,
                    "Points": 0.0,
                    "Status": "Finished" if d != "PIA" else "Engine",
                }
                for i, (d, v) in enumerate(TEAMS.items())
            ]
        )
    else:
        results = pd.DataFrame(columns=["Driver"])
    return laps, weather, results


class FakeLoader:
    """Stands in for ``SessionLoader`` in pipeline / CLI tests."""

    def __init__(self, race, **make_kwargs):
        self.race = race
        self._kwargs = make_kwargs
        self.laps = self.weather = self.results = None

    def load(self, with_telemetry: bool = False):
        self.laps, self.weather, self.results = make_race(**self._kwargs)
        return self
