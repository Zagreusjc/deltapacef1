"""
DeltaPace :: Strategy Simulation (2-stop vs 3-stop crossover)
=============================================================

Turns the per-driver degradation fits into a *field-level* tyre model and asks:
**for this race, what is the fastest 1-, 2- and 3-stop strategy, and how much
would a pit stop have to cost before the extra stop stops paying off?**

Model
-----
For compound ``c`` with fuel-corrected base pace ``b_c`` and wear ``d_c`` (s/lap),
a stint of ``L`` laps costs ``L*b_c + d_c * L(L+1)/2`` seconds (tyre age runs
1..L). Fuel burn is identical for every strategy, so it cancels and is ignored.
A strategy's race time is the sum of its stints plus ``stops * pit_loss``.

Search is an exact dynamic programme over (stint number, laps completed,
compounds used) — no sampling — honouring:

* the dry-race rule (at least two different compounds, when >= 2 are available);
* ``min_stint`` laps per stint (``MLSettings.min_stint_laps``);
* a per-compound **maximum stint length equal to the oldest tyre age actually
  observed** in the race, so the simulator never assumes a tyre survives longer
  than anything we saw (no invented tyre-life numbers).

Caveats (stated in the report): linear wear understates the "cliff" at the end
of a tyre's life; traffic, safety cars, undercut/overcut and track evolution are
not modelled; compound pace offsets are estimated from drivers who ran more
than one compound.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.common import compound_letter, reliable_fits
from src.config import ML_SETTINGS, MLSettings

logger = logging.getLogger(__name__)

PARAM_COLUMNS = ["Compound", "BasePaceSeconds", "DegradationPerLap", "MaxStintLaps", "FitCount"]
STRATEGY_COLUMNS = [
    "Stops",
    "Strategy",
    "StintLaps",
    "Compounds",
    "RaceTimeExclPitSeconds",
    "PitTimeSeconds",
    "TotalSeconds",
    "DeltaToBestSeconds",
    "ExtraStopBreakevenPitLoss",
]


@dataclass(frozen=True)
class CompoundParams:
    """Field-level pace/wear for one compound."""

    compound: str
    base_pace_seconds: float
    degradation_per_lap: float
    max_stint_laps: int
    fit_count: int


def estimate_compound_params(
    degradation: pd.DataFrame,
    *,
    enriched: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aggregate reliable driver fits into one (pace, wear, max-stint) row per compound.

    * wear — median reliable slope across drivers on that compound
    * pace — compound *offsets* are taken within-driver (drivers who ran >= 2
      compounds) so a fast driver on mediums is not mistaken for a fast medium;
      absolute level is the median driver level (irrelevant to comparisons)
    * max stint — oldest ``TyreAge`` observed on that compound (representative
      laps when flagged), falling back to the fit's ``MaxTyreAge``
    """
    fits = reliable_fits(degradation)
    if fits is None or fits.empty:
        return pd.DataFrame(columns=PARAM_COLUMNS)

    fits = fits.copy()
    driver_mean = fits.groupby("Driver")["BasePaceSeconds"].transform("mean")
    fits["_offset"] = fits["BasePaceSeconds"] - driver_mean
    multi = fits.groupby("Driver")["Compound"].transform("nunique") >= 2
    offsets = fits[multi].groupby("Compound")["_offset"].mean()
    raw_median = fits.groupby("Compound")["BasePaceSeconds"].median()
    level = float(fits.groupby("Driver")["BasePaceSeconds"].mean().median())

    rows = []
    for compound, g in fits.groupby("Compound"):
        if compound in offsets.index:
            base = level + float(offsets[compound])
        else:  # no multi-compound driver: fall back to the raw field median
            base = float(raw_median[compound])

        max_age = float(g["MaxTyreAge"].max()) if "MaxTyreAge" in g.columns else np.nan
        if enriched is not None and {"Compound", "TyreAge"}.issubset(enriched.columns):
            e = enriched
            if "IsRepresentative" in e.columns:
                e = e[e["IsRepresentative"].fillna(False).astype(bool)]
            ages = e.loc[e["Compound"].astype(str).str.upper() == str(compound).upper(), "TyreAge"]
            if ages.notna().any():
                max_age = float(ages.max())
        rows.append(
            {
                "Compound": str(compound),
                "BasePaceSeconds": base,
                "DegradationPerLap": float(g["DegradationPerLap"].median()),
                "MaxStintLaps": int(max_age) if np.isfinite(max_age) else 0,
                "FitCount": int(len(g)),
            }
        )
    return pd.DataFrame(rows, columns=PARAM_COLUMNS).sort_values("DegradationPerLap").reset_index(drop=True)


def _stint_cost(params: CompoundParams, laps: int) -> float:
    return laps * params.base_pace_seconds + params.degradation_per_lap * laps * (laps + 1) / 2.0


def _best_for_stints(
    compounds: list[CompoundParams],
    race_laps: int,
    n_stints: int,
    min_stint: int,
    require_two: bool,
) -> tuple[float, list[tuple[str, int]]] | None:
    """Exact DP: cheapest tyre time for exactly ``n_stints`` stints."""
    # state: (laps_done, compound_mask) -> (cost, plan)
    states: dict[tuple[int, int], tuple[float, list[tuple[str, int]]]] = {(0, 0): (0.0, [])}
    for stint_idx in range(n_stints):
        remaining_after = n_stints - stint_idx - 1
        nxt: dict[tuple[int, int], tuple[float, list[tuple[str, int]]]] = {}
        for (done, mask), (cost, plan) in states.items():
            for ci, comp in enumerate(compounds):
                hi = min(comp.max_stint_laps, race_laps - done - remaining_after * min_stint)
                for length in range(min_stint, hi + 1):
                    key = (done + length, mask | (1 << ci))
                    new_cost = cost + _stint_cost(comp, length)
                    if key not in nxt or new_cost < nxt[key][0]:
                        nxt[key] = (new_cost, plan + [(comp.compound, length)])
        states = nxt
        if not states:
            return None

    best = None
    for (done, mask), (cost, plan) in states.items():
        if done != race_laps:
            continue
        if require_two and bin(mask).count("1") < 2:
            continue
        if best is None or cost < best[0]:
            best = (cost, plan)
    return best


def simulate_strategies(
    compound_params: pd.DataFrame,
    race_laps: int,
    *,
    settings: MLSettings = ML_SETTINGS,
    pit_loss_seconds: float | None = None,
    max_stops: int = 3,
) -> pd.DataFrame:
    """Best strategy for each stop count (0..``max_stops``) plus crossover pit loss.

    ``ExtraStopBreakevenPitLoss`` on the row for ``n`` stops is the pit-stop cost
    (seconds) at which the best ``n+1``-stop strategy exactly ties it — i.e. the
    *crossover*: a stop cheaper than this makes the extra stop worthwhile.
    A value <= 0 means the extra stop never helps on this model.
    """
    if compound_params is None or compound_params.empty or race_laps <= 0:
        return pd.DataFrame(columns=STRATEGY_COLUMNS)

    pit_loss = settings.pit_stop_loss_seconds if pit_loss_seconds is None else pit_loss_seconds
    compounds = [
        CompoundParams(
            r.Compound,
            float(r.BasePaceSeconds),
            float(r.DegradationPerLap),
            int(r.MaxStintLaps),
            int(r.FitCount),
        )
        for r in compound_params.itertuples()
        if int(r.MaxStintLaps) >= settings.min_stint_laps
    ]
    eligible = [c for c in compounds if c.fit_count >= settings.min_compound_fits]
    if len(eligible) >= 2:
        compounds = eligible
    if not compounds:
        return pd.DataFrame(columns=STRATEGY_COLUMNS)
    require_two = len(compounds) >= 2

    rows: list[dict] = []
    for stops in range(0, max_stops + 1):
        best = _best_for_stints(compounds, race_laps, stops + 1, settings.min_stint_laps, require_two)
        if best is None:
            continue
        tyre_time, plan = best
        rows.append(
            {
                "Stops": stops,
                "Strategy": " -> ".join(f"{compound_letter(c)} {n}" for c, n in plan),
                "StintLaps": [n for _, n in plan],
                "Compounds": [c for c, _ in plan],
                "RaceTimeExclPitSeconds": tyre_time,
                "PitTimeSeconds": stops * pit_loss,
                "TotalSeconds": tyre_time + stops * pit_loss,
            }
        )
    if not rows:
        return pd.DataFrame(columns=STRATEGY_COLUMNS)

    out = pd.DataFrame(rows)
    out["DeltaToBestSeconds"] = out["TotalSeconds"] - out["TotalSeconds"].min()
    excl = out["RaceTimeExclPitSeconds"].to_numpy()
    stops_col = out["Stops"].to_numpy()
    breakeven = np.full(len(out), np.nan)
    for i in range(len(out) - 1):
        gap = stops_col[i + 1] - stops_col[i]
        breakeven[i] = (excl[i] - excl[i + 1]) / gap if gap else np.nan
    out["ExtraStopBreakevenPitLoss"] = breakeven
    return out[STRATEGY_COLUMNS].reset_index(drop=True)
