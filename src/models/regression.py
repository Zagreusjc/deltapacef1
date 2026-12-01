"""
DeltaPace :: Tyre Degradation Regression
========================================

``TireDegradationModel`` fits a simple scikit-learn linear regression that
answers: *"as this driver's tyres age, how many seconds per lap do they lose?"*

Model (per driver + compound group)::

    FuelCorrectedLapTime = intercept + slope * TyreAge

``slope`` is the **degradation rate** (seconds lost per lap of tyre age). A
slope of +0.05 means each additional lap on that set costs roughly five
hundredths of a second — the rising line fans will see in Phase 4 charts.

Quality controls
----------------
* Only **representative laps** are fitted (green flag, no pit laps, not lap 1,
  within 107 % — see :func:`src.quality.lap_quality_mask`).
* Each fit carries a bootstrap 95 % confidence interval for the slope and a
  **fuel sensitivity band** (``DegradationLow``/``DegradationHigh``): the slope
  re-estimated with the fuel penalty at ``MLSettings.fuel_penalty_low/high``.
  Fuel burn and tyre age are collinear within a stint, so the absolute slope is
  only as good as the fuel assumption; the band makes that visible.
* ``IsReliable`` is True when R^2 >= ``MLSettings.min_r2`` and the slope is
  positive. Rankings and headlines use reliable fits only.

Strategy simulation (2-stop vs 3-stop crossover) lives in
:mod:`src.models.strategy` and consumes this module's output.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import ML_SETTINGS, MLSettings
from src.quality import lap_quality_mask

logger = logging.getLogger(__name__)


class DegradationModelError(ValueError):
    """Raised when input data lacks columns required for regression."""


@dataclass(frozen=True)
class DegradationFit:
    """Regression output for one (Driver, Compound) group."""

    driver: str
    full_name: str | None
    team_name: str | None
    team_color: str | None
    compound: str
    degradation_per_lap: float  # slope — seconds lost per lap of tyre age
    base_pace_seconds: float  # intercept — estimated lap time at TyreAge == 0
    r2_score: float
    sample_count: int
    stint_count: int
    # Defaults keep the dataclass constructible from older call sites.
    slope_ci_low: float = float("nan")  # bootstrap 95 % CI on the slope
    slope_ci_high: float = float("nan")
    slope_fuel_low: float = float("nan")  # slope if fuel penalty = fuel_penalty_low
    slope_fuel_high: float = float("nan")  # slope if fuel penalty = fuel_penalty_high
    max_tyre_age: float = float("nan")  # oldest tyre age observed in the group
    is_reliable: bool = True


DEGRADATION_COLUMNS: list[str] = [
    "Driver",
    "FullName",
    "TeamName",
    "TeamColor",
    "Compound",
    "DegradationPerLap",
    "BasePaceSeconds",
    "R2Score",
    "SampleCount",
    "StintCount",
    "SlopeCILow",
    "SlopeCIHigh",
    "DegradationLow",
    "DegradationHigh",
    "MaxTyreAge",
    "IsReliable",
]


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Closed-form simple-regression slope (NaN when x has no variance)."""
    xc = x - x.mean()
    denom = float((xc**2).sum())
    if denom == 0.0:
        return float("nan")
    return float((xc * (y - y.mean())).sum() / denom)


def bootstrap_slope_ci(
    x: np.ndarray,
    y: np.ndarray,
    *,
    iterations: int,
    seed: int,
    level: float = 95.0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the OLS slope (deterministic for a seed)."""
    n = len(x)
    if n < 3 or iterations < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iterations, n))
    xs, ys = x[idx], y[idx]
    xc = xs - xs.mean(axis=1, keepdims=True)
    yc = ys - ys.mean(axis=1, keepdims=True)
    denom = (xc**2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes = np.where(denom > 0, (xc * yc).sum(axis=1) / denom, np.nan)
    slopes = slopes[~np.isnan(slopes)]
    if len(slopes) < 2:
        return float("nan"), float("nan")
    tail = (100.0 - level) / 2.0
    lo, hi = np.percentile(slopes, [tail, 100.0 - tail])
    return float(lo), float(hi)


class TireDegradationModel:
    """Fit fuel-corrected lap time vs. tyre age, per driver and compound.

    Parameters
    ----------
    settings:
        :class:`~src.config.MLSettings` thresholds (min stint length, etc.).
    """

    TARGET = "FuelCorrectedLapTime"
    FEATURE = "TyreAge"

    def __init__(self, settings: MLSettings = ML_SETTINGS) -> None:
        self.settings = settings
        self._fits: list[DegradationFit] = []

    @property
    def fits(self) -> list[DegradationFit]:
        """All successful fits from the last :meth:`fit` call."""
        return list(self._fits)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self, enriched_laps: pd.DataFrame) -> pd.DataFrame:
        """Run per-(Driver, Compound) regressions and return a summary table.

        Parameters
        ----------
        enriched_laps:
            Feature-engineered laps **with identity columns** attached
            (FullName, TeamName, TeamColor). Typically the output of
            ``IdentityEnricher.enrich_laps``.

        Returns
        -------
        pd.DataFrame
            One row per successful fit with degradation rate, R², and identity
            fields for plotting/reporting.
        """
        self._validate_input(enriched_laps)
        modelling = self._prepare_modelling_frame(enriched_laps)

        if modelling.empty:
            logger.warning("No laps passed quality filters; no models fit.")
            self._fits = []
            return self.to_dataframe()

        self._fits = []
        for (driver, compound), group in modelling.groupby(["Driver", "Compound"], sort=False):
            fit = self._fit_group(driver, compound, group, enriched_laps)
            if fit is not None:
                self._fits.append(fit)

        logger.info("Fit %d degradation model(s) across drivers/compounds.", len(self._fits))
        return self.to_dataframe()

    def to_dataframe(self) -> pd.DataFrame:
        """Convert fitted results to a flat DataFrame (empty if nothing fit)."""
        if not self._fits:
            return pd.DataFrame(columns=DEGRADATION_COLUMNS)

        rows = [
            {
                "Driver": f.driver,
                "FullName": f.full_name,
                "TeamName": f.team_name,
                "TeamColor": f.team_color,
                "Compound": f.compound,
                "DegradationPerLap": f.degradation_per_lap,
                "BasePaceSeconds": f.base_pace_seconds,
                "R2Score": f.r2_score,
                "SampleCount": f.sample_count,
                "StintCount": f.stint_count,
                "SlopeCILow": f.slope_ci_low,
                "SlopeCIHigh": f.slope_ci_high,
                "DegradationLow": f.slope_fuel_low,
                "DegradationHigh": f.slope_fuel_high,
                "MaxTyreAge": f.max_tyre_age,
                "IsReliable": f.is_reliable,
            }
            for f in self._fits
        ]
        return pd.DataFrame(rows).sort_values("DegradationPerLap").reset_index(drop=True)

    def predict_lap_time(
        self,
        driver: str,
        compound: str,
        tyre_age: float | np.ndarray,
    ) -> float | np.ndarray:
        """Predict fuel-corrected lap time for a given tyre age using a prior fit.

        Raises if no matching fit exists.
        """
        match = next(
            (f for f in self._fits if f.driver == driver and f.compound == compound),
            None,
        )
        if match is None:
            raise DegradationModelError(
                f"No fit for driver={driver!r}, compound={compound!r}."
            )
        ages = np.asarray(tyre_age, dtype=float)
        return match.base_pace_seconds + match.degradation_per_lap * ages

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _validate_input(self, df: pd.DataFrame) -> None:
        missing = {self.TARGET, self.FEATURE, "Driver", "Compound"} - set(df.columns)
        if missing:
            raise DegradationModelError(f"Missing required columns: {sorted(missing)}")

    def _prepare_modelling_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter to representative, dry-compound laps suitable for regression."""
        out = df.dropna(subset=[self.TARGET, self.FEATURE, "Driver", "Compound"])

        # Representative laps: reuse the feature layer's flag, or compute it for
        # frames that did not come through FeatureEngineer.
        if "IsRepresentative" in out.columns:
            out = out[out["IsRepresentative"].fillna(False).astype(bool)]
        else:
            out = out[lap_quality_mask(out, self.settings)]

        # Drop wet/intermediate compounds — different physics.
        out = out[~out["Compound"].astype(str).str.upper().isin({"INTERMEDIATE", "WET", "UNKNOWN", "NAN"})]

        # Require meaningful stint length per (Driver, Stint) *after* filtering,
        # so a stint mostly spent under the safety car is not fitted on 2 laps.
        if "Stint" in out.columns:
            sizes = out.groupby(["Driver", "Stint"])["Stint"].transform("size")
            out = out[sizes >= self.settings.min_stint_laps]

        return out.copy()

    def _fit_group(
        self,
        driver: str,
        compound: str,
        group: pd.DataFrame,
        source: pd.DataFrame,  # noqa: ARG002 - kept for API stability
    ) -> DegradationFit | None:
        """Fit one linear model; return None if sample size is too small."""
        if len(group) < self.settings.min_samples_per_group:
            logger.debug(
                "Skipping %s/%s: only %d samples (need %d).",
                driver,
                compound,
                len(group),
                self.settings.min_samples_per_group,
            )
            return None

        x = group[self.FEATURE].to_numpy(dtype=float)
        y = group[self.TARGET].to_numpy(dtype=float)

        model = LinearRegression()
        model.fit(x.reshape(-1, 1), y)
        slope = float(model.coef_[0])
        r2 = float(model.score(x.reshape(-1, 1), y))

        ci_low, ci_high = bootstrap_slope_ci(
            x,
            y,
            iterations=self.settings.bootstrap_iterations,
            seed=self.settings.bootstrap_seed,
        )

        # Fuel sensitivity: re-derive the target with a different fuel penalty.
        fuel_low = fuel_high = float("nan")
        if {"LapTimeSeconds", "FuelMassKg"}.issubset(group.columns):
            raw = group["LapTimeSeconds"].to_numpy(dtype=float)
            fuel = group["FuelMassKg"].to_numpy(dtype=float)
            fuel_low = _ols_slope(x, raw - self.settings.fuel_penalty_low * fuel)
            fuel_high = _ols_slope(x, raw - self.settings.fuel_penalty_high * fuel)

        # Identity columns ride along on every lap row of the group.
        first = group.iloc[0]
        stint_count = int(group["Stint"].nunique()) if "Stint" in group.columns else 1

        def _ident(col: str):
            value = first.get(col)
            return None if value is None or (not isinstance(value, str) and pd.isna(value)) else value

        return DegradationFit(
            driver=driver,
            full_name=_ident("FullName"),
            team_name=_ident("TeamName"),
            team_color=_ident("TeamColor"),
            compound=str(compound),
            degradation_per_lap=slope,
            base_pace_seconds=float(model.intercept_),
            r2_score=r2,
            sample_count=len(group),
            stint_count=stint_count,
            slope_ci_low=ci_low,
            slope_ci_high=ci_high,
            slope_fuel_low=fuel_low,
            slope_fuel_high=fuel_high,
            max_tyre_age=float(np.nanmax(x)),
            is_reliable=bool(r2 >= self.settings.min_r2 and slope > 0),
        )
