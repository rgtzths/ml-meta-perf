"""The study's hyperparameters, read from ``config/study.json``.

**Every tuned value lives in that one file**, and nowhere in the code: the search settings all
three equations share, the rule that chooses an equation's length, the opaque regressors'
sizes, and the grid the configuration sweep explores. The dataclasses below are its schema and
carry no defaults for anything that was tuned, so a value can only come from the file (or from
a command-line override of it) and cannot drift between a constant and a chapter.

The file holds **hyperparameters only**. Which features an equation may use is not one: E1
searches every dataset feature, E2 every model feature, E3 both, and the search decides what
each equation keeps. Restricting the pool would be a second, hidden search over feature
subsets.

`ml-meta-perf-search` (`ml_meta_perf.sweep`) proposes a replacement file; adopting it is a
reviewed change to ``config/study.json`` rather than something a run does to itself.

Study chapter: [3. Term generation and selection][study-chapter] -- the rationale, in prose.

[study-chapter]: https://github.com/mariolpantunes/ml-meta-perf/blob/main/assets/docs/03-term-selection.md
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from ml_meta_perf.data import Schema

#: The configuration file, relative to the repository root. Resolved like the corpus
#: (`data.DEFAULT_PATH`): the source checkout this module runs from, else the working directory.
CONFIG_RELATIVE_PATH = Path("config") / "study.json"


def _default_config_path() -> Path:
    checkout = Path(__file__).resolve().parents[2] / CONFIG_RELATIVE_PATH
    working = Path.cwd() / CONFIG_RELATIVE_PATH
    return next((path for path in (checkout, working) if path.is_file()), checkout)


DEFAULT_CONFIG_PATH = _default_config_path()


@dataclass(frozen=True)
class Configuration:
    """The search hyperparameters, **shared by E1, E2 and E3**.

    One configuration for all three equations is what makes the gaps between them evidence
    about the meta-data rather than about three tuning runs.
    """

    #: The largest standard score a term may reach before it is rejected as a spike.
    max_abs_zscore: float
    #: The ridge penalty on standardised terms.
    penalty: float
    #: Terms surviving the correlation screen into the beam.
    pool_size: int
    #: The search horizon: the longest equation the search explores and the range every curve
    #: covers. **Not the published length** -- `selection.plateau_knee` derives that.
    max_terms: int
    #: Beam width. Eight times wider converges to the fourth decimal, so this is a cost
    #: control rather than a tuned knob.
    beam_width: int
    #: Raw features per term: 2 allows products and ratios of two features, 3 adds
    #: ratio-of-sums ``(a + b) / c``.
    max_arity: int


@dataclass(frozen=True)
class SelectionConfig:
    """How an equation's length is chosen from its cross-validated curve.

    See `selection.plateau_knee`: the curve is the worst R2 over the four protocols, smoothed
    by a running median of ``smoothing`` lengths; the length is the first knee of its Pareto
    front after which the smoothed curve gains at most ``delta`` over the next ``window``
    lengths.
    """

    delta: float
    window: int
    smoothing: int
    #: The capability bound's grammar: E3-MAX is fitted at this arity under the same
    #: configuration and takes the raw maximum of its curve.
    capability_arity: int


@dataclass(frozen=True)
class OpaqueConfig:
    """The opaque regressors the equation is compared against (`ml_meta_perf.opaque`).

    Chosen on a grid scored under all four protocols: tuning on the held-out protocols can only
    favour the opaque side, which is the conservative direction for this study's claim.
    """

    forest_trees: int
    #: Share of the features considered at each split.
    forest_max_features: float
    boosting_stages: int
    boosting_learning_rate: float
    boosting_max_depth: int


@dataclass(frozen=True)
class BoostingTuningConfig:
    """The grid the tuned GradientBoosting baseline searches inside every training fold
    (`ml_meta_perf.flexfl_baselines`), each list strictly increasing."""

    n_estimators: tuple[int, ...]
    learning_rate: tuple[float, ...]
    max_depth: tuple[int, ...]
    #: ``extrapolate_workers``' inner fold trains on the training runs with at most this many
    #: workers and validates on the training runs with more.
    worker_cut: float

    def __post_init__(self) -> None:
        for name in ("n_estimators", "learning_rate", "max_depth"):
            values = getattr(self, name)
            counts = name != "learning_rate"
            if counts and any(isinstance(value, bool) or not isinstance(value, int) for value in values):
                raise ValueError(f"{name} must hold whole numbers, got {values}")
            if not values or any(value <= 0 for value in values):
                raise ValueError(f"{name} needs at least one positive value, got {values}")
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"{name} must be finite, got {values}")
            if any(later <= earlier for earlier, later in itertools.pairwise(values)):
                raise ValueError(f"{name} must be strictly increasing, got {values}")
        if not math.isfinite(self.worker_cut):
            raise ValueError(f"worker_cut must be finite, got {self.worker_cut}")


@dataclass(frozen=True)
class SweepConfig:
    """The grid `ml_meta_perf.sweep` explores, and how it chooses among close candidates."""

    zscores: tuple[float, ...]
    penalties: tuple[float, ...]
    arities: tuple[int, ...]
    #: Only configurations whose chosen equation has at most this many terms are proposed:
    #: the study's readability limit, stated rather than implied.
    readable_terms: int
    #: Among those, candidates whose smoothed floor is within this of the best are treated as
    #: indistinguishable on R2, and the one with the best doubly-held-out ranking average
    #: precision is proposed.
    band: float


@dataclass(frozen=True)
class EffectsConfig:
    decile_margin: dict[str, float]
    min_direction: float
    min_frequency: float

    def margin_for(self, slug: str) -> float:
        try:
            return self.decile_margin[slug]
        except KeyError:
            configured = ", ".join(self.decile_margin)
            raise KeyError(f"{slug!r} is not configured; configured slugs: {configured}") from None


MET = "met"
QUALIFIED = "qualified"
NOT_TESTED = "not tested"


@dataclass(frozen=True)
class PracticesConfig:
    min_pairs: int
    min_datasets: int
    min_stable_terms: int
    async_time_diff: float
    async_epoch_diff: float
    async_bytes_diff: float
    workers_elasticity_gap: float
    non_iid_epoch_diff: float
    non_iid_mcc_diff: float
    non_iid_mape_diff: float
    size_rho: float
    size_collinear_rho: float
    size_share_gap: float
    size_max_outcome: str

    def __post_init__(self) -> None:
        if self.min_pairs < 2:
            raise ValueError(f"min_pairs must be at least 2, got {self.min_pairs}")
        for name in ("size_rho", "size_collinear_rho", "size_share_gap"):
            value = getattr(self, name)
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must lie in (0, 1], got {value}")
        if self.min_datasets < 3:
            raise ValueError(f"min_datasets must be at least 3, got {self.min_datasets}")
        if self.min_stable_terms < 1:
            raise ValueError(f"min_stable_terms must be at least 1, got {self.min_stable_terms}")
        for name in ("async_time_diff", "non_iid_mcc_diff"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value <= 0.0):
                raise ValueError(f"{name} must be finite and at most 0, got {value}")
        for name in (
            "async_epoch_diff",
            "async_bytes_diff",
            "workers_elasticity_gap",
            "non_iid_epoch_diff",
            "non_iid_mape_diff",
        ):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and at least 0, got {value}")
        if self.size_max_outcome not in (MET, QUALIFIED):
            raise ValueError(f"size_max_outcome must be 'met' or 'qualified', got {self.size_max_outcome!r}")


def margin_key(schema: Schema) -> str:
    if schema.target_column == "performance":
        return schema.slug
    return f"{schema.target_column}-log1p" if schema.log_target else schema.target_column


@dataclass(frozen=True)
class StudyConfig:
    """The whole of ``config/study.json``."""

    search: Configuration
    selection: SelectionConfig
    opaque: OpaqueConfig
    sweep: SweepConfig
    effects: EffectsConfig
    flexfl_practices: PracticesConfig
    boosting_tuning: BoostingTuningConfig


def parse_config(payload: dict[str, Any]) -> StudyConfig:
    """Build the typed configuration from the file's JSON object; unknown keys are an error."""
    sweep = payload["sweep"]
    tuning = payload["boosting_tuning"]
    return StudyConfig(
        search=Configuration(**payload["search"]),
        selection=SelectionConfig(**payload["selection"]),
        opaque=OpaqueConfig(**payload["opaque"]),
        effects=EffectsConfig(**payload["effects"]),
        flexfl_practices=PracticesConfig(**payload["flexfl_practices"]),
        sweep=SweepConfig(
            zscores=tuple(float(value) for value in sweep["zscores"]),
            penalties=tuple(float(value) for value in sweep["penalties"]),
            arities=tuple(int(value) for value in sweep["arities"]),
            readable_terms=int(sweep["readable_terms"]),
            band=float(sweep["band"]),
        ),
        boosting_tuning=BoostingTuningConfig(
            n_estimators=tuple(tuning["n_estimators"]),
            learning_rate=tuple(float(value) for value in tuning["learning_rate"]),
            max_depth=tuple(tuning["max_depth"]),
            worker_cut=float(tuning["worker_cut"]),
        ),
    )


@cache
def load_config(path: str | Path | None = None) -> StudyConfig:
    """Read and validate ``config/study.json`` (or ``path``). Cached: the file is read once."""
    resolved = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not resolved.is_file():
        raise FileNotFoundError(f"study configuration not found: {resolved} (pass --config)")
    return parse_config(json.loads(resolved.read_text(encoding="utf-8")))


def default_configuration() -> Configuration:
    """The shared search configuration from the study file -- what a bare run fits under."""
    return load_config().search
