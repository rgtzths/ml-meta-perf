"""Baselines for a FlexFL target, scored beside its E3 equation under the same protocols.

* **E3 (fixed form)**: the published fit's own scores, for the protocols E3 reports. Its terms
  are chosen once, on every row, so its held-out scores are an upper estimate.
* **E3 (form per fold)**: E3's term library, built once from every row's features, with the
  search re-run inside every held-out fold on the training rows' targets only, so no held-out
  outcome influences which terms are used. The length is the published fit's, chosen on every row.
* **mean**: the training fold's mean of the target.
* **GradientBoosting**: scikit-learn's regressor on the E3 fit's features, at the sizes in
  ``config/study.json``'s ``opaque`` block, untuned, with the MCC study's seed.
* **analytic**: ``comm_bytes_total`` only, with no fitted constant. A model-sized message
  carries its pickled size, ``{"type": <task>, "data": <float32 weights>}`` at pickle protocol
  4, as FlexFL's Raw message layer sends it, with ``<task>`` one of FlexFL's small-int ``Task``
  ids; control messages are left out. The master exchanges one message each way per pool
  worker per round. A DecentralizedSync round is one epoch; a CentralizedSync round covers ``min_workers`` of the
  ``pool_batches`` batches in an epoch, so a run needs ``ceil(epochs * pool_batches /
  min_workers)`` rounds; a synchronous run stopped early, below ``epoch_cap``, runs one more
  round before it stops. The asynchronous algorithms exchange one message each way per
  completed task, ``pool_batches`` (Centralized) or ``min_workers`` (Decentralized) tasks per
  epoch, plus the ``min_workers - 1`` tasks still in flight when the run stops. The *oracle*
  row uses the run's own ``n_epochs``, an outcome no other model sees; the *E3* row uses the
  ``n_epochs`` predictions of an E3 fit on the same protocol (fixed form in-sample, form per
  fold held out), on the raw scale, floored at one epoch and capped at the run's ``epoch_cap``.

Every model is scored with `ml_meta_perf.validate.score` on the target's scale (``log1p`` for
a log target). In-sample predictions are bounded only by the schema's bounds, as E3's are.
Held-out predictions of the fitted models are clipped to their training fold's range, as E3's
are; the analytic predictions, which fit nothing, are never clipped.

With ``extrapolation`` the table also scores every model under the extrapolation protocols,
each on its held-out rows only:

* ``extrapolate_workers``: one fold, trained on the runs with at most 34 workers
  (``num_workers``) and tested on the runs with 36 to 56. ``extrapolate_workers_unclipped`` is
  the same fold for the fitted models with their predictions not clipped to the training range,
  only to the target's bounds (``performance``), which the E3 equation applies itself.
* ``loo_distribution``: the three folds that each hold out one of iid, non_iid and dirichlet
  (the ``strategy`` column) and train on the other two, pooled; ``holdout_<strategy>`` scores
  each fold alone. Runs with another strategy are in no fold.

Two lookups are scored under these protocols only, clipped like the fitted models:

* **twin mean (same cell)**, under the distribution protocols: the mean target of the training
  runs of the held-out run's cell, the same ``combo``, ``dataset`` and ``fl_algo``.
* **log-workers line (per dataset, fl_algo, strategy)**, under the worker protocols: a
  least-squares line of the target on ``log(num_workers)``, fitted per ``dataset``, ``fl_algo``
  and ``strategy`` on the training runs.

A held-out run neither lookup can place gets a training mean, counted in the notes.

Protocols E3 does not report itself get *E3 (fixed form)* rows from the published equation, its
terms kept and its weights refit on each training fold. Those terms were chosen with the
held-out rows' targets in view, so these rows are an upper estimate too; *E3 (form per fold)*
is the row whose terms no held-out target chose. A protocol with an empty side, or a corpus
missing a strategy, is skipped with a note.
"""

from __future__ import annotations

import hashlib
import pickle
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.utils.parallel import Parallel, delayed

from ml_meta_perf.config import BoostingTuningConfig, Configuration, OpaqueConfig, SelectionConfig, load_config
from ml_meta_perf.data import (
    DEFAULT_PATH,
    FLEXFL_EPOCH_CAP_COLUMN,
    Schema,
    columns_as_arrays,
    flexfl_schema,
    groups,
    load,
    target,
)
from ml_meta_perf.experiment import FlexFLReport, run_flexfl
from ml_meta_perf.fit import Standardizer, ridge_solve
from ml_meta_perf.model import Equation
from ml_meta_perf.opaque import SEED
from ml_meta_perf.search import search
from ml_meta_perf.stats import median_split_auc, r2_score, spearman
from ml_meta_perf.terms import build_library
from ml_meta_perf.validate import leave_one_group_out, library_rows, score

ANALYTIC_TARGET = "comm_bytes_total"
WORKER_COLUMN = "num_workers"
WORKER_TRAIN_MAX = 34.0
WORKER_TEST_RANGE: tuple[float, float] = (36.0, 56.0)
DISTRIBUTION_COLUMN = "strategy"
DISTRIBUTIONS: tuple[str, ...] = ("iid", "non_iid", "dirichlet")
WORKERS = "extrapolate_workers"
UNCLIPPED = "_unclipped"
POOLED_DISTRIBUTION = "loo_distribution"
HOLDOUT = "holdout_"
WORKER_PROTOCOLS = frozenset({WORKERS, WORKERS + UNCLIPPED})
DISTRIBUTION_PROTOCOLS = frozenset({POOLED_DISTRIBUTION, *(f"{HOLDOUT}{name}" for name in DISTRIBUTIONS)})
EXTRAPOLATION_PROTOCOLS = WORKER_PROTOCOLS | DISTRIBUTION_PROTOCOLS
CELL_COLUMN = "combo"
TWIN_MEAN = "twin mean (same cell)"
WORKER_LINE = "log-workers line (per dataset, fl_algo, strategy)"
ANALYTIC_COLUMNS: tuple[str, ...] = ("min_workers", "pool_batches", "n_epochs")
FLEXFL_PICKLE_PROTOCOL = 4
FL_ALGOS: tuple[str, ...] = ("CentralizedSync", "CentralizedAsync", "DecentralizedSync", "DecentralizedAsync")
IN_SAMPLE = "in_sample"
DEFAULT_SPLITS: dict[str, str] = {"loo_dataset": "dataset", "loo_model": "model"}
ORACLE = "analytic oracle (observed n_epochs)"
TUNED = "GradientBoosting (tuned)"
PREDICTED = "analytic (E3 n_epochs)"
RANKING_COLUMNS: tuple[str, ...] = (
    "spearman",
    "auc",
    "mean_fold_spearman",
    "median_fold_spearman",
    "min_fold_spearman",
    "mean_fold_auc",
    "median_fold_auc",
    "min_fold_auc",
)

FitPredict = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class BaselineComparison:
    """One row per model and protocol: ``target, model, protocol, r2, mae``, the `RANKING_COLUMNS`,
    ``n, corpus_sha256``.

    ``tuning`` is the tuned GradientBoosting's choice in every fold it scored, when it was run."""

    table: pl.DataFrame
    notes: tuple[str, ...]
    tuning: pl.DataFrame | None = None


@dataclass(frozen=True, eq=False)
class Fold:
    """Fit on the ``train`` rows and predict the ``test`` rows; rows in neither are not scored.

    Folds compare and hash by identity, so protocols sharing a fold can share its fit."""

    train: np.ndarray
    test: np.ndarray
    name: str = ""


#: The inner folds a tuned model is chosen on, from the training rows it is given.
Inner = Callable[[np.ndarray], tuple[Fold, ...]]


@dataclass(frozen=True)
class Protocol:
    """Held-out folds scored together, each fold's predictions clipped to its training range when
    ``clip``; ``analytic`` says whether the analytic rows are scored under it. ``inner`` splits a
    fold's training rows the way the protocol splits every row, for the tuned model; without it
    the protocol has no tuned row."""

    folds: tuple[Fold, ...]
    clip: bool = True
    analytic: bool = True
    inner: Inner | None = None

    def __post_init__(self) -> None:
        if not self.folds:
            raise ValueError("a protocol needs at least one fold")
        rows = self.folds[0].test.shape
        seen = np.zeros(rows, dtype=bool)
        for fold in self.folds:
            if fold.train.shape != rows or fold.test.shape != rows:
                raise ValueError("every fold needs one train and one test flag per row")
            if not fold.train.any() or not fold.test.any():
                raise ValueError("every fold needs training and test rows")
            if np.any(fold.train & fold.test):
                raise ValueError("a fold trains on a row it holds out")
            if np.any(seen & fold.test):
                raise ValueError("a row is held out by more than one fold")
            seen |= fold.test

    @property
    def scored(self) -> np.ndarray:
        return np.logical_or.reduce([fold.test for fold in self.folds])


def grouped(labels: np.ndarray, clip: bool = True) -> Protocol:
    """Leave-one-group-out over ``labels``: every row is held out once, by its own group."""
    folds = tuple(Fold(train, test, name) for name, train, test in leave_one_group_out(labels))
    return Protocol(folds, clip, inner=partial(inner_groups, labels))


def inner_groups(labels: np.ndarray, train: np.ndarray) -> tuple[Fold, ...]:
    """Leave-one-group-out over the groups among the ``train`` rows; none when they hold fewer than two."""
    present = np.unique(labels[train])
    if present.size < 2:
        return ()
    return tuple(Fold(train & (labels != name), train & (labels == name), str(name)) for name in present)


def inner_workers(workers: np.ndarray, cut: float, train: np.ndarray) -> tuple[Fold, ...]:
    """One fold training on the ``train`` rows with at most ``cut`` workers and validating on the
    rest; none when either side is empty."""
    low, high = train & (workers <= cut), train & (workers > cut)
    return (Fold(low, high, f"> {cut:g} workers"),) if low.any() and high.any() else ()


def analytic_messages(
    fl_algo: np.ndarray, n_epochs: np.ndarray, epoch_cap: np.ndarray, workers: np.ndarray, pool_batches: np.ndarray
) -> np.ndarray:
    """Model-sized messages the master sends and receives in one run."""
    unknown = sorted(set(fl_algo.tolist()) - set(FL_ALGOS))
    if unknown:
        raise ValueError(f"no message model for fl_algo {unknown}")
    early = (n_epochs < epoch_cap).astype(np.float64)
    centralized_rounds = np.ceil(n_epochs * pool_batches / workers)
    return np.select(
        [
            fl_algo == "CentralizedSync",
            fl_algo == "DecentralizedSync",
            fl_algo == "CentralizedAsync",
            fl_algo == "DecentralizedAsync",
        ],
        [
            2.0 * workers * (centralized_rounds + early),
            2.0 * workers * (n_epochs + early),
            2.0 * n_epochs * pool_batches + 2.0 * (workers - 1.0),
            2.0 * n_epochs * workers + 2.0 * (workers - 1.0),
        ],
    )


def message_bytes(total_parameters: np.ndarray) -> np.ndarray:
    """Bytes of one model-sized FlexFL message: its Raw message layer's pickle of
    ``{"type": <task>, "data": <float32 weights>}``, at the protocol FlexFL's Python 3.12
    workers pickle with. ``<task>`` is FlexFL's ``Task.WORK`` (0) or ``Task.WORK_DONE`` (1),
    which pickle to the same length."""
    sizes, inverse = np.unique(np.asarray(total_parameters, dtype=np.int64), return_inverse=True)
    one = [
        len(pickle.dumps({"type": 0, "data": np.zeros(int(size), np.float32)}, protocol=FLEXFL_PICKLE_PROTOCOL))
        for size in sizes
    ]
    return np.asarray(one, dtype=np.float64)[inverse].reshape(np.shape(total_parameters))


def analytic_comm_bytes(
    fl_algo: np.ndarray,
    n_epochs: np.ndarray,
    epoch_cap: np.ndarray,
    workers: np.ndarray,
    pool_batches: np.ndarray,
    total_parameters: np.ndarray,
) -> np.ndarray:
    """``comm_bytes_total`` predicted from the message count and one message's pickled size."""
    messages = analytic_messages(fl_algo, n_epochs, epoch_cap, workers, pool_batches)
    return message_bytes(total_parameters) * messages


def corpus_digest(path: str | Path) -> str:
    """The first twelve hex digits of the file's SHA-256."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def in_sample(fit_predict: FitPredict, rows: int, bounds: tuple[float, float] | None) -> np.ndarray:
    every = np.ones(rows, dtype=bool)
    predictions = fit_predict(every, every)
    return predictions if bounds is None else np.clip(predictions, *bounds)


def held_out(
    fit_predict: FitPredict,
    truth: np.ndarray,
    protocol: Protocol,
    bounds: tuple[float, float] | None = None,
    fits: dict[Fold, np.ndarray] | None = None,
) -> np.ndarray:
    """Every scored row's prediction from its fold's fit, NaN on the rows the protocol does not score.

    Predictions are clipped to the fold's training range when ``protocol.clip``, else to ``bounds``.
    ``fits`` keeps each fold's unclipped predictions, so a fold already in it is not fitted again;
    pass the same mapping only for the same ``fit_predict``.
    """
    fits = {} if fits is None else fits
    predictions = np.full_like(truth, np.nan)
    for fold in protocol.folds:
        if fold not in fits:
            fits[fold] = fit_predict(fold.train, fold.test)
        held = fits[fold]
        if protocol.clip:
            held = np.clip(held, float(truth[fold.train].min()), float(truth[fold.train].max()))
        elif bounds is not None:
            held = np.clip(held, *bounds)
        predictions[fold.test] = held
    return predictions


def out_of_fold(fit_predict: FitPredict, truth: np.ndarray, labels: np.ndarray, clip: bool = True) -> np.ndarray:
    """Each group's predictions from a fit on the other groups, clipped to that fold's range when ``clip``."""
    return held_out(fit_predict, truth, grouped(labels, clip))


def fold_mean(truth: np.ndarray) -> FitPredict:
    return lambda train, test: np.full(int(test.sum()), float(truth[train].mean()))


def group_codes(*labels: np.ndarray) -> np.ndarray:
    """One integer per row, equal for rows that agree on every label array."""
    codes = np.column_stack([np.unique(np.asarray(values), return_inverse=True)[1] for values in labels])
    return np.unique(codes, axis=0, return_inverse=True)[1].reshape(-1)


def fold_twin_mean(cells: np.ndarray, truth: np.ndarray, fallbacks: list[int]) -> FitPredict:
    """Each test row's mean target over the training rows of its cell (``cells``, from `group_codes`,
    -1 for a row with no cell).

    A test row with no cell, or whose cell has no training row, gets the training rows' mean; each
    fit appends how many did to ``fallbacks``."""
    size = int(cells.max()) + 1

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        known = train & (cells >= 0)
        counts = np.bincount(cells[known], minlength=size)
        sums = np.bincount(cells[known], weights=truth[known], minlength=size)
        held = cells[test]
        found = held >= 0
        found[found] = counts[held[found]] > 0
        predicted = np.full(held.shape, float(truth[train].mean()))
        predicted[found] = sums[held[found]] / counts[held[found]]
        fallbacks.append(int(np.sum(~found)))
        return predicted

    return fit_predict


def fold_worker_line(
    groups_of: np.ndarray, workers: np.ndarray, truth: np.ndarray, fallbacks: list[tuple[int, int]]
) -> FitPredict:
    """Each test row's value on a least-squares line of the target on ``log(workers)``, fitted
    on the training rows of its group (``groups_of``, from `group_codes`, -1 for a row with no group).

    A group with one training worker count predicts its training mean; a row with no group, or whose
    group has no training row, the training rows' mean. Each fit appends both counts of test rows to
    ``fallbacks``. Rows with a nonpositive worker count need ``groups_of`` -1."""
    size = int(groups_of.max()) + 1
    x = np.log(np.where(groups_of >= 0, workers, 1.0))

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        known = train & (groups_of >= 0)
        group, xs, ys = groups_of[known], x[known], truth[known]
        n = np.bincount(group, minlength=size).astype(np.float64)
        mean_x = np.bincount(group, weights=xs, minlength=size) / np.maximum(n, 1.0)
        mean_y = np.bincount(group, weights=ys, minlength=size) / np.maximum(n, 1.0)
        dx = xs - mean_x[group]
        sxx = np.bincount(group, weights=dx * dx, minlength=size)
        sxy = np.bincount(group, weights=dx * (ys - mean_y[group]), minlength=size)
        pairs = np.unique(np.column_stack([group, workers[known]]), axis=0)
        distinct = np.bincount(pairs[:, 0].astype(np.int64), minlength=size)
        sloped = distinct >= 2
        slope = np.where(sloped, sxy / np.where(sloped, sxx, 1.0), 0.0)
        held = groups_of[test]
        fitted = held >= 0
        fitted[fitted] = n[held[fitted]] > 0
        predicted = np.full(held.shape, float(truth[train].mean()))
        placed = held[fitted]
        predicted[fitted] = mean_y[placed] + slope[placed] * (x[test][fitted] - mean_x[placed])
        fallbacks.append((int(np.sum(~sloped[placed])), int(np.sum(~fitted))))
        return predicted

    return fit_predict


def fold_boosting(design: np.ndarray, truth: np.ndarray, opaque: OpaqueConfig) -> FitPredict:
    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        model = GradientBoostingRegressor(
            n_estimators=opaque.boosting_stages,
            learning_rate=opaque.boosting_learning_rate,
            max_depth=opaque.boosting_max_depth,
            random_state=SEED,
        )
        model.fit(design[train], truth[train])
        return np.asarray(model.predict(design[test]), dtype=np.float64)

    return fit_predict


@dataclass(frozen=True)
class TunedChoice:
    """The grid point a tuned fold refit with, its pooled inner R2 and the seconds it took."""

    n_estimators: int
    learning_rate: float
    max_depth: int
    inner_r2: float
    inner_folds: int
    tune_seconds: float
    refit_seconds: float


def _staged(
    design: np.ndarray, truth: np.ndarray, fold: Fold, counts: tuple[int, ...], learning_rate: float, max_depth: int
) -> np.ndarray:
    """``fold``'s test predictions after each of the increasing stage ``counts``, one row per count,
    clipped to its training range."""
    model = GradientBoostingRegressor(
        n_estimators=max(counts), learning_rate=learning_rate, max_depth=max_depth, random_state=SEED
    )
    model.fit(design[fold.train], truth[fold.train])
    kept = set(counts)
    staged = np.asarray(
        [
            predicted
            for stage, predicted in enumerate(model.staged_predict(design[fold.test]), start=1)
            if stage in kept
        ],
        dtype=np.float64,
    )
    return np.clip(staged, float(truth[fold.train].min()), float(truth[fold.train].max()))


def tune_boosting(
    design: np.ndarray,
    truth: np.ndarray,
    inner: tuple[Fold, ...],
    tuning: BoostingTuningConfig,
    jobs: int = 1,
) -> tuple[tuple[int, float, int], float]:
    """The grid point with the best R2 over every inner fold's pooled predictions, and that R2.

    Each learning rate and depth is fitted once per inner fold at the largest stage count; its
    staged predictions score every smaller one. Ties go to fewer stages, then the lower learning
    rate, then the shallower depth."""
    if not inner:
        raise ValueError("tuning needs at least one inner fold")
    counts = tuning.n_estimators
    pairs = [(rate, depth) for rate in tuning.learning_rate for depth in tuning.max_depth]
    staged = [
        np.asarray(block)
        for block in Parallel(n_jobs=jobs)(
            delayed(_staged)(design, truth, fold, counts, rate, depth) for rate, depth in pairs for fold in inner
        )
    ]
    observed = np.concatenate([truth[fold.test] for fold in inner])
    pooled = {
        pair: np.concatenate(staged[index * len(inner) : (index + 1) * len(inner)], axis=1)
        for index, pair in enumerate(pairs)
    }
    candidates = [
        ((count, rate, depth), float(r2_score(observed, pooled[rate, depth][index])))
        for index, count in enumerate(counts)
        for rate, depth in pairs
    ]
    return max(candidates, key=lambda candidate: candidate[1])


def fold_tuned_boosting(
    design: np.ndarray,
    truth: np.ndarray,
    tuning: BoostingTuningConfig,
    inner: Inner,
    choices: list[TunedChoice],
    jobs: int = 1,
) -> FitPredict:
    """GradientBoosting refit on the training rows at the grid point `tune_boosting` chooses on
    ``inner``'s split of those rows; each fit appends its choice to ``choices``."""

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        started = time.perf_counter()
        folds = inner(train)
        (count, rate, depth), r2 = tune_boosting(design, truth, folds, tuning, jobs)
        tuned = time.perf_counter()
        model = GradientBoostingRegressor(n_estimators=count, learning_rate=rate, max_depth=depth, random_state=SEED)
        model.fit(design[train], truth[train])
        predicted = np.asarray(model.predict(design[test]), dtype=np.float64)
        choices.append(TunedChoice(count, rate, depth, r2, len(folds), tuned - started, time.perf_counter() - tuned))
        return predicted

    return fit_predict


def fold_search(
    frame: pl.DataFrame, schema: Schema, truth: np.ndarray, n_terms: int, config: Configuration
) -> FitPredict:
    """E3's term library, built once from every row's features, with its search re-run on the
    training rows' targets only, at most ``n_terms`` long, predicting the test rows. ``n_terms``
    itself is the caller's, usually the all-row fit's length."""
    columns = columns_as_arrays(frame, schema.features)
    library = build_library(
        schema.dataset_features,
        schema.model_features,
        columns,
        max_arity=config.max_arity,
        max_abs_zscore=config.max_abs_zscore,
    )

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        result = search(
            library_rows(library, train),
            truth[train],
            max_terms=n_terms,
            penalty=config.penalty,
            pool_size=config.pool_size,
            beam_width=config.beam_width,
            bounds=schema.bounds,
        )
        equation = result.equations[max(size for size in result.equations if size <= n_terms)]
        return equation.predict({name: values[test] for name, values in columns.items()})

    return fit_predict


def fold_fixed_form(
    equation: Equation, columns: Mapping[str, np.ndarray], truth: np.ndarray, penalty: float
) -> FitPredict:
    """``equation``'s terms with their weights refit on the training rows, as
    `ml_meta_perf.validate.cross_validate_fixed_form` refits a form: standardised on the training
    rows, centred on their mean, ridge-penalised by ``penalty``."""
    if not equation.terms:
        return fold_mean(truth)
    matrix = np.column_stack([term.evaluate(dict(columns)) for term in equation.terms])

    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        standardizer = Standardizer.fit(matrix[train])
        design = standardizer.apply(matrix[train])
        offset = float(truth[train].mean())
        weights = ridge_solve(design.T @ design, design.T @ (truth[train] - offset), penalty)
        return standardizer.apply(matrix[test]) @ weights + offset

    return fit_predict


def extrapolation_protocols(
    frame: pl.DataFrame, worker_cut: float | None = None
) -> tuple[dict[str, Protocol], list[str]]:
    """The worker-count and distribution protocols this frame can support, and why any is skipped.

    With ``worker_cut`` the worker protocols tune on `inner_workers`' split of their training
    rows; without it they have no tuned row."""
    protocols: dict[str, Protocol] = {}
    notes: list[str] = []
    workers = frame[WORKER_COLUMN].to_numpy().astype(np.float64)
    low, high = WORKER_TEST_RANGE
    train, test = workers <= WORKER_TRAIN_MAX, (workers >= low) & (workers <= high)
    if train.any() and test.any():
        fold = (Fold(train, test, f"{low:g} to {high:g} workers"),)
        inner = None if worker_cut is None else partial(inner_workers, workers, worker_cut)
        protocols[WORKERS] = Protocol(fold, inner=inner)
        protocols[WORKERS + UNCLIPPED] = Protocol(fold, clip=False, analytic=False, inner=inner)
    else:
        notes.append(
            f"extrapolation protocol {WORKERS} skipped: {int(train.sum())} runs with at most "
            f"{WORKER_TRAIN_MAX:g} workers and {int(test.sum())} with {low:g} to {high:g}"
        )
    if DISTRIBUTION_COLUMN not in frame.columns:
        notes.append(f"distribution protocols skipped: the corpus has no {DISTRIBUTION_COLUMN} column")
        return protocols, notes
    strategy = frame[DISTRIBUTION_COLUMN].fill_null("").to_numpy().astype(str)
    absent = [name for name in DISTRIBUTIONS if not np.any(strategy == name)]
    if absent:
        notes.append(f"distribution protocols skipped: no runs with {DISTRIBUTION_COLUMN} {', '.join(absent)}")
        return protocols, notes
    folds = {
        name: Fold(np.isin(strategy, [other for other in DISTRIBUTIONS if other != name]), strategy == name, name)
        for name in DISTRIBUTIONS
    }
    inner = partial(inner_groups, strategy)
    protocols[POOLED_DISTRIBUTION] = Protocol(tuple(folds.values()), inner=inner)
    protocols |= {f"{HOLDOUT}{name}": Protocol((fold,), inner=inner) for name, fold in folds.items()}
    return protocols, notes


def resolve_splits(
    frame: pl.DataFrame, schema: Schema, splits: Mapping[str, np.ndarray] | None
) -> dict[str, np.ndarray]:
    """The default dataset and ``fl_algo`` splits plus ``splits``, which may not redefine them."""
    columns = {"dataset": schema.dataset_column, "model": schema.model_column}
    resolved = {label: groups(frame, columns[kind]) for label, kind in DEFAULT_SPLITS.items()}
    for label, labels in (splits or {}).items():
        if label == IN_SAMPLE:
            raise ValueError(f"{IN_SAMPLE!r} is not a held-out split")
        if label in resolved and not np.array_equal(np.asarray(labels), resolved[label]):
            raise ValueError(f"split {label!r} is reserved for the {DEFAULT_SPLITS[label]} grouping")
        values = np.asarray(labels)
        if values.shape != (frame.height,):
            raise ValueError(f"split {label!r} needs one label per loaded row ({frame.height})")
        if np.unique(values).size < 2:
            raise ValueError(f"split {label!r} needs at least two groups")
        resolved[label] = values
    return resolved


def _analytic_inputs(frame: pl.DataFrame, schema: Schema) -> tuple[dict[str, np.ndarray] | None, str | None]:
    """The analytic model's columns, or why this corpus cannot feed it."""
    missing = [column for column in ANALYTIC_COLUMNS if column not in frame.columns]
    if missing:
        return None, (
            f"analytic baseline skipped: the corpus has no {', '.join(missing)}; "
            "re-assemble it with FlexFL's scripts/assemble_meta_dataset.py"
        )
    needed = ("min_workers", "pool_batches", "n_epochs", "total_parameters", FLEXFL_EPOCH_CAP_COLUMN)
    columns = columns_as_arrays(frame, needed)
    indicators = columns_as_arrays(frame, tuple(f"{schema.model_column}_{name}" for name in FL_ALGOS))
    onehot = np.column_stack([indicators[f"{schema.model_column}_{name}"] for name in FL_ALGOS])
    if not np.all(onehot.sum(axis=1) == 1):
        return None, "analytic baseline skipped: a row does not mark exactly one fl_algo_* column"
    columns["fl_algo"] = np.asarray(FL_ALGOS)[onehot.argmax(axis=1)]
    unrecorded = int(np.sum(np.isnan(columns["min_workers"])))
    if unrecorded:
        return None, f"analytic baseline skipped: {unrecorded} rows have no min_workers"
    unmeasured = int(np.sum(np.isnan(columns["n_epochs"])))
    if unmeasured:
        return None, f"analytic baseline skipped: {unmeasured} rows have no n_epochs"
    centralized = np.isin(columns["fl_algo"], ("CentralizedSync", "CentralizedAsync"))
    unreported = int(np.sum(centralized & np.isnan(columns["pool_batches"])))
    if unreported:
        return None, f"analytic baseline skipped: {unreported} Centralized rows have no pool_batches"
    return columns, None


def analytic_predictions(columns: dict[str, np.ndarray], epochs: np.ndarray, log_target: bool) -> np.ndarray:
    predicted = analytic_comm_bytes(
        columns["fl_algo"],
        epochs,
        columns[FLEXFL_EPOCH_CAP_COLUMN],
        columns["min_workers"],
        columns["pool_batches"],
        columns["total_parameters"],
    )
    return np.log1p(predicted) if log_target else predicted


def epoch_predictions(
    epochs_report: FlexFLReport,
    frame: pl.DataFrame,
    epochs_truth: np.ndarray,
    protocols: Mapping[str, np.ndarray | Protocol],
    config: Configuration,
) -> dict[str, np.ndarray]:
    """The E3 ``n_epochs`` fit's predictions per protocol, between one epoch and each row's ``epoch_cap``.

    In-sample uses the fit's own equation; each held-out protocol re-runs its search per fold.
    A protocol given as group labels is leave-one-group-out; rows a protocol does not score are NaN.
    """
    fitted = epochs_report.schema
    columns = columns_as_arrays(frame, fitted.features)
    cap = columns_as_arrays(frame, (FLEXFL_EPOCH_CAP_COLUMN,))[FLEXFL_EPOCH_CAP_COLUMN]
    per_fold = fold_search(frame, fitted, epochs_truth, epochs_report.equation.n_terms, config)
    fits: dict[Fold, np.ndarray] = {}
    predicted = {IN_SAMPLE: np.asarray(epochs_report.equation.equation.predict(columns), dtype=np.float64)} | {
        label: held_out(
            per_fold, epochs_truth, protocol if isinstance(protocol, Protocol) else grouped(protocol), fits=fits
        )
        for label, protocol in protocols.items()
    }
    return {label: np.clip(values, 1.0, cap) for label, values in predicted.items()}


def _defined(value: float) -> float | None:
    return None if np.isnan(value) else value


def _rank_correlation(truth: np.ndarray, predicted: np.ndarray, computed: float | None = None) -> float:
    """`spearman`, or NaN when it is undefined: fewer than two rows, a constant side or a value
    that is not finite. ``computed`` is a `spearman` of the same rows already at hand."""
    rankable = (
        truth.shape[0] >= 2
        and bool(np.isfinite(truth).all() and np.isfinite(predicted).all())
        and np.ptp(truth) > 0
        and np.ptp(predicted) > 0
    )
    if not rankable:
        return float("nan")
    return spearman(truth, predicted) if computed is None else computed


def _ranking(truth: np.ndarray, predicted: np.ndarray, computed: float | None = None) -> dict[str, float | None]:
    return {
        "spearman": _defined(_rank_correlation(truth, predicted, computed)),
        "auc": _defined(median_split_auc(truth, predicted)),
    }


def _spread(values: list[float]) -> tuple[float | None, float | None, float | None]:
    defined = [value for value in values if not np.isnan(value)]
    return (float(np.mean(defined)), float(np.median(defined)), min(defined)) if defined else (None, None, None)


def _fold_ranking(truth: np.ndarray, predicted: np.ndarray, protocol: Protocol) -> dict[str, float | None]:
    """Spearman and median-split AUC of every fold on its own held-out rows: their mean, median and
    minimum, over the folds where each is defined."""
    tests = [fold.test for fold in protocol.folds]
    spearmans = _spread([_rank_correlation(truth[test], predicted[test]) for test in tests])
    aucs = _spread([median_split_auc(truth[test], predicted[test]) for test in tests])
    return {
        "mean_fold_spearman": spearmans[0],
        "median_fold_spearman": spearmans[1],
        "min_fold_spearman": spearmans[2],
        "mean_fold_auc": aucs[0],
        "median_fold_auc": aucs[1],
        "min_fold_auc": aucs[2],
    }


def _scores(model: str, protocol: str, truth: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    scores = score(truth, predicted)
    return {
        "model": model,
        "protocol": protocol,
        "r2": scores.r2,
        "mae": scores.mae,
        **_ranking(truth, predicted, scores.spearman),
        "n": scores.n,
    }


def lookup_rows(
    frame: pl.DataFrame,
    schema: Schema,
    truth: np.ndarray,
    protocols: Mapping[str, Protocol],
    notes: list[str],
) -> list[dict[str, object]]:
    """The twin-mean rows under the distribution protocols and the log-workers line rows under the
    worker protocols, both clipped like the other fitted rows; fallbacks and skips go to ``notes``."""
    rows: list[dict[str, object]] = []
    dataset, algorithm = groups(frame, schema.dataset_column), groups(frame, schema.model_column)
    distribution = {label: protocol for label, protocol in protocols.items() if label in DISTRIBUTION_PROTOCOLS}
    if distribution and CELL_COLUMN not in frame.columns:
        notes.append(f"{TWIN_MEAN} skipped: the corpus has no {CELL_COLUMN} column")
    elif distribution:
        cell = frame[CELL_COLUMN].fill_null("").str.strip_chars().to_numpy().astype(str)
        missing: list[int] = []
        cells = np.where(cell == "", -1, group_codes(cell, dataset, algorithm))
        twins = fold_twin_mean(cells, truth, missing)
        twin_fits: dict[Fold, np.ndarray] = {}
        rows += [
            _held_out_scores(
                TWIN_MEAN, label, truth, held_out(twins, truth, protocol, schema.bounds, twin_fits), protocol
            )
            for label, protocol in distribution.items()
        ]
        if sum(missing):
            notes.append(
                f"{TWIN_MEAN}: {sum(missing)} held-out runs have no {CELL_COLUMN} or no training run of "
                "their cell and get their fold's training mean"
            )
    workers = {label: protocol for label, protocol in protocols.items() if label in WORKER_PROTOCOLS}
    if workers and DISTRIBUTION_COLUMN not in frame.columns:
        notes.append(f"{WORKER_LINE} skipped: the corpus has no {DISTRIBUTION_COLUMN} column")
    elif workers:
        strategy = frame[DISTRIBUTION_COLUMN].fill_null("").str.strip_chars().to_numpy().astype(str)
        pool = frame[WORKER_COLUMN].to_numpy().astype(np.float64)
        fallbacks: list[tuple[int, int]] = []
        placeable = (strategy != "") & (pool > 0)
        keys = np.where(placeable, group_codes(dataset, algorithm, strategy), -1)
        line = fold_worker_line(keys, pool, truth, fallbacks)
        line_fits: dict[Fold, np.ndarray] = {}
        rows += [
            _held_out_scores(
                WORKER_LINE, label, truth, held_out(line, truth, protocol, schema.bounds, line_fits), protocol
            )
            for label, protocol in workers.items()
        ]
        flat, unseen = (sum(column) for column in zip(*fallbacks, strict=True))
        if flat or unseen:
            notes.append(
                f"{WORKER_LINE}: {flat} held-out runs in groups with one training worker count get the "
                f"group's training mean, {unseen} with no {DISTRIBUTION_COLUMN}, a nonpositive "
                f"{WORKER_COLUMN} or no training run in their group the fold's training mean"
            )
    return rows


def _held_out_scores(
    model: str, label: str, truth: np.ndarray, predicted: np.ndarray, protocol: Protocol
) -> dict[str, object]:
    scored = protocol.scored
    return _scores(model, label, truth[scored], predicted[scored]) | _fold_ranking(truth, predicted, protocol)


TUNING_SCHEMA = {
    "protocol": pl.String,
    "fold": pl.String,
    "n_train": pl.Int64,
    "n_test": pl.Int64,
    "inner_folds": pl.Int64,
    "n_estimators": pl.Int64,
    "learning_rate": pl.Float64,
    "max_depth": pl.Int64,
    "inner_r2": pl.Float64,
    "tune_seconds": pl.Float64,
    "refit_seconds": pl.Float64,
    "reused_from": pl.String,
}


def _tuning_row(protocol: str, fold: Fold, choice: TunedChoice, reused_from: str) -> dict[str, object]:
    seconds = (0.0, 0.0) if reused_from else (choice.tune_seconds, choice.refit_seconds)
    return {
        "protocol": protocol,
        "fold": fold.name,
        "n_train": int(fold.train.sum()),
        "n_test": int(fold.test.sum()),
        "inner_folds": choice.inner_folds,
        "n_estimators": choice.n_estimators,
        "learning_rate": choice.learning_rate,
        "max_depth": choice.max_depth,
        "inner_r2": choice.inner_r2,
        "tune_seconds": seconds[0],
        "refit_seconds": seconds[1],
        "reused_from": reused_from,
    }


def _tuned_rows(
    frame: pl.DataFrame,
    schema: Schema,
    design: np.ndarray,
    truth: np.ndarray,
    protocols: Mapping[str, Protocol],
    tuning: BoostingTuningConfig,
    jobs: int,
    notes: list[str],
) -> tuple[list[dict[str, object]], pl.DataFrame]:
    """The tuned GradientBoosting's score rows and one tuning row per protocol and fold. A fold
    shared by two protocols is tuned once; the later protocol's row names the earlier one in
    ``reused_from`` and records no seconds."""
    choices: list[TunedChoice] = []
    every = np.ones(truth.shape[0], dtype=bool)
    datasets = groups(frame, schema.dataset_column)
    whole = fold_tuned_boosting(design, truth, tuning, partial(inner_groups, datasets), choices, jobs)
    rows = [_scores(TUNED, IN_SAMPLE, truth, in_sample(whole, truth.shape[0], schema.bounds))]
    log = [_tuning_row(IN_SAMPLE, Fold(every, every, "all"), choices[-1], "")]
    fits: dict[Fold, np.ndarray] = {}
    fitted: dict[Fold, tuple[str, TunedChoice]] = {}
    for label, protocol in protocols.items():
        inner = protocol.inner
        if inner is None or not all(inner(fold.train) for fold in protocol.folds):
            notes.append(f"{TUNED} skipped for {label}: a training fold has no inner split to tune on")
            continue
        new = [fold for fold in protocol.folds if fold not in fits]
        start = len(choices)
        fit_predict = fold_tuned_boosting(design, truth, tuning, inner, choices, jobs)
        predicted = held_out(fit_predict, truth, protocol, schema.bounds, fits)
        fitted |= {fold: (label, choice) for fold, choice in zip(new, choices[start:], strict=True)}
        rows.append(_held_out_scores(TUNED, label, truth, predicted, protocol))
        for fold in protocol.folds:
            origin, choice = fitted[fold]
            log.append(_tuning_row(label, fold, choice, "" if origin == label else origin))
    return rows, pl.DataFrame(log, schema=TUNING_SCHEMA)


def run_baselines(
    path: str | Path | None,
    schema: Schema,
    config: Configuration | None = None,
    selection: SelectionConfig | None = None,
    opaque: OpaqueConfig | None = None,
    *,
    report: FlexFLReport | None = None,
    splits: Mapping[str, np.ndarray] | None = None,
    extrapolation: bool = False,
    tuning: BoostingTuningConfig | None = None,
    jobs: int = 1,
) -> BaselineComparison:
    """Score E3 and every baseline that applies to ``schema``'s target on the CSV at ``path``.

    ``report`` is the E3 fit on the same ``path`` and ``schema``, fitted here when not given.
    ``splits`` adds held-out protocols, one group label per loaded row; ``loo_dataset`` and
    ``loo_model`` are the dataset and ``fl_algo`` groupings E3 reports, and may not be redefined.
    ``extrapolation`` adds the protocols of `extrapolation_protocols`, whose names ``splits``
    may then not use. E3 (fixed form) copies E3's own scores for the protocols E3 reports and
    refits the published equation's weights per fold for the rest. The analytic rows skip the
    unclipped worker protocol (``analytic=False``), which would repeat them.

    ``tuning`` adds the tuned GradientBoosting rows, each fold's grid point chosen on its own
    training rows split as the protocol splits every row (`fold_tuned_boosting`), on ``jobs``
    processes; the in-sample row chooses on leave-one-dataset-out over every row.
    """
    resolved = Path(path) if path is not None else DEFAULT_PATH
    study = load_config()
    config, opaque = config or study.search, opaque or study.opaque
    report = report or run_flexfl(resolved, schema, config, selection)
    frame = load(resolved, schema, extra_columns=ANALYTIC_COLUMNS, label_columns=(DISTRIBUTION_COLUMN, CELL_COLUMN))
    truth = target(frame, schema)
    if truth.shape[0] != report.equation.in_sample["n"]:
        raise ValueError(
            f"the E3 fit scored {report.equation.in_sample['n']} rows, the baselines load {truth.shape[0]}"
        )
    protocols = {label: grouped(labels) for label, labels in resolve_splits(frame, schema, splits).items()}
    notes: list[str] = []
    if extrapolation:
        added, skipped = extrapolation_protocols(frame, None if tuning is None else tuning.worker_cut)
        taken = sorted(EXTRAPOLATION_PROTOCOLS & set(protocols))
        if taken:
            raise ValueError(f"splits {taken} are reserved for the extrapolation protocols")
        protocols |= added
        notes += skipped
    fitted = report.schema
    features = columns_as_arrays(frame, fitted.features)
    design = np.column_stack([features[name] for name in fitted.features])
    e3 = report.equation
    fixed: FitPredict | None = None
    fixed_fits: dict[Fold, np.ndarray] = {}

    rows: list[dict[str, object]] = [
        {
            "model": "E3 (fixed form)",
            "protocol": IN_SAMPLE,
            **{k: e3.in_sample[k] for k in ("r2", "mae", "n")},
            **_ranking(truth, e3.equation.predict(features)),
        }
    ]
    for label, protocol in protocols.items():
        if label in e3.cross_validated:
            reported = {k: e3.cross_validated[label][k] for k in ("r2", "mae", "n")}
            pooled = e3.paths[label][e3.n_terms].predictions
            scored = protocol.scored
            rows.append(
                {
                    "model": "E3 (fixed form)",
                    "protocol": label,
                    **reported,
                    **_ranking(truth[scored], pooled[scored]),
                    **_fold_ranking(truth, pooled, protocol),
                }
            )
        else:
            fixed = fixed or fold_fixed_form(e3.equation, features, truth, config.penalty)
            predicted = held_out(fixed, truth, protocol, schema.bounds, fixed_fits)
            rows.append(_held_out_scores("E3 (fixed form)", label, truth, predicted, protocol))
    per_fold = fold_search(frame, fitted, truth, e3.n_terms, config)
    per_fold_fits: dict[Fold, np.ndarray] = {}
    rows += [
        _held_out_scores(
            "E3 (form per fold)",
            label,
            truth,
            held_out(per_fold, truth, protocol, schema.bounds, per_fold_fits),
            protocol,
        )
        for label, protocol in protocols.items()
    ]
    learned: dict[str, FitPredict] = {
        "mean": fold_mean(truth),
        f"GradientBoosting ({opaque.boosting_stages} stages)": fold_boosting(design, truth, opaque),
    }
    for name, fit_predict in learned.items():
        rows.append(_scores(name, IN_SAMPLE, truth, in_sample(fit_predict, truth.shape[0], schema.bounds)))
        fits: dict[Fold, np.ndarray] = {}
        rows += [
            _held_out_scores(
                name, label, truth, held_out(fit_predict, truth, protocol, schema.bounds, fits), protocol
            )
            for label, protocol in protocols.items()
        ]
    tuned = None
    if tuning is not None:
        tuned_rows, tuned = _tuned_rows(frame, schema, design, truth, protocols, tuning, jobs, notes)
        rows += tuned_rows

    rows += lookup_rows(frame, schema, truth, protocols, notes)

    if schema.target_column == ANALYTIC_TARGET:
        columns, reason = _analytic_inputs(frame, schema)
        if columns is None:
            notes.append(str(reason))
        else:
            analytic = {label: protocol for label, protocol in protocols.items() if protocol.analytic}
            oracle = analytic_predictions(columns, columns["n_epochs"], schema.log_target)
            rows.append(_scores(ORACLE, IN_SAMPLE, truth, oracle))
            rows += [_held_out_scores(ORACLE, label, truth, oracle, protocol) for label, protocol in analytic.items()]
            epochs_schema = flexfl_schema("n_epochs", schema.task_type)
            epochs_report = run_flexfl(resolved, epochs_schema, config, selection)
            epochs = epoch_predictions(epochs_report, frame, target(frame, epochs_schema), analytic, config)
            predicted = {
                label: analytic_predictions(columns, values, schema.log_target) for label, values in epochs.items()
            }
            rows.append(_scores(PREDICTED, IN_SAMPLE, truth, predicted[IN_SAMPLE]))
            rows += [
                _held_out_scores(PREDICTED, label, truth, predicted[label], protocol)
                for label, protocol in analytic.items()
            ]

    digest = corpus_digest(resolved)
    label = schema.label if schema.task_type is None else f"{schema.label} ({schema.task_type})"
    if tuned is not None:
        tuned = tuned.select(pl.lit(label).alias("target"), pl.all(), pl.lit(digest).alias("corpus_sha256"))
    table = pl.DataFrame(
        [{"target": label, **row, "corpus_sha256": digest} for row in rows],
        schema={
            "target": pl.String,
            "model": pl.String,
            "protocol": pl.String,
            "r2": pl.Float64,
            "mae": pl.Float64,
            **dict.fromkeys(RANKING_COLUMNS, pl.Float64),
            "n": pl.Int64,
            "corpus_sha256": pl.String,
        },
    )
    return BaselineComparison(table, tuple(notes), tuned)
