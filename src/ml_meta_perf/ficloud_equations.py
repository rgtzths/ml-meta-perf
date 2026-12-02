"""The six equations of the FiCloud 2025 conference paper (``teixeira2025learninghow``), scored on a
FlexFL corpus under the protocols of `ml_meta_perf.flexfl_baselines`.

The paper fitted MCC, execution time in seconds and the number of global epochs, each with and
without the FL hyperparameters, on its own classification runs. Its features ``x1`` to ``x16``
are pymfe meta-features; ``le``, ``bs`` and ``lr`` are the local epochs, batch size and learning
rate. On a FlexFL corpus ``x1``, ``x2``, ``x3``, ``x9`` and ``x14`` come from ``n_samples``,
``n_features`` and ``n_classes``; ``x7``, ``x8``, ``x11``, ``x12``, ``x13``, ``x15`` and ``x16``
come from a side table written by ``meta_dataset_pipeline/exp_stage_ficloud_features.py``.

Every equation is a weighted sum of terms whose inner constants stay as published:

* **published**: the paper's weights, fitted on nothing here, never clipped.
* **refit**: the same terms with their weights refit by least squares on each training fold, the
  minimum-norm solution when the terms are collinear; held-out predictions are clipped to the
  training fold's target range. No intercept is added where the paper has none.

Rows: the MCC and epoch equations score the classification runs only, since pymfe's class
features are undefined for a regression target; the time equations score the classification
runs and, separately, every run. An equation with FL features scores only the Decentralized runs,
the only ones with local epochs. ``x7`` enters twice, as pymfe's default proportion of highly
correlated attribute pairs and as their count, since the paper calls it a count.

Scales: ``raw`` is the scale every equation was fitted on (MCC, seconds, epochs) and the
tier-10 scale of MCC and epochs; ``log1p`` is the tier-10 scale of ``total_time_s``, with
predictions floored at zero seconds first (``n_floored``).

Protocols: ``in_sample``, ``loo_dataset``, ``loo_model`` (``fl_algo``), ``extrapolate_workers``
and ``loo_distribution``, each built on the equation's own rows.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from ml_meta_perf.data import FLEXFL_EARLY_STOP_RULE_COLUMNS
from ml_meta_perf.flexfl_baselines import (
    IN_SAMPLE,
    POOLED_DISTRIBUTION,
    WORKERS,
    Protocol,
    corpus_digest,
    extrapolation_protocols,
    grouped,
    held_out,
)
from ml_meta_perf.validate import score

Inputs = Mapping[str, np.ndarray]

MCC = "performance (MCC)"
TIME = "total_time_s"
EPOCHS = "n_epochs"
TARGET_COLUMNS = {MCC: "performance", TIME: "total_time_s", EPOCHS: "n_epochs"}
PROTOCOLS: tuple[str, ...] = (IN_SAMPLE, "loo_dataset", "loo_model", WORKERS, POOLED_DISTRIBUTION)
DECENTRALIZED: tuple[str, ...] = ("DecentralizedSync", "DecentralizedAsync")
SIDE_FEATURES = {
    "x7": "nr_cor_attr",
    "x8": "nr_norm",
    "x11": "class_ent",
    "x12": "eq_num_attr",
    "x13": "gravity",
    "x15": "nr_outliers",
    "x16": "ns_ratio",
}
X7_PROPORTION = "proportion"
X7_COUNT = "pair count"
CORPUS_COLUMNS: tuple[str, ...] = (
    "dataset",
    "fl_algo",
    "strategy",
    "num_workers",
    "task",
    "main_metric",
    "n_samples",
    "n_features",
    "n_classes",
    "local_epochs",
    "batch_size",
    "learning_rate",
    "performance",
    "total_time_s",
    "n_epochs",
)


@dataclass(frozen=True)
class FiCloudEquation:
    """One published equation: ``weights @ terms(inputs)``."""

    name: str
    target: str
    fl_features: bool
    terms: Callable[[Inputs], list[np.ndarray]]
    weights: tuple[float, ...]
    uses_x7: bool = False

    def basis(self, inputs: Inputs) -> np.ndarray:
        rows = next(iter(inputs.values())).shape[0]
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                terms = self.terms(inputs)
        except FloatingPointError as error:
            raise ValueError(f"{self.name}: {error} on the scored rows") from error
        matrix = np.column_stack([np.broadcast_to(term, (rows,)) for term in terms]).astype(np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError(f"{self.name}: a term is not finite on the scored rows")
        return matrix

    def published(self, inputs: Inputs) -> np.ndarray:
        return self.basis(inputs) @ np.asarray(self.weights)


def _fl_exec_denominator(x: Inputs) -> np.ndarray:
    return x["bs"] + 31.9 * (-1 + 0.177 / (x["lr"] * x["x3"] ** 2)) ** 2


def _fl_epochs_factor(x: Inputs) -> np.ndarray:
    return x["x12"] + x["x13"] + x["x8"] - 2.88


EQUATIONS: tuple[FiCloudEquation, ...] = (
    FiCloudEquation("eq:linear_mcc", MCC, False, lambda x: [np.ones_like(x["x9"]), x["x9"]], (0.809, -6.48)),
    FiCloudEquation("eq:linear_exec", TIME, False, lambda x: [x["x14"]], (0.0187,)),
    FiCloudEquation(
        "eq:linear_n_epochs", EPOCHS, False, lambda x: [x["x3"] * x["x13"], x["x3"] * x["x8"] * x["x16"]], (1.0, 1.0)
    ),
    FiCloudEquation(
        "eq:linear_fl_mcc",
        MCC,
        True,
        lambda x: [x["x8"], 1 / (0.948 + x["x7"] + 1 / (x["le"] * (x["lr"] * x["x14"] * x["x15"] + 0.112)))],
        (-0.0263, 1.0),
        uses_x7=True,
    ),
    FiCloudEquation(
        "eq:linear_fl_exec",
        TIME,
        True,
        lambda x: [x["x14"] * x["le"] / _fl_exec_denominator(x), x["x14"]],
        (1.0, 0.00751),
    ),
    FiCloudEquation(
        "eq:linear_fl_n_epochs",
        EPOCHS,
        True,
        lambda x: [
            x["x11"] * x["x7"] * (3.27 * x["lr"] * 10**3 + x["x2"]) * _fl_epochs_factor(x),
            _fl_epochs_factor(x) / (x["x14"] * x["lr"] + 0.226),
        ],
        (1.0, 1.0),
        uses_x7=True,
    ),
)


@dataclass(frozen=True)
class Scope:
    """The rows one equation is scored on."""

    label: str
    rows: np.ndarray


def scopes(equation: FiCloudEquation, frame: pl.DataFrame) -> list[Scope]:
    classification = (frame["task"] == "classification").to_numpy()
    if equation.target == MCC:
        classification &= (frame["main_metric"] == "mcc").to_numpy()
    every = np.ones(frame.height, dtype=bool)
    if equation.fl_features:
        decentralized = frame["fl_algo"].is_in(DECENTRALIZED).to_numpy()
        classification, every = classification & decentralized, decentralized
    prefix = "Decentralized " if equation.fl_features else ""
    found = [Scope(f"{prefix}classification", classification)]
    if equation.target == TIME:
        found.append(Scope(f"{prefix}all", every))
    return found


def inputs(frame: pl.DataFrame, x7: str = X7_PROPORTION) -> dict[str, np.ndarray]:
    """The paper's feature names over ``frame``, whose side-table columns may be null on rows no
    equation using them scores."""

    def column(name: str) -> np.ndarray:
        return frame[name].cast(pl.Float64).fill_null(np.nan).to_numpy()

    samples, features = column("n_samples"), column("n_features")
    values = {
        "x1": samples,
        "x2": features,
        "x3": column("n_classes"),
        "x9": features / samples,
        "x14": samples / features,
        "le": column("local_epochs"),
        "bs": column("batch_size"),
        "lr": column("learning_rate"),
    }
    values |= {name: column(source) for name, source in SIDE_FEATURES.items() if source in frame.columns}
    if x7 == X7_COUNT and "x7" in values:
        attributes = column("nr_attr")
        values["x7"] = values["x7"] * attributes * (attributes - 1) / 2
    return values


def refit(basis: np.ndarray, truth: np.ndarray) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    def fit_predict(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        weights = np.linalg.lstsq(basis[train], truth[train], rcond=None)[0]
        return basis[test] @ weights

    return fit_predict


def protocols(frame: pl.DataFrame) -> tuple[dict[str, Protocol], list[str]]:
    found = {
        "loo_dataset": grouped(frame["dataset"].to_numpy()),
        "loo_model": grouped(frame["fl_algo"].to_numpy()),
    }
    extra, notes = extrapolation_protocols(frame)
    found |= {label: protocol for label, protocol in extra.items() if label in PROTOCOLS}
    return found, notes


def _scored(truth: np.ndarray, predicted: np.ndarray, log_scale: bool) -> dict[str, float | int]:
    floored = 0
    if log_scale:
        floored = int(np.sum(predicted < 0))
        truth, predicted = np.log1p(truth), np.log1p(np.maximum(predicted, 0.0))
    scores = score(truth, predicted)
    return {"r2": scores.r2, "mae": scores.mae, "n": scores.n, "n_floored": floored}


def score_equation(
    equation: FiCloudEquation, frame: pl.DataFrame, scope: Scope, x7: str | None
) -> tuple[list[dict[str, object]], list[str]]:
    """Every protocol's published and refit scores on ``scope``'s rows, on each scale."""
    rows = frame.filter(pl.Series(scope.rows))
    column = TARGET_COLUMNS[equation.target]
    truth = rows[column].cast(pl.Float64).to_numpy()
    if not np.isfinite(truth).all() or (equation.target == TIME and (truth < 0).any()):
        raise ValueError(f"{equation.name} on {scope.label}: {column} has missing, non-finite or negative values")
    basis = equation.basis(inputs(rows, x7 or X7_PROPORTION))
    published = basis @ np.asarray(equation.weights)
    fit_predict = refit(basis, truth)
    held, notes = protocols(rows)
    every = np.ones(rows.height, dtype=bool)
    predictions = {IN_SAMPLE: (fit_predict(every, every), every)}
    for label, protocol in held.items():
        predictions[label] = (held_out(fit_predict, truth, protocol), protocol.scored)
    scales = ("raw", "log1p") if equation.target == TIME else ("raw",)
    table: list[dict[str, object]] = []
    for label in PROTOCOLS:
        if label not in predictions:
            continue
        refit_values, mask = predictions[label]
        for variant, values in (("published", published), ("refit", refit_values)):
            for scale in scales:
                table.append(
                    {
                        "equation": equation.name,
                        "target": equation.target,
                        "variant": variant,
                        "x7": x7 or "",
                        "rows": scope.label,
                        "scale": scale,
                        "protocol": label,
                        **_scored(truth[mask], values[mask], scale == "log1p"),
                    }
                )
    return table, [f"{equation.name} on {scope.label}: {note}" for note in notes]


def load_corpus(corpus: Path, meta_features: Path) -> pl.DataFrame:
    rules = [column for column in FLEXFL_EARLY_STOP_RULE_COLUMNS if column in pl.read_csv(corpus, n_rows=0).columns]
    frame = pl.read_csv(corpus, columns=[*CORPUS_COLUMNS, *rules], infer_schema_length=None)
    if rules:
        found = sorted(str(rule) for rule in frame.select(rules).unique().iter_rows())
        if len(found) > 1:
            raise ValueError(f"{corpus} mixes early-stop rules {', '.join(found)}; score runs of one rule at a time")
    side = pl.read_csv(meta_features)
    unknown = sorted(set(side["dataset"]) - set(frame["dataset"]))
    if unknown:
        raise ValueError(f"meta-features for datasets absent from the corpus: {unknown}")
    repeated = sorted(set(side.filter(pl.col("dataset").is_duplicated())["dataset"]))
    if repeated:
        raise ValueError(f"meta-features repeat datasets: {repeated}")
    return frame.join(side, on="dataset", how="left", validate="m:1")


def run(corpus: Path, meta_features: Path) -> tuple[pl.DataFrame, list[str]]:
    frame = load_corpus(corpus, meta_features)
    table: list[dict[str, object]] = []
    notes: list[str] = []
    for equation in EQUATIONS:
        for scope in scopes(equation, frame):
            for x7 in (X7_PROPORTION, X7_COUNT) if equation.uses_x7 else (None,):
                rows, skipped = score_equation(equation, frame, scope, x7)
                table += rows
                notes += skipped
    result = pl.DataFrame(table).with_columns(
        pl.lit(corpus_digest(corpus)).alias("corpus_sha256"),
        pl.lit(corpus_digest(meta_features)).alias("meta_features_sha256"),
    )
    return result, sorted(set(notes))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the FiCloud 2025 equations on a FlexFL corpus.")
    parser.add_argument("--corpus", type=Path, required=True, help="FlexFL meta-dataset CSV")
    parser.add_argument("--meta-features", type=Path, required=True, help="exp_stage_ficloud_features.py output")
    parser.add_argument("--output", type=Path, required=True, help="folder for ficloud_scores.csv and notes")
    arguments = parser.parse_args(argv)
    table, notes = run(arguments.corpus, arguments.meta_features)
    arguments.output.mkdir(parents=True, exist_ok=True)
    table.write_csv(arguments.output / "ficloud_scores.csv")
    (arguments.output / "ficloud_notes.txt").write_text("".join(f"{note}\n" for note in notes))


if __name__ == "__main__":
    main()
