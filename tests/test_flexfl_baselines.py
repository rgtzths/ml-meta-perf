"""The FlexFL baselines: the analytic message model, the fold helpers and the comparison table."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import pickle
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import polars as pl
from sklearn.ensemble import GradientBoostingRegressor

from ml_meta_perf import cli, experiment
from ml_meta_perf import flexfl_baselines as baselines
from ml_meta_perf.config import Configuration, EffectsConfig, SelectionConfig, load_config
from ml_meta_perf.data import Schema, columns_as_arrays, drop_constant_features, flexfl_schema, load, target
from ml_meta_perf.flexfl_baselines import (
    ANALYTIC_COLUMNS,
    ORACLE,
    PREDICTED,
    BaselineComparison,
    Fold,
    Protocol,
    analytic_comm_bytes,
    corpus_digest,
    epoch_predictions,
    fold_boosting,
    fold_mean,
    fold_search,
    in_sample,
    out_of_fold,
    resolve_splits,
    run_baselines,
)
from ml_meta_perf.stats import median_split_auc, spearman
from ml_meta_perf.terms import Library
from ml_meta_perf.validate import leave_one_group_out, score
from tests.test_flexfl_schema import FIXTURE, TINY, TINY_FLAGS

ALGOS = np.array(["CentralizedSync", "CentralizedAsync", "DecentralizedSync", "DecentralizedAsync"])
PROTOCOLS = {"in_sample", "loo_dataset", "loo_model"}
LEARNED = {"mean", "GradientBoosting (50 stages)"}
ANALYTIC = {ORACLE, PREDICTED}
E3 = {"E3 (fixed form)", "E3 (form per fold)"}
SKIPPED = (
    "analytic baseline skipped: the corpus has no min_workers, pool_batches; "
    "re-assemble it with FlexFL's scripts/assemble_meta_dataset.py"
)
RAW_COMM_EFFECTS = EffectsConfig(
    {"comm_bytes_total": 0.1, "n_epochs": 2.0}, min_direction=0.15, min_frequency=0.5
)


def raw_comm_report(path: Path, selection: SelectionConfig | None = None) -> experiment.FlexFLReport:
    return experiment.run_flexfl(
        path,
        flexfl_schema("comm_bytes_total"),
        TINY,
        selection,
        effects_config=RAW_COMM_EFFECTS,
    )


def with_analytic_columns(directory: Path, blank: str | None = None) -> Path:
    frame = pl.read_csv(FIXTURE)
    centralized = pl.col("fl_algo").is_in(["CentralizedSync", "CentralizedAsync"])
    frame = frame.with_columns(
        (pl.col("num_workers") // 2 + 1).alias("min_workers"),
        pl.when(centralized).then(pl.col("num_workers") * 3).otherwise(None).alias("pool_batches"),
        pl.lit(200).alias("epoch_cap"),
    )
    if blank is not None:
        first = frame["fl_algo"].to_list().index("CentralizedSync")
        cleared = pl.when(pl.int_range(pl.len()) == first).then(None).otherwise(pl.col(blank))
        frame = frame.with_columns(cleared.alias(blank))
    path = directory / "with_analytic.csv"
    frame.write_csv(path)
    return path


def models(table: pl.DataFrame) -> set[str]:
    return set(table["model"].to_list())


def cell(table: pl.DataFrame, model: str, protocol: str, column: str) -> float:
    return table.filter((pl.col("model") == model) & (pl.col("protocol") == protocol))[column].item()


class AnalyticModelTest(unittest.TestCase):
    def bytes(self, n_epochs: float, epoch_cap: float, workers: float, pool: float) -> np.ndarray:
        ones = np.ones(4)
        return analytic_comm_bytes(ALGOS, n_epochs * ones, epoch_cap * ones, workers * ones, pool * ones, 10 * ones)

    def test_bytes_per_algorithm_at_the_epoch_cap(self) -> None:
        np.testing.assert_array_equal(self.bytes(3, 3, 4, 7), [9984.0, 9984.0, 4992.0, 6240.0])

    def test_an_early_stop_adds_one_synchronous_round(self) -> None:
        np.testing.assert_array_equal(self.bytes(3, 5, 4, 7), [11648.0, 9984.0, 6656.0, 6240.0])

    def test_centralized_sync_rounds_up_to_whole_pools(self) -> None:
        self.assertEqual(self.bytes(1, 1, 2, 5)[0], 2496.0)

    def test_decentralized_rows_ignore_pool_batches(self) -> None:
        twos = np.full(2, 2.0)
        predicted = analytic_comm_bytes(ALGOS[2:], twos, twos, np.full(2, 4.0), np.full(2, np.nan), np.full(2, 10.0))
        np.testing.assert_array_equal(predicted, [3328.0, 4576.0])

    def test_a_message_is_the_pickled_payload(self) -> None:
        sizes = np.array([10.0, 73.0, 16383.0, 16384.0, 96278.0])
        np.testing.assert_array_equal(
            baselines.message_bytes(sizes), [208.0, 463.0, 65704.0, 65717.0, 385295.0]
        )
        for parameters in (10, 96278):
            expected = len(
                pickle.dumps({"type": 1, "data": np.ones(parameters, np.float32)}, protocol=4)
            )
            self.assertEqual(baselines.message_bytes(np.array([float(parameters)]))[0], expected)
        self.assertEqual(baselines.message_bytes(np.array([[73.0], [10.0]])).shape, (2, 1))

    def test_unsorted_repeated_sizes_keep_their_rows(self) -> None:
        np.testing.assert_array_equal(baselines.message_bytes(np.array([73.0, 10.0, 73.0])), [463.0, 208.0, 463.0])

    def test_the_message_size_pins_the_workers_pickle_protocol(self) -> None:
        with mock.patch.object(baselines.pickle, "dumps", wraps=pickle.dumps) as dumps:
            baselines.message_bytes(np.array([73.0, 73.0, 10.0]))
        self.assertEqual(dumps.call_count, 2)
        self.assertEqual([call.kwargs.get("protocol") for call in dumps.call_args_list], [4, 4])

    def test_unknown_algorithm_is_rejected(self) -> None:
        ones = np.ones(1)
        with self.assertRaisesRegex(ValueError, "FedAvg"):
            analytic_comm_bytes(np.array(["FedAvg"]), ones, ones, ones, ones, ones)


class FoldHelpersTest(unittest.TestCase):
    truth = np.array([1.0, 2.0, 3.0, 10.0])
    labels = np.array(["a", "a", "b", "b"])

    def test_out_of_fold_mean_predicts_the_other_groups(self) -> None:
        predicted = out_of_fold(fold_mean(self.truth), self.truth, self.labels)
        np.testing.assert_array_equal(predicted, [6.5, 6.5, 1.5, 1.5])

    def test_out_of_fold_clips_to_the_training_range_unless_told_not_to(self) -> None:
        def constant(_train: np.ndarray, test: np.ndarray) -> np.ndarray:
            return np.full(int(test.sum()), 100.0)

        np.testing.assert_array_equal(out_of_fold(constant, self.truth, self.labels), [10.0, 10.0, 2.0, 2.0])
        np.testing.assert_array_equal(out_of_fold(constant, self.truth, self.labels, clip=False), [100.0] * 4)

    def test_in_sample_clips_only_to_the_schema_bounds(self) -> None:
        def wide(_train: np.ndarray, test: np.ndarray) -> np.ndarray:
            return np.array([-5.0, 2.0, 9.0])[test]

        np.testing.assert_array_equal(in_sample(wide, 3, None), [-5.0, 2.0, 9.0])
        np.testing.assert_array_equal(in_sample(wide, 3, (-1.0, 1.0)), [-1.0, 1.0, 1.0])

    def test_boosting_uses_the_given_sizes(self) -> None:
        design = np.arange(40, dtype=np.float64).reshape(20, 2)
        truth = np.sin(design[:, 0]) + design[:, 1]
        opaque = dataclasses.replace(load_config().opaque, boosting_stages=7, boosting_max_depth=2)
        every = np.ones(20, dtype=bool)
        expected = GradientBoostingRegressor(n_estimators=7, learning_rate=0.1, max_depth=2, random_state=0)
        expected.fit(design, truth)
        np.testing.assert_array_equal(fold_boosting(design, truth, opaque)(every, every), expected.predict(design))

    def test_boosting_fits_only_the_training_rows(self) -> None:
        design = np.arange(40, dtype=np.float64).reshape(20, 2)
        truth = np.sin(design[:, 0]) + design[:, 1]
        opaque = dataclasses.replace(load_config().opaque, boosting_stages=7, boosting_max_depth=2)
        train = np.arange(20) < 14
        expected = GradientBoostingRegressor(
            n_estimators=7, learning_rate=0.1, max_depth=2, random_state=0
        )
        expected.fit(design[train], truth[train])
        predicted = fold_boosting(design, truth, opaque)(train, ~train)
        np.testing.assert_array_equal(predicted, expected.predict(design[~train]))
        changed = truth.copy()
        changed[~train] += 1000
        np.testing.assert_array_equal(fold_boosting(design, changed, opaque)(train, ~train), predicted)

    def test_fold_search_never_sees_the_held_out_rows(self) -> None:
        schema = flexfl_schema("comm_bytes_total", log_target=True)
        frame = load(FIXTURE, schema)
        schema = drop_constant_features(frame, schema)
        truth = target(frame, schema)
        test = frame["dataset"].to_numpy() == "clf_a"
        changed = truth.copy()
        changed[test] = changed[test] * 3.0 + 7.0
        original = fold_search(frame, schema, truth, 2, TINY)(~test, test)
        perturbed = fold_search(frame, schema, changed, 2, TINY)(~test, test)
        np.testing.assert_array_equal(original, perturbed)

    def test_fold_search_builds_its_library_once_from_every_row(self) -> None:
        schema = flexfl_schema("comm_bytes_total", log_target=True)
        frame = load(FIXTURE, schema)
        schema = drop_constant_features(frame, schema)
        test = frame["dataset"].to_numpy() == "clf_a"
        seen: list[int] = []
        real = baselines.build_library

        def recording(*args: object, **kwargs: object) -> object:
            seen.append(len(next(iter(args[2].values()))))  # pyright: ignore[reportAttributeAccessIssue]
            return real(*args, **kwargs)  # pyright: ignore[reportArgumentType]

        with mock.patch.object(baselines, "build_library", side_effect=recording):
            fit = fold_search(frame, schema, target(frame, schema), 2, TINY)
            fit(~test, test)
            fit(~test, test)
        self.assertEqual(seen, [frame.height])

    def test_fold_search_searches_only_the_training_rows(self) -> None:
        schema = flexfl_schema("comm_bytes_total", log_target=True)
        frame = load(FIXTURE, schema)
        schema = drop_constant_features(frame, schema)
        truth = target(frame, schema)
        test = frame["dataset"].to_numpy() == "clf_a"
        recorded: list[tuple[np.ndarray, np.ndarray]] = []
        libraries: list[object] = []
        real_build = baselines.build_library
        real_search = baselines.search

        def build(*args: object, **kwargs: object) -> object:
            library = real_build(*args, **kwargs)  # pyright: ignore[reportArgumentType]
            libraries.append(library)
            return library

        def search(*args: object, **kwargs: object) -> object:
            recorded.append((args[0].matrix.copy(), args[1].copy()))  # pyright: ignore[reportAttributeAccessIssue]
            return real_search(*args, **kwargs)  # pyright: ignore[reportArgumentType]

        with mock.patch.object(baselines, "build_library", side_effect=build), mock.patch.object(
            baselines, "search", side_effect=search
        ):
            fold_search(frame, schema, truth, 2, TINY)(~test, test)
        np.testing.assert_array_equal(recorded[0][0], libraries[0].matrix[~test])  # pyright: ignore[reportAttributeAccessIssue]
        np.testing.assert_array_equal(recorded[0][1], truth[~test])

    def test_fold_search_stays_finite_when_a_feature_is_zero_only_on_held_out_rows(self) -> None:
        schema = flexfl_schema("comm_bytes_total", log_target=True)
        frame = load(FIXTURE, schema)
        schema = drop_constant_features(frame, schema)
        name = next(
            feature
            for feature in schema.features
            if np.all(frame[feature].to_numpy() > 0)
        )
        test = frame["dataset"].to_numpy() == "clf_a"
        test_expr = pl.col("dataset") == "clf_a"
        frame = frame.with_columns(pl.when(test_expr).then(0.0).otherwise(pl.col(name)).alias(name))
        columns = columns_as_arrays(frame, schema.features)
        libraries: list[Library] = []
        real = baselines.build_library

        def build(*args: object, **kwargs: object) -> Library:
            library = real(*args, **kwargs)  # pyright: ignore[reportArgumentType]
            libraries.append(library)
            return library

        with mock.patch.object(baselines, "build_library", side_effect=build):
            prediction = fold_search(frame, schema, target(frame, schema), 2, TINY)(~test, test)
        self.assertTrue(np.isfinite(prediction).all())
        with np.errstate(all="ignore"):
            undefined = [term.name for term in libraries[0].terms if not np.isfinite(term.evaluate(columns)).all()]
        self.assertEqual(undefined, [])

    def test_fold_search_scores_a_training_fold_with_constant_features(self) -> None:
        schema = flexfl_schema("comm_bytes_total", log_target=True)
        frame = load(FIXTURE, schema)
        schema = drop_constant_features(frame, schema)
        truth = target(frame, schema)
        train = np.arange(frame.height) == 0
        prediction = fold_search(frame, schema, truth, 2, TINY)(train, ~train)
        self.assertEqual(prediction.shape, (frame.height - 1,))
        self.assertTrue(np.isfinite(prediction).all())


class RankingHelpersTest(unittest.TestCase):
    def test_rank_correlation_is_undefined_without_ranking_information(self) -> None:
        rank = baselines._rank_correlation  # pyright: ignore[reportPrivateUsage]
        truth = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertTrue(np.isnan(rank(truth, np.zeros(4))))
        self.assertTrue(np.isnan(rank(np.full(4, 2.0), truth)))
        self.assertTrue(np.isnan(rank(truth[:1], truth[:1])))
        self.assertTrue(np.isnan(rank(truth, np.array([1.0, np.nan, 3.0, 4.0]))))
        self.assertEqual(rank(truth, -truth), -1.0)
        self.assertTrue(np.isnan(rank(truth, np.zeros(4), 0.0)))

    def test_spread_skips_undefined_folds(self) -> None:
        spread = baselines._spread  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(spread([float("nan"), 0.75, 0.25, 1.0]), (2.0 / 3.0, 0.75, 0.25))
        self.assertEqual(spread([float("nan"), float("nan")]), (None, None, None))

    def test_held_out_scores_rank_only_the_scored_rows(self) -> None:
        train = np.array([True, True, False, False, False, False, False, False])
        first = Fold(train, np.array([False, False, True, True, False, False, False, False]))
        second = Fold(train, np.array([False, False, False, False, True, True, False, False]))
        constant = Fold(train, np.array([False, False, False, False, False, False, True, True]))
        protocol = Protocol((first, second, constant))
        truth = np.array([1.0, 100.0, 2.0, 3.0, 4.0, 5.0, 7.0, 7.0])
        predicted = np.array([50.0, 0.0, 1.0, 2.0, 4.0, 3.0, 5.0, 5.0])
        scored = protocol.scored
        self.assertNotAlmostEqual(spearman(truth, predicted), spearman(truth[scored], predicted[scored]))
        row: dict[str, Any] = baselines._held_out_scores(  # pyright: ignore[reportPrivateUsage]
            "model", "protocol", truth, predicted, protocol
        )
        self.assertEqual(row["n"], 6)
        self.assertAlmostEqual(row["spearman"], spearman(truth[scored], predicted[scored]), places=12)
        self.assertAlmostEqual(row["auc"], median_split_auc(truth[scored], predicted[scored]), places=12)
        self.assertEqual(
            [row[column] for column in baselines.RANKING_COLUMNS[2:]], [0.0, 0.0, -1.0, 0.5, 0.5, 0.0]
        )

    def test_undefined_ranking_values_are_written_as_empty_cells(self) -> None:
        train = np.array([True, True, False, False])
        protocol = Protocol((Fold(train, np.array([False, False, True, True])),))
        row = baselines._held_out_scores(  # pyright: ignore[reportPrivateUsage]
            "model", "protocol", np.array([1.0, 2.0, 3.0, 3.0]), np.array([1.0, 2.0, 4.0, 5.0]), protocol
        )
        frame = pl.DataFrame(
            [{column: row[column] for column in baselines.RANKING_COLUMNS}],
            schema=dict.fromkeys(baselines.RANKING_COLUMNS, pl.Float64),
        )
        self.assertEqual(frame.write_csv().splitlines()[1], "," * (len(baselines.RANKING_COLUMNS) - 1))


class SplitsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.schema = flexfl_schema("comm_bytes_total")
        self.frame = load(FIXTURE, self.schema)

    def test_defaults_are_the_dataset_and_algorithm(self) -> None:
        resolved = resolve_splits(self.frame, self.schema, None)
        self.assertEqual(list(resolved), ["loo_dataset", "loo_model"])
        np.testing.assert_array_equal(resolved["loo_model"], self.frame["fl_algo"].to_numpy())

    def test_an_extra_split_is_added_and_an_identical_default_is_accepted(self) -> None:
        extra = np.where(self.frame["num_workers"].to_numpy() > 10, "big", "small")
        splits = {"loo_dataset": self.frame["dataset"].to_numpy(), "by_size": extra}
        self.assertEqual(list(resolve_splits(self.frame, self.schema, splits)), ["loo_dataset", "loo_model", "by_size"])

    def test_reserved_names_cannot_be_redefined(self) -> None:
        with self.assertRaisesRegex(ValueError, "reserved for the dataset grouping"):
            resolve_splits(self.frame, self.schema, {"loo_dataset": self.frame["fl_algo"].to_numpy()})
        with self.assertRaisesRegex(ValueError, "not a held-out split"):
            resolve_splits(self.frame, self.schema, {"in_sample": self.frame["dataset"].to_numpy()})

    def test_a_split_needs_one_label_per_row_and_two_groups(self) -> None:
        labels = self.frame["dataset"].to_numpy()
        with self.assertRaisesRegex(ValueError, "needs one label per loaded row"):
            resolve_splits(self.frame, self.schema, {"short": labels[:-1]})
        with self.assertRaisesRegex(ValueError, "needs at least two groups"):
            resolve_splits(self.frame, self.schema, {"one": np.full(self.frame.height, "x")})


class LoadExtraColumnsTest(unittest.TestCase):
    def test_extra_columns_are_kept_in_order_without_a_null_check(self) -> None:
        schema = flexfl_schema("comm_bytes_total")
        requested = ("pool_batches", "absent", "min_workers", "pool_batches", "comm_bytes_total")
        with tempfile.TemporaryDirectory() as directory:
            path = with_analytic_columns(Path(directory))
            frame = load(path, schema, extra_columns=requested)
            plain = load(path, schema)
        self.assertEqual(frame.columns, [*plain.columns, "pool_batches", "min_workers"])
        self.assertEqual(frame["pool_batches"].dtype, pl.Float64)
        self.assertEqual(frame["pool_batches"].null_count(), 12)
        self.assertTrue(frame.select(plain.columns).equals(plain))


class EpochPredictionsTest(unittest.TestCase):
    def test_predictions_are_floored_at_one_epoch_and_clipped_per_fold(self) -> None:
        schema = flexfl_schema("n_epochs")
        frame = load(FIXTURE, schema)
        truth = target(frame, schema)
        rows = frame.height
        report = SimpleNamespace(
            schema=drop_constant_features(frame, schema),
            equation=SimpleNamespace(n_terms=1, equation=SimpleNamespace(predict=lambda _columns: np.full(rows, -2.0))),
        )
        labels = frame["dataset"].to_numpy()
        cap = frame["epoch_cap"].to_numpy()
        expected = np.empty(rows)
        for _, train, test in leave_one_group_out(labels):
            expected[test] = np.minimum(max(1.0, float(truth[train].min())), cap[test])

        def negative(_train: np.ndarray, test: np.ndarray) -> np.ndarray:
            return np.full(int(test.sum()), -5.0)

        with mock.patch.object(baselines, "fold_search", return_value=negative) as called:
            predicted = epoch_predictions(report, frame, truth, {"loo_dataset": labels}, TINY)  # pyright: ignore[reportArgumentType]
        self.assertEqual(called.call_args.args[3], report.equation.n_terms)
        self.assertEqual(list(predicted), ["in_sample", "loo_dataset"])
        np.testing.assert_array_equal(predicted["in_sample"], np.ones(rows))
        np.testing.assert_array_equal(predicted["loo_dataset"], expected)

    def test_predictions_are_capped_at_each_row_epoch_cap(self) -> None:
        schema = flexfl_schema("n_epochs")
        frame = load(FIXTURE, schema)
        truth = target(frame, schema)
        rows = frame.height
        cap = frame["epoch_cap"].to_numpy()
        report = SimpleNamespace(
            schema=drop_constant_features(frame, schema),
            equation=SimpleNamespace(n_terms=1, equation=SimpleNamespace(predict=lambda _columns: np.full(rows, 1e6))),
        )
        labels = frame["dataset"].to_numpy()
        expected = np.empty(rows)
        for _, train, test in leave_one_group_out(labels):
            expected[test] = np.minimum(float(truth[train].max()), cap[test])

        def huge(_train: np.ndarray, test: np.ndarray) -> np.ndarray:
            return np.full(int(test.sum()), 1e6)

        with mock.patch.object(baselines, "fold_search", return_value=huge):
            predicted = epoch_predictions(report, frame, truth, {"loo_dataset": labels}, TINY)  # pyright: ignore[reportArgumentType]
        np.testing.assert_array_equal(predicted["in_sample"], cap)
        np.testing.assert_array_equal(predicted["loo_dataset"], expected)


class RunBaselinesTest(unittest.TestCase):
    def test_comm_bytes_without_the_analytic_columns(self) -> None:
        schema = flexfl_schema("comm_bytes_total")
        report = experiment.run_flexfl(
            FIXTURE,
            schema,
            TINY,
            effects_config=EffectsConfig({"comm_bytes_total": 0.1}, min_direction=0.15, min_frequency=0.5),
        )
        comparison = run_baselines(FIXTURE, schema, TINY, report=report)
        table = comparison.table
        e3 = report.equation
        self.assertEqual(cell(table, "E3 (fixed form)", "in_sample", "r2"), e3.in_sample["r2"])
        frame = load(FIXTURE, schema, extra_columns=ANALYTIC_COLUMNS)
        truth = target(frame, schema)
        features = columns_as_arrays(frame, report.schema.features)
        design = np.column_stack([features[name] for name in report.schema.features])
        per_fold = fold_search(frame, report.schema, truth, e3.n_terms, TINY)
        boosting = fold_boosting(design, truth, load_config().opaque)
        for protocol, labels in resolve_splits(frame, schema, None).items():
            self.assertEqual(cell(table, "E3 (fixed form)", protocol, "r2"), e3.cross_validated[protocol]["r2"])
            self.assertAlmostEqual(
                cell(table, "E3 (form per fold)", protocol, "r2"),
                score(truth, out_of_fold(per_fold, truth, labels)).r2,
                places=12,
            )
            self.assertAlmostEqual(
                cell(table, "GradientBoosting (50 stages)", protocol, "r2"),
                score(truth, out_of_fold(boosting, truth, labels)).r2,
                places=12,
            )
        self.assertEqual(
            table.columns,
            [
                "target",
                "model",
                "protocol",
                "r2",
                "mae",
                "spearman",
                "auc",
                "mean_fold_spearman",
                "median_fold_spearman",
                "min_fold_spearman",
                "mean_fold_auc",
                "median_fold_auc",
                "min_fold_auc",
                "n",
                "corpus_sha256",
            ],
        )
        self.assertEqual(models(table), E3 | LEARNED)
        self.assertEqual(table.height, 11)
        per_fold = table.filter(pl.col("model") == "E3 (form per fold)")
        self.assertEqual(set(per_fold["protocol"]), PROTOCOLS - {"in_sample"})
        self.assertEqual(set(table["corpus_sha256"]), {hashlib.sha256(FIXTURE.read_bytes()).hexdigest()[:12]})
        self.assertEqual(set(table["n"]), {24})
        self.assertAlmostEqual(cell(table, "mean", "in_sample", "r2"), 0.0, places=12)
        self.assertGreater(cell(table, "GradientBoosting (50 stages)", "in_sample", "r2"), 0.5)
        self.assertEqual(comparison.notes, (SKIPPED,))

    def test_ranking_columns_score_the_rows_r2_and_mae_score(self) -> None:
        schema = flexfl_schema("comm_bytes_total")
        report = experiment.run_flexfl(
            FIXTURE,
            schema,
            TINY,
            effects_config=EffectsConfig({"comm_bytes_total": 0.1}, min_direction=0.15, min_frequency=0.5),
        )
        table = run_baselines(FIXTURE, schema, TINY, report=report).table
        e3 = report.equation
        frame = load(FIXTURE, schema, extra_columns=ANALYTIC_COLUMNS)
        truth = target(frame, schema)
        fitted = e3.equation.predict(columns_as_arrays(frame, report.schema.features))
        self.assertEqual(score(truth, fitted).r2, e3.in_sample["r2"])
        self.assertEqual(cell(table, "E3 (fixed form)", "in_sample", "spearman"), spearman(truth, fitted))
        self.assertEqual(cell(table, "E3 (fixed form)", "in_sample", "auc"), median_split_auc(truth, fitted))
        self.assertIsNone(cell(table, "mean", "in_sample", "spearman"))
        self.assertEqual(cell(table, "mean", "in_sample", "auc"), 0.5)
        in_sample = table.filter(pl.col("protocol") == "in_sample")
        for column in baselines.RANKING_COLUMNS[2:]:
            self.assertEqual(in_sample[column].null_count(), in_sample.height)
        features = columns_as_arrays(frame, report.schema.features)
        design = np.column_stack([features[name] for name in report.schema.features])
        boosting = fold_boosting(design, truth, load_config().opaque)
        for protocol, labels in resolve_splits(frame, schema, None).items():
            path = e3.paths[protocol][e3.n_terms].predictions
            self.assertEqual(
                cell(table, "E3 (fixed form)", protocol, "spearman"), e3.cross_validated[protocol]["spearman"]
            )
            self.assertEqual(cell(table, "E3 (fixed form)", protocol, "auc"), median_split_auc(truth, path))
            folds = [test for _, _, test in leave_one_group_out(labels)]
            e3_spearmans = [spearman(truth[test], path[test]) for test in folds]
            e3_aucs = [median_split_auc(truth[test], path[test]) for test in folds]
            e3_row = table.filter(
                (pl.col("model") == "E3 (fixed form)") & (pl.col("protocol") == protocol)
            ).row(0, named=True)
            self.assertEqual([e3_row[column] is None for column in baselines.RANKING_COLUMNS[2:]], [False] * 6)
            self.assertAlmostEqual(e3_row["mean_fold_spearman"], float(np.mean(e3_spearmans)), places=12)
            self.assertAlmostEqual(e3_row["median_fold_spearman"], float(np.median(e3_spearmans)), places=12)
            self.assertAlmostEqual(e3_row["min_fold_spearman"], min(e3_spearmans), places=12)
            self.assertAlmostEqual(e3_row["mean_fold_auc"], float(np.mean(e3_aucs)), places=12)
            self.assertAlmostEqual(e3_row["median_fold_auc"], float(np.median(e3_aucs)), places=12)
            self.assertAlmostEqual(e3_row["min_fold_auc"], min(e3_aucs), places=12)
            mean_row = table.filter((pl.col("model") == "mean") & (pl.col("protocol") == protocol)).row(0, named=True)
            for column in baselines.RANKING_COLUMNS[2:5]:
                self.assertIsNone(mean_row[column])
            predicted = out_of_fold(boosting, truth, labels)
            aucs = [median_split_auc(truth[test], predicted[test]) for test in folds]
            defined = [value for value in aucs if not np.isnan(value)]
            spearmans = [spearman(truth[test], predicted[test]) for test in folds]
            row = table.filter(
                (pl.col("model") == "GradientBoosting (50 stages)") & (pl.col("protocol") == protocol)
            ).row(0, named=True)
            self.assertAlmostEqual(row["spearman"], spearman(truth, predicted), places=12)
            self.assertAlmostEqual(row["auc"], median_split_auc(truth, predicted), places=12)
            self.assertAlmostEqual(row["mean_fold_spearman"], float(np.mean(spearmans)), places=12)
            self.assertAlmostEqual(row["median_fold_spearman"], float(np.median(spearmans)), places=12)
            self.assertAlmostEqual(row["min_fold_spearman"], min(spearmans), places=12)
            if defined:
                self.assertAlmostEqual(row["mean_fold_auc"], float(np.mean(defined)), places=12)
                self.assertAlmostEqual(row["median_fold_auc"], float(np.median(defined)), places=12)
                self.assertAlmostEqual(row["min_fold_auc"], min(defined), places=12)
            else:
                self.assertIsNone(row["mean_fold_auc"])

    def test_comm_bytes_with_the_analytic_columns(self) -> None:
        schema = flexfl_schema("comm_bytes_total", log_target=True)
        with tempfile.TemporaryDirectory() as directory:
            path = with_analytic_columns(Path(directory))
            comparison = run_baselines(path, schema, TINY)
            frame = load(path, schema, extra_columns=("min_workers", "pool_batches", "n_epochs"))
            epochs_schema = flexfl_schema("n_epochs")
            epochs_report = experiment.run_flexfl(path, epochs_schema, TINY)
        table = comparison.table
        self.assertEqual(comparison.notes, ())
        self.assertEqual(models(table), E3 | LEARNED | ANALYTIC)
        self.assertEqual(table.height, 17)
        self.assertEqual(set(table["target"]), {"log1p(comm_bytes_total)"})
        expected = np.log1p(
            analytic_comm_bytes(
                frame["fl_algo"].to_numpy().astype(str),
                frame["n_epochs"].to_numpy(),
                frame["epoch_cap"].to_numpy(),
                frame["min_workers"].to_numpy(),
                frame["pool_batches"].to_numpy(),
                frame["total_parameters"].to_numpy(),
            )
        )
        truth = target(frame, schema)
        for protocol in PROTOCOLS:
            self.assertAlmostEqual(cell(table, ORACLE, protocol, "r2"), score(truth, expected).r2, places=12)
        epochs = epoch_predictions(
            epochs_report, frame, target(frame, epochs_schema), resolve_splits(frame, schema, None), TINY
        )
        self.assertEqual(set(epochs), PROTOCOLS)
        for protocol, predicted in epochs.items():
            bytes_predicted = analytic_comm_bytes(
                frame["fl_algo"].to_numpy().astype(str),
                predicted,
                frame["epoch_cap"].to_numpy(),
                frame["min_workers"].to_numpy(),
                frame["pool_batches"].to_numpy(),
                frame["total_parameters"].to_numpy(),
            )
            self.assertAlmostEqual(
                cell(table, PREDICTED, protocol, "r2"), score(truth, np.log1p(bytes_predicted)).r2, places=12
            )

    def test_a_row_without_an_analytic_input_skips_the_analytic_rows(self) -> None:
        for blank, note in (
            ("pool_batches", "analytic baseline skipped: 1 Centralized rows have no pool_batches"),
            ("min_workers", "analytic baseline skipped: 1 rows have no min_workers"),
            ("n_epochs", "analytic baseline skipped: 1 rows have no n_epochs"),
        ):
            with self.subTest(blank=blank), tempfile.TemporaryDirectory() as directory:
                path = with_analytic_columns(Path(directory), blank=blank)
                comparison = run_baselines(
                    path, flexfl_schema("comm_bytes_total"), TINY, report=raw_comm_report(path)
                )
                self.assertFalse(ANALYTIC & models(comparison.table))
                self.assertEqual(comparison.notes, (note,))

    def test_a_corpus_missing_one_analytic_column_names_it(self) -> None:
        schema = flexfl_schema("comm_bytes_total")
        for missing in ("pool_batches", "n_epochs"):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                path = with_analytic_columns(Path(directory))
                frame = pl.read_csv(path).select(pl.exclude(missing))
                frame.write_csv(path)
                comparison = run_baselines(path, schema, TINY, report=raw_comm_report(path))
                expected_note = (
                    f"analytic baseline skipped: the corpus has no {missing}; "
                    "re-assemble it with FlexFL's scripts/assemble_meta_dataset.py"
                )
                self.assertEqual(
                    comparison.notes,
                    (expected_note,),
                )
                self.assertFalse(ANALYTIC & models(comparison.table))

    def test_performance_has_no_analytic_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = with_analytic_columns(Path(directory))
            comparison = run_baselines(path, flexfl_schema("performance", "classification"), TINY)
        self.assertEqual(comparison.notes, ())
        self.assertEqual(models(comparison.table), E3 | LEARNED)
        self.assertEqual(set(comparison.table["n"]), {12})
        self.assertEqual(set(comparison.table["target"]), {"performance (classification)"})

    def test_an_extra_split_adds_rows_for_every_refitted_model(self) -> None:
        schema = flexfl_schema("comm_bytes_total")
        frame = load(FIXTURE, schema)
        workers = frame["num_workers"].to_numpy()
        halves = np.where(workers > np.median(workers), "big", "small")
        table = run_baselines(
            FIXTURE, schema, TINY, report=raw_comm_report(FIXTURE), splits={"by_size": halves}
        ).table
        self.assertEqual(models(table.filter(pl.col("protocol") == "by_size")), E3 | LEARNED)
        truth = target(frame, schema)
        self.assertAlmostEqual(
            cell(table, "mean", "by_size", "r2"),
            score(truth, out_of_fold(fold_mean(truth), truth, halves)).r2,
            places=12,
        )

    def test_the_predicted_analytic_row_uses_the_e3_epochs_per_protocol(self) -> None:
        schema = flexfl_schema("comm_bytes_total", log_target=True)
        with tempfile.TemporaryDirectory() as directory:
            path = with_analytic_columns(Path(directory))
            frame = load(path, schema, extra_columns=("min_workers", "pool_batches", "n_epochs"))
            n = frame.height
            predicted_epochs = {
                "in_sample": np.full(n, 2.0),
                "loo_dataset": np.full(n, 3.0),
                "loo_model": np.full(n, 4.0),
            }
            with mock.patch.object(baselines, "epoch_predictions", return_value=predicted_epochs):
                comparison = run_baselines(path, schema, TINY)
        truth = target(frame, schema)
        fl_algo = frame["fl_algo"].to_numpy().astype(str)
        epoch_cap = frame["epoch_cap"].to_numpy()
        workers = frame["min_workers"].to_numpy()
        pool_batches = frame["pool_batches"].to_numpy()
        total_parameters = frame["total_parameters"].to_numpy()
        for protocol, epochs in predicted_epochs.items():
            expected = score(
                truth,
                np.log1p(analytic_comm_bytes(fl_algo, epochs, epoch_cap, workers, pool_batches, total_parameters)),
            ).r2
            self.assertAlmostEqual(cell(comparison.table, PREDICTED, protocol, "r2"), expected, places=12)

    def test_run_baselines_forwards_the_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = with_analytic_columns(Path(directory))
            selection = dataclasses.replace(load_config().selection, delta=0.031)
            real = baselines.run_flexfl
            def fit_with_margin(
                path: str | Path,
                schema: Schema,
                config: Configuration | None = None,
                selection: SelectionConfig | None = None,
                name: str = "E3",
            ) -> experiment.FlexFLReport:
                return real(path, schema, config, selection, name, effects_config=RAW_COMM_EFFECTS)

            with mock.patch.object(baselines, "run_flexfl", side_effect=fit_with_margin) as called:
                run_baselines(path, flexfl_schema("comm_bytes_total"), TINY, selection, report=None)
        self.assertEqual([call.args[3] for call in called.call_args_list], [selection, selection])

    def test_a_row_without_one_algorithm_skips_the_analytic_rows(self) -> None:
        schema = flexfl_schema("comm_bytes_total")
        with tempfile.TemporaryDirectory() as directory:
            path = with_analytic_columns(Path(directory))
            frame = pl.read_csv(path)
            flags = [column for column in frame.columns if column.startswith("fl_algo_")]
            frame = frame.with_columns(
                [pl.when(pl.int_range(pl.len()) == 0).then(0).otherwise(pl.col(name)).alias(name) for name in flags]
            )
            frame.write_csv(path)
            comparison = run_baselines(path, schema, TINY, report=raw_comm_report(path))
        self.assertEqual(
            comparison.notes,
            ("analytic baseline skipped: a row does not mark exactly one fl_algo_* column",),
        )
        self.assertFalse(ANALYTIC & models(comparison.table))

    def test_a_report_for_other_rows_is_rejected(self) -> None:
        other = experiment.run_flexfl(FIXTURE, flexfl_schema("performance", "classification"), TINY)
        with self.assertRaisesRegex(ValueError, "the E3 fit scored 12 rows, the baselines load 24"):
            run_baselines(FIXTURE, flexfl_schema("comm_bytes_total"), TINY, report=other)

    def test_corpus_digest_is_the_sha256_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "abc.csv"
            path.write_bytes(b"abc")
            self.assertEqual(corpus_digest(path), "ba7816bf8f01")
            path.write_bytes(b"abd")
            self.assertNotEqual(corpus_digest(path), "ba7816bf8f01")


class BaselinesCliTest(unittest.TestCase):
    def run_cli(self, out: Path, *flags: str, data: Path = FIXTURE) -> tuple[str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        argv = [
            "--target", "comm_bytes_total", "--data", str(data), "--output", str(out), "--quiet",
            "--effects.decile_margin", '{"comm_bytes_total":0.1}',
        ]
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main([*argv, *TINY_FLAGS, *flags])
        self.assertEqual(code, 0)
        return stdout.getvalue(), stderr.getvalue()

    def test_writes_the_comparison_and_the_notes_beside_the_equation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            stdout, stderr = self.run_cli(out, "--baselines")
            folder = out / "flexfl" / "comm_bytes_total"
            table = pl.read_csv(folder / "baseline_comparison.csv")
            notes = (folder / "baseline_notes.txt").read_text(encoding="utf-8")
        self.assertEqual(models(table), E3 | LEARNED)
        self.assertEqual(notes, SKIPPED + "\n")
        self.assertIn("baselines written to", stdout)
        self.assertIn(SKIPPED, stderr)

    def test_writes_an_empty_notes_file_when_nothing_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            data = with_analytic_columns(Path(directory))
            _, stderr = self.run_cli(out, "--baselines", data=data)
            folder = out / "flexfl" / "comm_bytes_total"
            table = pl.read_csv(folder / "baseline_comparison.csv")
            notes = (folder / "baseline_notes.txt").read_text(encoding="utf-8")
        self.assertEqual(notes, "")
        self.assertTrue({ORACLE, PREDICTED} <= models(table))
        self.assertNotIn("skipped", stderr)

    def test_the_reported_time_includes_the_baselines(self) -> None:
        clock = {"now": 0.0}

        def slow(*_args: object, **_kwargs: object) -> BaselineComparison:
            clock["now"] += 100.0
            return BaselineComparison(pl.DataFrame({"model": ["mean"]}), ())

        timer = SimpleNamespace(perf_counter=lambda: clock["now"])
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            cli, "run_baselines", side_effect=slow
        ), mock.patch.object(cli, "time", timer):
            stdout, _ = self.run_cli(Path(directory), "--baselines")
        self.assertIn("completed in 100.0s", stdout)

    def test_forwards_the_configuration_and_the_fitted_report(self) -> None:
        comparison = BaselineComparison(pl.DataFrame({"model": ["mean"]}), ())
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            cli, "run_baselines", return_value=comparison
        ) as called:
            self.run_cli(Path(directory), "--baselines", "--opaque.boosting_stages", "7", "--selection.delta", "0.031")
        called.assert_called_once()
        args, kwargs = called.call_args
        self.assertEqual(args[0], str(FIXTURE))
        self.assertEqual(args[1].target_column, "comm_bytes_total")
        self.assertEqual(args[2].max_terms, 2)
        self.assertEqual(args[3].delta, 0.031)
        self.assertEqual(getattr(args[4], "boosting_stages", None), 7)
        self.assertIsInstance(kwargs["report"], experiment.FlexFLReport)

    def test_the_flag_is_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(cli, "run_baselines") as called:
            out = Path(directory)
            self.run_cli(out)
            self.assertFalse((out / "flexfl" / "comm_bytes_total" / "baseline_comparison.csv").exists())
        called.assert_not_called()

    def test_the_mcc_target_rejects_the_flag(self) -> None:
        for flags in (["--baselines"], ["--target", "mcc", "--baselines"]):
            stderr = io.StringIO()
            with self.subTest(flags=flags), redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                cli.main(flags)
            self.assertEqual(error.exception.code, 2)
            self.assertIn("--baselines applies only to a FlexFL --target", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
