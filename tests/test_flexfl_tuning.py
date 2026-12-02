"""The tuned GradientBoosting baseline: its inner folds, its grid search and its rows."""

from __future__ import annotations

import copy
import dataclasses
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
from sklearn.ensemble import GradientBoostingRegressor

from ml_meta_perf import cli, experiment, flexfl_baselines
from ml_meta_perf.config import DEFAULT_CONFIG_PATH, BoostingTuningConfig, load_config, parse_config
from ml_meta_perf.data import columns_as_arrays, flexfl_schema, groups, load, target
from ml_meta_perf.flexfl_baselines import (
    ANALYTIC_COLUMNS,
    TUNED,
    WORKER_TEST_RANGE,
    WORKER_TRAIN_MAX,
    BaselineComparison,
    Fold,
    TunedChoice,
    extrapolation_protocols,
    fold_tuned_boosting,
    grouped,
    inner_groups,
    inner_workers,
    run_baselines,
    tune_boosting,
)
from ml_meta_perf.opaque import SEED
from ml_meta_perf.stats import r2_score
from ml_meta_perf.validate import score
from tests.test_flexfl_extrapolation import DEFAULT, NEW, with_extrapolation_rows
from tests.test_flexfl_schema import FIXTURE, TINY, TINY_FLAGS

GRID = BoostingTuningConfig(n_estimators=(2, 5), learning_rate=(0.1, 0.5), max_depth=(1, 2), worker_cut=12.0)
TUNING_COLUMNS = [
    "target",
    "protocol",
    "fold",
    "n_train",
    "n_test",
    "inner_folds",
    "n_estimators",
    "learning_rate",
    "max_depth",
    "inner_r2",
    "tune_seconds",
    "refit_seconds",
    "reused_from",
    "corpus_sha256",
]


def synthetic(rows: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    generator = np.random.default_rng(3)
    design = generator.normal(size=(rows, 3))
    truth = design[:, 0] ** 2 + 0.5 * design[:, 1] + generator.normal(scale=0.1, size=rows)
    labels = np.repeat(np.array(["a", "b", "c", "d"]), rows // 4)
    return design, truth, labels


def brute_force(design: np.ndarray, truth: np.ndarray, inner: tuple[Fold, ...]) -> tuple[int, float, int]:
    observed = np.concatenate([truth[fold.test] for fold in inner])
    scored = []
    for count in GRID.n_estimators:
        for rate in GRID.learning_rate:
            for depth in GRID.max_depth:
                pooled = []
                for fold in inner:
                    model = GradientBoostingRegressor(
                        n_estimators=count, learning_rate=rate, max_depth=depth, random_state=SEED
                    ).fit(design[fold.train], truth[fold.train])
                    low, high = truth[fold.train].min(), truth[fold.train].max()
                    pooled.append(np.clip(model.predict(design[fold.test]), low, high))
                scored.append(((count, rate, depth), r2_score(observed, np.concatenate(pooled))))
    return max(scored, key=lambda candidate: candidate[1])[0]


class InnerFoldsTest(unittest.TestCase):
    def test_inner_groups_leave_out_each_training_group_in_turn(self) -> None:
        labels = np.array(["a", "a", "b", "b", "c", "c"])
        train = np.array([True, True, True, True, False, False])
        inner = inner_groups(labels, train)
        self.assertEqual([fold.name for fold in inner], ["a", "b"])
        np.testing.assert_array_equal(inner[0].train, [False, False, True, True, False, False])
        np.testing.assert_array_equal(inner[0].test, [True, True, False, False, False, False])
        np.testing.assert_array_equal(inner[1].train, [True, True, False, False, False, False])

    def test_a_single_training_group_has_no_inner_folds(self) -> None:
        labels = np.array(["a", "a", "b"])
        self.assertEqual(inner_groups(labels, np.array([True, True, False])), ())

    def test_inner_workers_validates_above_the_cut_within_the_training_rows(self) -> None:
        workers = np.array([6.0, 12.0, 14.0, 34.0, 40.0])
        train = np.array([True, True, True, True, False])
        (fold,) = inner_workers(workers, 12.0, train)
        np.testing.assert_array_equal(fold.train, [True, True, False, False, False])
        np.testing.assert_array_equal(fold.test, [False, False, True, True, False])
        self.assertEqual(fold.name, "> 12 workers")

    def test_inner_workers_has_no_fold_when_a_side_is_empty(self) -> None:
        workers = np.array([6.0, 8.0, 40.0])
        self.assertEqual(inner_workers(workers, 12.0, np.array([True, True, False])), ())

    def test_grouped_and_the_extrapolation_protocols_carry_their_inner_split(self) -> None:
        labels = np.array(["a", "a", "b", "b", "c", "c"])
        protocol = grouped(labels)
        assert protocol.inner is not None
        self.assertEqual([fold.name for fold in protocol.folds], ["a", "b", "c"])
        self.assertEqual([fold.name for fold in protocol.inner(protocol.folds[0].train)], ["b", "c"])
        frame = pl.DataFrame(
            {"num_workers": [6.0, 8.0, 20.0, 34.0, 36.0, 56.0], "strategy": ["iid", "non_iid", "dirichlet"] * 2}
        )
        with_cut, _ = extrapolation_protocols(frame, worker_cut=8.0)
        without_cut, _ = extrapolation_protocols(frame)
        workers = with_cut["extrapolate_workers"]
        assert workers.inner is not None
        (inner,) = workers.inner(workers.folds[0].train)
        np.testing.assert_array_equal(inner.test, [False, False, True, True, False, False])
        self.assertIs(with_cut["extrapolate_workers_unclipped"].inner, workers.inner)
        self.assertIsNone(without_cut["extrapolate_workers"].inner)
        distribution = with_cut["holdout_iid"]
        assert distribution.inner is not None
        self.assertEqual(
            [fold.name for fold in distribution.inner(distribution.folds[0].train)], ["dirichlet", "non_iid"]
        )


class TuneBoostingTest(unittest.TestCase):
    def test_chooses_the_grid_point_with_the_best_pooled_inner_r2(self) -> None:
        design, truth, labels = synthetic()
        inner = inner_groups(labels, np.ones(truth.shape[0], dtype=bool))
        chosen, r2 = tune_boosting(design, truth, inner, GRID)
        self.assertEqual(chosen, brute_force(design, truth, inner))
        self.assertGreater(r2, 0.0)

    def test_the_choice_does_not_depend_on_the_jobs(self) -> None:
        design, truth, labels = synthetic()
        inner = inner_groups(labels, np.ones(truth.shape[0], dtype=bool))
        self.assertEqual(tune_boosting(design, truth, inner, GRID, jobs=2), tune_boosting(design, truth, inner, GRID))

    def test_ties_go_to_the_fewest_stages_lowest_rate_and_shallowest_depth(self) -> None:
        design, _, labels = synthetic()
        truth = np.ones(design.shape[0])
        inner = inner_groups(labels, np.ones(truth.shape[0], dtype=bool))
        self.assertEqual(tune_boosting(design, truth, inner, GRID), ((2, 0.1, 1), 0.0))

    def test_ties_rank_stages_before_the_learning_rate_and_the_rate_before_the_depth(self) -> None:
        design, truth, labels = synthetic()
        inner = inner_groups(labels, np.ones(truth.shape[0], dtype=bool))

        def code(count: int, rate: float, depth: int) -> float:
            return count * 1000.0 + depth * 100.0 + rate * 10.0

        def staged(
            _design: np.ndarray, _truth: np.ndarray, fold: Fold, counts: tuple[int, ...], rate: float, depth: int
        ) -> np.ndarray:
            return np.array([np.full(int(fold.test.sum()), code(count, rate, depth)) for count in counts])

        for tied, winner in (
            (((2, 0.5, 1), (5, 0.1, 1)), (2, 0.5, 1)),
            (((2, 0.1, 2), (2, 0.5, 1)), (2, 0.1, 2)),
        ):
            scores = {code(*point): 0.9 for point in tied}

            def scorer(_observed: np.ndarray, predicted: np.ndarray, scores: dict[float, float] = scores) -> float:
                return scores.get(float(predicted[0]), 0.0)

            with (
                self.subTest(tied=tied),
                mock.patch.object(flexfl_baselines, "_staged", staged),
                mock.patch.object(flexfl_baselines, "r2_score", scorer),
            ):
                self.assertEqual(tune_boosting(design, truth, inner, GRID), (winner, 0.9))

    def test_only_the_grid_stage_counts_are_kept(self) -> None:
        design, truth, labels = synthetic()
        (fold, *_) = inner_groups(labels, np.ones(truth.shape[0], dtype=bool))
        staged = flexfl_baselines._staged(design, truth, fold, (2, 5), 0.1, 1)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(staged.shape, (2, int(fold.test.sum())))
        model = GradientBoostingRegressor(n_estimators=5, learning_rate=0.1, max_depth=1, random_state=SEED)
        every = list(model.fit(design[fold.train], truth[fold.train]).staged_predict(design[fold.test]))
        low, high = truth[fold.train].min(), truth[fold.train].max()
        np.testing.assert_array_equal(staged, np.clip(np.array([every[1], every[4]]), low, high))

    def test_inner_predictions_are_clipped_to_the_inner_training_range(self) -> None:
        corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        design = np.repeat(corners, 5, axis=0)
        truth = np.repeat(np.array([0.0, 1.0, 1.0, 1.0, 0.0]), 5)
        train = np.repeat(np.array([True, True, True, False, False]), 5)
        grid = BoostingTuningConfig((50,), (1.0,), (1,), 20.0)
        _, r2 = tune_boosting(design, truth, (Fold(train, ~train),), grid)
        self.assertAlmostEqual(r2, 1.0, places=6)

    def test_without_inner_folds_it_refuses(self) -> None:
        design, truth, _ = synthetic()
        with self.assertRaisesRegex(ValueError, "at least one inner fold"):
            tune_boosting(design, truth, (), GRID)

    def test_the_tuned_fit_sees_only_the_training_rows(self) -> None:
        design, truth, labels = synthetic()
        train = labels != "d"
        seen: list[np.ndarray] = []

        def inner(rows: np.ndarray) -> tuple[Fold, ...]:
            seen.append(rows.copy())
            return inner_groups(labels, rows)

        choices: list[TunedChoice] = []
        predicted = fold_tuned_boosting(design, truth, GRID, inner, choices)(train, ~train)
        changed = truth.copy()
        changed[~train] += 100.0
        again = fold_tuned_boosting(design, changed, GRID, inner, [])(train, ~train)
        np.testing.assert_array_equal(again, predicted)
        np.testing.assert_array_equal(seen[0], train)
        (choice,) = choices
        self.assertEqual(choice.inner_folds, 3)
        (count, rate, depth), r2 = tune_boosting(design, truth, inner_groups(labels, train), GRID)
        self.assertEqual(
            (choice.n_estimators, choice.learning_rate, choice.max_depth, choice.inner_r2), (count, rate, depth, r2)
        )
        expected = GradientBoostingRegressor(
            n_estimators=count, learning_rate=rate, max_depth=depth, random_state=SEED
        ).fit(design[train], truth[train])
        np.testing.assert_array_equal(predicted, expected.predict(design[~train]))


class RunBaselinesTuningTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = with_extrapolation_rows(FIXTURE, Path(self.directory.name))
        self.schema = flexfl_schema("comm_bytes_total", log_target=True)
        self.report = experiment.run_flexfl(self.path, self.schema, TINY)

    def test_every_protocol_gets_a_tuned_row_and_a_tuning_row_per_fold(self) -> None:
        plain = run_baselines(self.path, self.schema, TINY, report=self.report, extrapolation=True)
        tuned = run_baselines(self.path, self.schema, TINY, report=self.report, extrapolation=True, tuning=GRID)
        self.assertIsNone(plain.tuning)
        rows = tuned.table.filter(pl.col("model") == TUNED)
        self.assertEqual(set(rows["protocol"]), DEFAULT | NEW)
        self.assertTrue(tuned.table.filter(pl.col("model") != TUNED).equals(plain.table))
        log = tuned.tuning
        assert log is not None
        self.assertEqual(log.columns, TUNING_COLUMNS)
        self.assertEqual(set(log["corpus_sha256"]), set(plain.table["corpus_sha256"]))
        per_protocol = dict(log.group_by("protocol").len().iter_rows())
        self.assertEqual(per_protocol["in_sample"], 1)
        self.assertEqual(per_protocol["loo_model"], 4)
        self.assertEqual(per_protocol["loo_distribution"], 3)
        self.assertEqual(per_protocol["extrapolate_workers"], 1)
        twin = log.filter(pl.col("protocol") == "extrapolate_workers_unclipped").row(0, named=True)
        self.assertEqual(twin["reused_from"], "extrapolate_workers")
        self.assertEqual((twin["tune_seconds"], twin["refit_seconds"]), (0.0, 0.0))
        holdout = log.filter(pl.col("protocol") == "holdout_iid").row(0, named=True)
        self.assertEqual((holdout["fold"], holdout["reused_from"]), ("iid", "loo_distribution"))
        workers = log.filter(pl.col("protocol") == "extrapolate_workers").row(0, named=True)
        self.assertEqual((workers["fold"], workers["n_test"], workers["inner_folds"]), ("36 to 56 workers", 12, 1))
        self.assertGreater(workers["tune_seconds"], 0.0)
        fitted = log.filter(pl.col("reused_from") == "")
        self.assertTrue(set(fitted["n_estimators"]) <= set(GRID.n_estimators))
        self.assertTrue(set(fitted["max_depth"]) <= set(GRID.max_depth))

    def test_the_in_sample_row_chooses_on_every_dataset_and_refits_on_every_row(self) -> None:
        tuned = run_baselines(self.path, self.schema, TINY, report=self.report, tuning=GRID)
        frame = load(self.path, self.schema, extra_columns=ANALYTIC_COLUMNS, label_columns=("strategy",))
        truth = target(frame, self.schema)
        features = columns_as_arrays(frame, self.report.schema.features)
        design = np.column_stack([features[name] for name in self.report.schema.features])
        datasets = groups(frame, self.schema.dataset_column)
        every = np.ones(truth.shape[0], dtype=bool)
        (count, rate, depth), r2 = tune_boosting(design, truth, inner_groups(datasets, every), GRID)
        log = tuned.tuning
        assert log is not None
        row = log.filter(pl.col("protocol") == "in_sample").row(0, named=True)
        self.assertEqual(
            (row["fold"], row["n_train"], row["inner_folds"]), ("all", truth.shape[0], np.unique(datasets).size)
        )
        self.assertEqual((row["n_estimators"], row["learning_rate"], row["max_depth"]), (count, rate, depth))
        self.assertAlmostEqual(row["inner_r2"], r2, places=12)
        model = GradientBoostingRegressor(n_estimators=count, learning_rate=rate, max_depth=depth, random_state=SEED)
        expected = score(truth, np.asarray(model.fit(design, truth).predict(design))).r2
        in_sample = tuned.table.filter((pl.col("model") == TUNED) & (pl.col("protocol") == "in_sample"))
        self.assertAlmostEqual(in_sample["r2"][0], expected, places=12)

    def test_the_tuned_held_out_rows_score_an_independent_nested_fit(self) -> None:
        tuned = run_baselines(self.path, self.schema, TINY, report=self.report, extrapolation=True, tuning=GRID)
        frame = load(self.path, self.schema, extra_columns=ANALYTIC_COLUMNS, label_columns=("strategy",))
        truth = target(frame, self.schema)
        features = columns_as_arrays(frame, self.report.schema.features)
        design = np.column_stack([features[name] for name in self.report.schema.features])

        def nested(train: np.ndarray, test: np.ndarray, inner: tuple[Fold, ...], clip: bool) -> np.ndarray:
            (count, rate, depth), _ = tune_boosting(design, truth, inner, GRID)
            model = GradientBoostingRegressor(
                n_estimators=count, learning_rate=rate, max_depth=depth, random_state=SEED
            )
            predicted = np.asarray(model.fit(design[train], truth[train]).predict(design[test]))
            return np.clip(predicted, truth[train].min(), truth[train].max()) if clip else predicted

        algorithms = groups(frame, self.schema.model_column)
        by_algorithm = np.full_like(truth, np.nan)
        for name in np.unique(algorithms):
            test = algorithms == name
            by_algorithm[test] = nested(~test, test, inner_groups(algorithms, ~test), clip=True)
        workers = frame["num_workers"].to_numpy().astype(np.float64)
        low, high = WORKER_TEST_RANGE
        train, test = workers <= WORKER_TRAIN_MAX, (workers >= low) & (workers <= high)
        unclipped = nested(train, test, inner_workers(workers, GRID.worker_cut, train), clip=False)
        for protocol, observed, predicted in (
            ("loo_model", truth, by_algorithm),
            ("extrapolate_workers_unclipped", truth[test], unclipped),
        ):
            expected = score(observed, predicted)
            row = tuned.table.filter((pl.col("model") == TUNED) & (pl.col("protocol") == protocol)).row(0, named=True)
            with self.subTest(protocol=protocol):
                self.assertAlmostEqual(row["r2"], expected.r2, places=12)
                self.assertAlmostEqual(row["mae"], expected.mae, places=12)

    def test_run_baselines_hands_the_jobs_to_every_inner_fit(self) -> None:
        seen: list[int] = []
        parallel = flexfl_baselines.Parallel

        def recording(n_jobs: int) -> object:
            seen.append(n_jobs)
            return parallel(n_jobs=1)

        with mock.patch.object(flexfl_baselines, "Parallel", recording):
            run_baselines(self.path, self.schema, TINY, report=self.report, tuning=GRID, jobs=3)
        self.assertGreater(len(seen), 1)
        self.assertEqual(set(seen), {3})

    def test_equally_named_folds_of_two_splits_are_fitted_separately(self) -> None:
        rows = int(self.report.equation.in_sample["n"])
        names = np.array(["x", "y", "z"])
        thirds, shifted = names[np.arange(rows) % 3], names[(np.arange(rows) + 1) % 3]
        splits = {"by_third": thirds, "shifted": shifted}
        both = run_baselines(self.path, self.schema, TINY, report=self.report, splits=splits, tuning=GRID)
        alone = run_baselines(
            self.path, self.schema, TINY, report=self.report, splits={"shifted": shifted}, tuning=GRID
        )
        log = both.tuning
        assert log is not None
        self.assertEqual(log.filter(pl.col("protocol") == "shifted")["reused_from"].to_list(), ["", "", ""])

        def tuned_scores(comparison: BaselineComparison) -> tuple[object, ...]:
            rows = comparison.table.filter((pl.col("model") == TUNED) & (pl.col("protocol") == "shifted"))
            return rows.select("r2", "mae").row(0)

        self.assertEqual(tuned_scores(both), tuned_scores(alone))

    def test_an_extra_split_tunes_on_its_own_labels(self) -> None:
        rows = int(self.report.equation.in_sample["n"])
        thirds = np.array(["x", "y", "z"])[np.arange(rows) % 3]
        tuned = run_baselines(
            self.path, self.schema, TINY, report=self.report, splits={"by_third": thirds}, tuning=GRID
        )
        log = tuned.tuning
        assert log is not None
        split = log.filter(pl.col("protocol") == "by_third")
        self.assertEqual(split["fold"].to_list(), ["x", "y", "z"])
        self.assertEqual(set(split["inner_folds"]), {2})
        self.assertEqual(tuned.table.filter((pl.col("model") == TUNED) & (pl.col("protocol") == "by_third")).height, 1)

    def test_a_protocol_without_an_inner_split_is_skipped_with_a_note(self) -> None:
        halves = np.repeat(np.array(["low", "high"]), int(self.report.equation.in_sample["n"]) // 2)
        tuned = run_baselines(self.path, self.schema, TINY, report=self.report, splits={"by_size": halves}, tuning=GRID)
        self.assertEqual(tuned.table.filter((pl.col("model") == TUNED) & (pl.col("protocol") == "by_size")).height, 0)
        self.assertIn(f"{TUNED} skipped for by_size: a training fold has no inner split to tune on", tuned.notes)


class TuningCliTest(unittest.TestCase):
    def run_cli(self, *flags: str, out: Path) -> None:
        argv = [
            "--target",
            "comm_bytes_total",
            "--data",
            str(FIXTURE),
            "--quiet",
            "--output",
            str(out),
            "--effects.decile_margin",
            '{"comm_bytes_total":0.1}',
        ]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main([*argv, *TINY_FLAGS, *flags]), 0)

    def test_the_flag_forwards_the_configured_grid_and_the_jobs(self) -> None:
        comparison = BaselineComparison(pl.DataFrame({"model": ["mean"]}), ())
        cases = ((("--tune-boosting", "--jobs", "3"), load_config().boosting_tuning, 3), (("--baselines",), None, 1))
        for flags, tuning, jobs in cases:
            with (
                self.subTest(flags=flags),
                tempfile.TemporaryDirectory() as directory,
                mock.patch.object(cli, "run_baselines", return_value=comparison) as called,
            ):
                self.run_cli(*flags, out=Path(directory))
            self.assertEqual(called.call_args.kwargs["tuning"], tuning)
            self.assertEqual(called.call_args.kwargs["jobs"], jobs)

    def test_an_overridden_grid_is_forwarded_as_given(self) -> None:
        comparison = BaselineComparison(pl.DataFrame({"model": ["mean"]}), ())
        overrides = (
            "--boosting_tuning.n_estimators",
            "[3, 7]",
            "--boosting_tuning.learning_rate",
            "[0.2]",
            "--boosting_tuning.max_depth",
            "[4]",
            "--boosting_tuning.worker_cut",
            "12",
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(cli, "run_baselines", return_value=comparison) as called,
        ):
            self.run_cli("--tune-boosting", *overrides, out=Path(directory))
        self.assertEqual(called.call_args.kwargs["tuning"], BoostingTuningConfig((3, 7), (0.2,), (4,), 12.0))

    def test_writes_the_tuning_table_beside_the_comparison(self) -> None:
        log = pl.DataFrame({"protocol": ["loo_model"], "n_estimators": [50]})
        comparison = BaselineComparison(pl.DataFrame({"model": ["mean"]}), (), log)
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(cli, "run_baselines", return_value=comparison),
        ):
            self.run_cli("--tune-boosting", out=Path(directory))
            folder = Path(directory) / "flexfl" / "comm_bytes_total"
            self.assertTrue((folder / "baseline_tuning.csv").is_file())
            self.assertTrue(pl.read_csv(folder / "baseline_tuning.csv").equals(log))
            self.assertTrue((folder / "baseline_comparison.csv").is_file())

    def test_without_the_flag_no_tuning_table_is_written(self) -> None:
        comparison = BaselineComparison(pl.DataFrame({"model": ["mean"]}), ())
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(cli, "run_baselines", return_value=comparison),
        ):
            self.run_cli("--baselines", out=Path(directory))
            self.assertFalse((Path(directory) / "flexfl" / "comm_bytes_total" / "baseline_tuning.csv").exists())

    def test_a_run_without_the_flag_removes_an_earlier_tuning_table(self) -> None:
        log = pl.DataFrame({"protocol": ["loo_model"], "n_estimators": [50]})
        tuned = BaselineComparison(pl.DataFrame({"model": ["mean"]}), (), log)
        plain = BaselineComparison(pl.DataFrame({"model": ["mean"]}), ())
        with tempfile.TemporaryDirectory() as directory:
            for flag, comparison in (("--tune-boosting", tuned), ("--baselines", plain)):
                with mock.patch.object(cli, "run_baselines", return_value=comparison):
                    self.run_cli(flag, out=Path(directory))
            folder = Path(directory) / "flexfl" / "comm_bytes_total"
            self.assertTrue((folder / "baseline_comparison.csv").is_file())
            self.assertFalse((folder / "baseline_tuning.csv").exists())

    def test_no_tables_writes_the_equation_but_no_csv(self) -> None:
        log = pl.DataFrame({"protocol": ["loo_model"], "n_estimators": [50]})
        comparison = BaselineComparison(pl.DataFrame({"model": ["mean"]}), ("a note",), log)
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(cli, "run_baselines", return_value=comparison),
        ):
            self.run_cli("--tune-boosting", "--no-tables", out=Path(directory))
            folder = Path(directory) / "flexfl" / "comm_bytes_total"
            self.assertEqual(
                sorted(path.name for path in folder.iterdir()), ["baseline_notes.txt", "equation.json", "equation.txt"]
            )

    def test_the_mcc_target_and_a_jobs_below_one_are_rejected(self) -> None:
        for argv, message in (
            (["--tune-boosting"], "--tune-boosting applies only to a FlexFL --target"),
            (
                ["--target", "comm_bytes_total", "--data", str(FIXTURE), "--jobs", "0"],
                "--jobs must be at least 1, got 0",
            ),
        ):
            stderr = io.StringIO()
            with self.subTest(argv=argv), redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                cli.main(argv)
            self.assertEqual(error.exception.code, 2)
            self.assertIn(message, stderr.getvalue())


class BoostingTuningConfigTest(unittest.TestCase):
    def test_the_study_file_holds_the_grid_fixed_before_the_run(self) -> None:
        self.assertEqual(
            load_config().boosting_tuning,
            BoostingTuningConfig((50, 100, 200, 500, 1000), (0.03, 0.1, 0.3), (2, 3, 5), 20.0),
        )

    def test_an_empty_or_unordered_grid_is_rejected(self) -> None:
        for field, values, message in (
            ("n_estimators", (), "n_estimators needs at least one positive value"),
            ("learning_rate", (0.3, 0.1), "learning_rate must be strictly increasing"),
            ("max_depth", (0, 2), "max_depth needs at least one positive value"),
            ("worker_cut", float("nan"), "worker_cut must be finite"),
            ("learning_rate", (0.0, 0.1), "learning_rate needs at least one positive value"),
            ("learning_rate", (-0.1,), "learning_rate needs at least one positive value"),
            ("learning_rate", (0.1, float("nan")), "learning_rate must be finite"),
            ("learning_rate", (0.1, float("inf")), "learning_rate must be finite"),
            ("n_estimators", (50.5,), "n_estimators must hold whole numbers"),
            ("max_depth", (True, 3), "max_depth must hold whole numbers"),
        ):
            valid = BoostingTuningConfig((50,), (0.1,), (3,), 20.0)
            with self.subTest(field=field, values=values), self.assertRaisesRegex(ValueError, message):
                dataclasses.replace(valid, **{field: values})

    def test_the_study_file_may_not_hold_fractional_or_boolean_counts(self) -> None:
        payload = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        for field, values, message in (
            ("n_estimators", [1.9, 100], "n_estimators must hold whole numbers"),
            ("max_depth", [True, 3], "max_depth must hold whole numbers"),
        ):
            changed = copy.deepcopy(payload)
            changed["boosting_tuning"][field] = values
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                parse_config(changed)


if __name__ == "__main__":
    unittest.main()
