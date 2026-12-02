"""The lookup baselines: the twin mean per cell and the log-workers line per group."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from ml_meta_perf import experiment
from ml_meta_perf.data import flexfl_schema, load, target
from ml_meta_perf.flexfl_baselines import (
    ANALYTIC_COLUMNS,
    TWIN_MEAN,
    WORKER_LINE,
    Fold,
    Protocol,
    extrapolation_protocols,
    fold_twin_mean,
    fold_worker_line,
    group_codes,
    held_out,
    lookup_rows,
    run_baselines,
)
from ml_meta_perf.validate import score
from tests.test_flexfl_baselines import cell, models
from tests.test_flexfl_extrapolation import STRATEGIES, with_extrapolation_rows
from tests.test_flexfl_schema import FIXTURE, TINY


class GroupCodesTest(unittest.TestCase):
    def test_rows_share_a_code_only_when_every_label_agrees(self) -> None:
        codes = group_codes(np.array(["a", "a", "b", "b", "a"]), np.array(["x", "y", "x", "x", "x"]))
        self.assertEqual(codes[0], codes[4])
        self.assertEqual(codes[2], codes[3])
        self.assertEqual(len({int(codes[0]), int(codes[1]), int(codes[2])}), 3)


class TwinMeanTest(unittest.TestCase):
    def test_a_held_out_run_gets_its_cell_training_mean_or_the_fold_mean(self) -> None:
        truth = np.array([1.0, 3.0, 10.0, 20.0, 40.0, 7.0])
        cells = np.array([0, 0, 1, 1, 0, 2])
        train = np.arange(6) < 4
        fallbacks: list[int] = []
        predicted = fold_twin_mean(cells, truth, fallbacks)(train, ~train)
        np.testing.assert_allclose(predicted, [2.0, 8.5])
        self.assertEqual(fallbacks, [1])

    def test_a_run_without_a_cell_is_never_a_twin(self) -> None:
        truth = np.array([1.0, 3.0, 100.0, 5.0, 7.0])
        cells = np.array([0, 0, -1, 0, -1])
        train = np.arange(5) < 3
        fallbacks: list[int] = []
        predicted = fold_twin_mean(cells, truth, fallbacks)(train, ~train)
        np.testing.assert_allclose(predicted, [2.0, 104.0 / 3.0])
        self.assertEqual(fallbacks, [1])

    def test_cells_that_are_all_missing_give_every_run_the_fold_mean(self) -> None:
        truth = np.array([1.0, 3.0, 5.0, 7.0])
        train = np.arange(4) < 2
        fallbacks: list[int] = []
        predicted = fold_twin_mean(np.full(4, -1), truth, fallbacks)(train, ~train)
        np.testing.assert_allclose(predicted, [2.0, 2.0])
        self.assertEqual(fallbacks, [2])


class LookupRowsTest(unittest.TestCase):
    def test_the_twin_mean_keeps_the_cells_of_one_dataset_and_algorithm_apart(self) -> None:
        frame = pl.DataFrame(
            {
                "combo": ["a", "a", "a", "b", "b", "b"],
                "dataset": ["d"] * 6,
                "fl_algo": ["CentralizedSync"] * 6,
                "strategy": list(STRATEGIES) * 2,
                "num_workers": [6.0] * 6,
            }
        )
        truth = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
        protocols, _ = extrapolation_protocols(frame)
        notes: list[str] = []
        table = pl.DataFrame(lookup_rows(frame, flexfl_schema("comm_bytes_total"), truth, protocols, notes))
        self.assertEqual(models(table), {TWIN_MEAN})
        self.assertEqual(cell(table, TWIN_MEAN, "loo_distribution", "n"), 6)
        self.assertAlmostEqual(cell(table, TWIN_MEAN, "loo_distribution", "mae"), 5.5, places=12)
        self.assertEqual(notes, [])

    def test_the_twin_mean_keeps_the_algorithms_of_one_cell_apart(self) -> None:
        frame = pl.DataFrame(
            {
                "combo": ["a"] * 6,
                "dataset": ["d"] * 6,
                "fl_algo": ["CentralizedSync"] * 3 + ["CentralizedAsync"] * 3,
                "strategy": list(STRATEGIES) * 2,
                "num_workers": [6.0] * 6,
            }
        )
        truth = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
        protocols, _ = extrapolation_protocols(frame)
        notes: list[str] = []
        table = pl.DataFrame(lookup_rows(frame, flexfl_schema("comm_bytes_total"), truth, protocols, notes))
        self.assertAlmostEqual(cell(table, TWIN_MEAN, "loo_distribution", "mae"), 5.5, places=12)
        self.assertEqual(notes, [])

    def test_a_null_or_blank_combo_falls_back_to_the_fold_mean_with_a_note(self) -> None:
        for blank in (None, "", "  "):
            with self.subTest(combo=blank):
                frame = pl.DataFrame(
                    {
                        "combo": ["a", "a", "a", blank, blank, blank],
                        "dataset": ["d"] * 6,
                        "fl_algo": ["CentralizedSync"] * 6,
                        "strategy": list(STRATEGIES) * 2,
                        "num_workers": [6.0] * 6,
                    }
                )
                truth = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
                protocols, _ = extrapolation_protocols(frame)
                notes: list[str] = []
                table = pl.DataFrame(lookup_rows(frame, flexfl_schema("comm_bytes_total"), truth, protocols, notes))
                self.assertEqual(cell(table, TWIN_MEAN, "loo_distribution", "n"), 6)
                self.assertAlmostEqual(cell(table, TWIN_MEAN, "loo_distribution", "mae"), 6.25, places=12)
                self.assertEqual(
                    notes,
                    [
                        f"{TWIN_MEAN}: 3 held-out runs have no combo or no training run of their cell and get "
                        "their fold's training mean"
                    ],
                )

    def test_a_null_or_blank_strategy_or_a_nonpositive_worker_count_falls_back_with_a_note(self) -> None:
        workers = np.array([6.0, 12.0, 0.0, 24.0, 36.0, 48.0])
        for blank in (None, "", "  "):
            with self.subTest(strategy=blank):
                frame = pl.DataFrame(
                    {
                        "combo": ["a", "b", "c", "d", "e", "f"],
                        "dataset": ["d"] * 6,
                        "fl_algo": ["CentralizedSync"] * 6,
                        "strategy": ["iid", "iid", "iid", blank, "iid", blank],
                        "num_workers": workers,
                    }
                )
                truth = 1.0 + 2.0 * np.log(np.where(workers > 0, workers, 1.0))
                truth[2], truth[3] = 1000.0, 500.0
                protocols, _ = extrapolation_protocols(frame)
                notes: list[str] = []
                table = pl.DataFrame(lookup_rows(frame, flexfl_schema("comm_bytes_total"), truth, protocols, notes))
                fold_mean = float(truth[:4].mean())
                self.assertEqual(cell(table, WORKER_LINE, "extrapolate_workers_unclipped", "n"), 2)
                self.assertAlmostEqual(
                    cell(table, WORKER_LINE, "extrapolate_workers_unclipped", "mae"),
                    abs(truth[5] - fold_mean) / 2.0,
                    places=12,
                )
                self.assertEqual(
                    notes,
                    [
                        f"{WORKER_LINE}: 0 held-out runs in groups with one training worker count get the "
                        "group's training mean, 1 with no strategy, a nonpositive num_workers or no training run "
                        "in their group the fold's training mean"
                    ],
                )


class WorkerLineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.workers = np.array([4.0, 8.0, 16.0, 4.0, 8.0, 10.0, 10.0, 32.0, 64.0, 20.0, 12.0])
        self.groups = np.array([0, 0, 0, 1, 1, 2, 2, 0, 1, 2, 3])
        log = np.log(self.workers)
        self.truth = np.select([self.groups == 0, self.groups == 1], [1.0 + 2.0 * log, 5.0 - log], default=np.nan)
        self.truth[[5, 6]] = [3.0, 5.0]
        self.truth[[9, 10]] = [9.0, 9.0]
        self.train = np.arange(11) < 7

    def test_each_group_gets_its_own_line_in_log_workers(self) -> None:
        fallbacks: list[tuple[int, int]] = []
        line = fold_worker_line(self.groups, self.workers, self.truth, fallbacks)
        predicted = line(self.train, ~self.train)
        expected = [1.0 + 2.0 * np.log(32.0), 5.0 - np.log(64.0), 4.0, float(self.truth[self.train].mean())]
        np.testing.assert_allclose(predicted, expected)
        self.assertEqual(fallbacks, [(1, 1)])

    def test_the_line_is_the_least_squares_fit_over_every_training_run(self) -> None:
        workers = np.array([2.0, 4.0, 4.0, 8.0, 16.0, 32.0])
        truth = np.array([1.0, 4.0, 2.0, 3.5, 7.0, 0.0])
        train = np.arange(6) < 5
        fallbacks: list[tuple[int, int]] = []
        predicted = fold_worker_line(np.zeros(6, dtype=np.int64), workers, truth, fallbacks)(train, ~train)
        slope, intercept = np.polyfit(np.log(workers[train]), truth[train], 1)
        np.testing.assert_allclose(predicted, [intercept + slope * np.log(32.0)])
        self.assertEqual(fallbacks, [(0, 0)])

    def test_groups_that_are_all_missing_give_every_run_the_fold_mean(self) -> None:
        workers = np.array([4.0, 8.0, 16.0, 32.0])
        truth = np.array([1.0, 3.0, 5.0, 7.0])
        train = np.arange(4) < 2
        fallbacks: list[tuple[int, int]] = []
        predicted = fold_worker_line(np.full(4, -1), workers, truth, fallbacks)(train, ~train)
        np.testing.assert_allclose(predicted, [2.0, 2.0])
        self.assertEqual(fallbacks, [(0, 2)])

    def test_every_held_out_run_of_a_single_count_group_is_counted(self) -> None:
        workers = np.array([4.0, 4.0, 8.0, 16.0])
        truth = np.array([1.0, 3.0, 5.0, 7.0])
        train = np.arange(4) < 2
        fallbacks: list[tuple[int, int]] = []
        predicted = fold_worker_line(np.zeros(4, dtype=np.int64), workers, truth, fallbacks)(train, ~train)
        np.testing.assert_allclose(predicted, [2.0, 2.0])
        self.assertEqual(fallbacks, [(2, 0)])

    def test_the_line_is_clipped_to_the_training_range_unless_the_protocol_is_unclipped(self) -> None:
        line = fold_worker_line(self.groups, self.workers, self.truth, [])
        fold = Fold(self.train, ~self.train)
        clipped = held_out(line, self.truth, Protocol((fold,)))
        unclipped = held_out(line, self.truth, Protocol((fold,), clip=False))
        top = float(self.truth[self.train].max())
        self.assertGreater(float(unclipped[7]), top)
        self.assertEqual(float(clipped[7]), top)


class RunBaselinesLookupTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = with_extrapolation_rows(FIXTURE, Path(self.directory.name))
        self.schema = flexfl_schema("comm_bytes_total", log_target=True)
        self.frame = load(self.path, self.schema, extra_columns=ANALYTIC_COLUMNS, label_columns=("strategy", "combo"))
        self.truth = target(self.frame, self.schema)
        self.report = experiment.run_flexfl(self.path, self.schema, TINY)

    def expected_twin_means(self) -> np.ndarray:
        keys = list(zip(self.frame["combo"], self.frame["dataset"], self.frame["fl_algo"], strict=True))
        strategy = self.frame["strategy"].to_numpy()
        predicted = np.full_like(self.truth, np.nan)
        for held in STRATEGIES:
            train = strategy != held
            low, high = self.truth[train].min(), self.truth[train].max()
            for row in np.flatnonzero(strategy == held):
                twins = [i for i in np.flatnonzero(train) if keys[i] == keys[row]]
                value = self.truth[twins].mean() if twins else self.truth[train].mean()
                predicted[row] = np.clip(value, low, high)
        return predicted

    def expected_worker_line(self) -> tuple[np.ndarray, np.ndarray]:
        workers = self.frame["num_workers"].to_numpy()
        keys = list(zip(self.frame["dataset"], self.frame["fl_algo"], self.frame["strategy"], strict=True))
        train, test = workers <= 34, workers >= 36
        values = []
        for row in np.flatnonzero(test):
            group = [i for i in np.flatnonzero(train) if keys[i] == keys[row]]
            if len(set(workers[group])) >= 2:
                slope, intercept = np.polyfit(np.log(workers[group]), self.truth[group], 1)
                values.append(intercept + slope * np.log(workers[row]))
            elif group:
                values.append(self.truth[group].mean())
            else:
                values.append(self.truth[train].mean())
        unclipped = np.array(values)
        return np.clip(unclipped, self.truth[train].min(), self.truth[train].max()), unclipped

    def test_the_lookups_score_their_protocols_only(self) -> None:
        comparison = run_baselines(self.path, self.schema, TINY, report=self.report, extrapolation=True)
        table = comparison.table
        distribution = {"loo_distribution", "holdout_iid", "holdout_non_iid", "holdout_dirichlet"}
        workers = {"extrapolate_workers", "extrapolate_workers_unclipped"}
        self.assertEqual(set(table.filter(pl.col("model") == TWIN_MEAN)["protocol"]), distribution)
        self.assertEqual(set(table.filter(pl.col("model") == WORKER_LINE)["protocol"]), workers)
        strategy = self.frame["strategy"].to_numpy()
        twins = self.expected_twin_means()
        self.assertAlmostEqual(cell(table, TWIN_MEAN, "loo_distribution", "r2"), score(self.truth, twins).r2, places=12)
        held = strategy == "non_iid"
        self.assertAlmostEqual(
            cell(table, TWIN_MEAN, "holdout_non_iid", "mae"), score(self.truth[held], twins[held]).mae, places=12
        )
        clipped, unclipped = self.expected_worker_line()
        test = self.frame["num_workers"].to_numpy() >= 36
        self.assertAlmostEqual(
            cell(table, WORKER_LINE, "extrapolate_workers", "r2"), score(self.truth[test], clipped).r2, places=12
        )
        self.assertAlmostEqual(
            cell(table, WORKER_LINE, "extrapolate_workers_unclipped", "mae"),
            score(self.truth[test], unclipped).mae,
            places=12,
        )
        for protocol in workers:
            self.assertEqual(cell(table, WORKER_LINE, protocol, "n"), int(test.sum()))
        self.assertEqual(
            comparison.notes[:2],
            (
                f"{TWIN_MEAN}: 24 held-out runs have no combo or no training run of their cell and get their "
                "fold's training mean",
                f"{WORKER_LINE}: 6 held-out runs in groups with one training worker count get the group's "
                "training mean, 6 with no strategy, a nonpositive num_workers or no training run in their group "
                "the fold's training mean",
            ),
        )

    def test_without_the_flag_there_are_no_lookup_rows(self) -> None:
        table = run_baselines(self.path, self.schema, TINY, report=self.report).table
        self.assertFalse(models(table) & {TWIN_MEAN, WORKER_LINE})

    def test_a_missing_label_column_skips_its_lookup_with_a_note(self) -> None:
        for column, skipped, kept in (("combo", TWIN_MEAN, WORKER_LINE), ("strategy", WORKER_LINE, None)):
            with self.subTest(column=column):
                path = Path(self.directory.name) / f"without_{column}.csv"
                pl.read_csv(self.path).drop(column).write_csv(path)
                comparison = run_baselines(path, self.schema, TINY, extrapolation=True)
                self.assertNotIn(skipped, models(comparison.table))
                self.assertIn(f"{skipped} skipped: the corpus has no {column} column", comparison.notes)
                if kept is not None:
                    self.assertIn(kept, models(comparison.table))


if __name__ == "__main__":
    unittest.main()
