"""The FiCloud 2025 equations: transcription, refit, row scopes, scales and the scored table."""

from __future__ import annotations

import importlib.util
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from ml_meta_perf import ficloud_equations as ficloud
from ml_meta_perf.ficloud_equations import EQUATIONS, X7_COUNT, X7_PROPORTION

SIDE = {
    "clf_a": {"class_ent": 1.0, "eq_num_attr": 12.0, "gravity": 0.25, "nr_attr": 8.0, "nr_cor_attr": 0.0714,
              "nr_norm": 0.0, "nr_outliers": 5.0, "ns_ratio": 52.0},
    "clf_b": {"class_ent": 0.9, "eq_num_attr": 256.0, "gravity": 122.6, "nr_attr": 20.0, "nr_cor_attr": 0.0526,
              "nr_norm": 2.0, "nr_outliers": 17.0, "ns_ratio": 930.0},
}  # fmt: skip
SHAPES = {"clf_a": (38474, 8, 2), "clf_b": (7608, 20, 3), "reg_a": (4177, 7, 1)}
STAGE_SCRIPT = Path(__file__).resolve().parents[1] / "meta_dataset_pipeline" / "exp_stage_ficloud_features.py"


def _paper(name: str, x: dict[str, float]) -> float:
    """The equations as printed in the paper, one expression each."""
    return {
        "eq:linear_mcc": 0.809 - 6.48 * x["x9"],
        "eq:linear_exec": 0.0187 * x["x14"],
        "eq:linear_n_epochs": x["x3"] * (x["x13"] + x["x8"] * x["x16"]),
        "eq:linear_fl_mcc": -0.0263 * x["x8"]
        + 1 / (0.948 + x["x7"] + 1 / (x["le"] * (x["lr"] * x["x14"] * x["x15"] + 0.112))),
        "eq:linear_fl_exec": x["x14"]
        * (x["le"] / (x["bs"] + 31.9 * (-1 + 0.177 / (x["lr"] * x["x3"] ** 2)) ** 2) + 0.00751),
        "eq:linear_fl_n_epochs": (
            x["x11"] * x["x7"] * (3.27 * x["lr"] * 10**3 + x["x2"]) + 1 / (x["x14"] * x["lr"] + 0.226)
        ) * (x["x12"] + x["x13"] + x["x8"] - 2.88),
    }[name]  # fmt: skip


def _corpus() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for dataset, algo, strategy, workers in itertools.product(
        SHAPES, ("CentralizedSync", "CentralizedAsync", "DecentralizedSync", "DecentralizedAsync"),
        ("iid", "non_iid", "dirichlet"), (10, 20, 40, 50),
    ):  # fmt: skip
        samples, features, classes = SHAPES[dataset]
        classification = dataset.startswith("clf")
        rows.append(
            {
                "dataset": dataset,
                "fl_algo": algo,
                "strategy": strategy,
                "num_workers": workers,
                "task": "classification" if classification else "regression",
                "main_metric": "mcc" if classification else "mape",
                "n_samples": samples,
                "n_features": features,
                "n_classes": classes,
                "local_epochs": int(rng.integers(1, 11)) if algo.startswith("Decentralized") else 0,
                "batch_size": int(rng.choice([256, 512, 1024, 2048])),
                "learning_rate": float(rng.uniform(1e-5, 1e-2)),
                "performance": float(rng.uniform(0, 0.8)),
                "total_time_s": float(rng.uniform(5, 500)),
                "n_epochs": float(rng.integers(21, 201)),
            }
        )
    return pl.DataFrame(rows)


def _write(folder: Path, corpus: pl.DataFrame, side: dict[str, dict[str, float]]) -> tuple[Path, Path]:
    corpus_path, side_path = folder / "corpus.csv", folder / "side.csv"
    corpus.write_csv(corpus_path)
    pl.DataFrame([{"dataset": name, **values} for name, values in side.items()]).write_csv(side_path)
    return corpus_path, side_path


class TranscriptionTest(unittest.TestCase):
    def test_published_weights_and_terms_reproduce_the_printed_equations(self) -> None:
        x = {"x1": 38474.0, "x2": 8.0, "x3": 2.0, "x7": 0.0714, "x8": 1.0, "x9": 8 / 38474, "x11": 0.9,
             "x12": 12.0, "x13": 0.25, "x14": 38474 / 8, "x15": 5.0, "x16": 52.0, "le": 3.0, "bs": 512.0,
             "lr": 0.001}  # fmt: skip
        arrays = {name: np.array([value]) for name, value in x.items()}
        for equation in EQUATIONS:
            with self.subTest(equation.name):
                self.assertAlmostEqual(float(equation.published(arrays)[0]), _paper(equation.name, x), places=9)

    def test_each_equation_has_the_published_additive_terms(self) -> None:
        x = {"x2": 8.0, "x3": 2.0, "x7": 0.0714, "x8": 1.0, "x9": 0.5, "x11": 0.9, "x12": 12.0, "x13": 0.25,
             "x14": 4.0, "x15": 5.0, "x16": 52.0, "le": 3.0, "bs": 512.0, "lr": 0.001}  # fmt: skip
        factor = x["x12"] + x["x13"] + x["x8"] - 2.88
        expected = {
            "eq:linear_mcc": [1.0, x["x9"]],
            "eq:linear_exec": [x["x14"]],
            "eq:linear_n_epochs": [x["x3"] * x["x13"], x["x3"] * x["x8"] * x["x16"]],
            "eq:linear_fl_mcc": [
                x["x8"],
                1 / (0.948 + x["x7"] + 1 / (x["le"] * (x["lr"] * x["x14"] * x["x15"] + 0.112))),
            ],
            "eq:linear_fl_exec": [
                x["x14"] * x["le"] / (x["bs"] + 31.9 * (-1 + 0.177 / (x["lr"] * x["x3"] ** 2)) ** 2),
                x["x14"],
            ],
            "eq:linear_fl_n_epochs": [
                x["x11"] * x["x7"] * (3.27 * x["lr"] * 10**3 + x["x2"]) * factor,
                factor / (x["x14"] * x["lr"] + 0.226),
            ],
        }  # fmt: skip
        arrays = {name: np.array([value]) for name, value in x.items()}
        for equation in EQUATIONS:
            with self.subTest(equation.name):
                np.testing.assert_allclose(equation.basis(arrays)[0], expected[equation.name])

    def test_a_non_finite_term_is_an_error(self) -> None:
        mcc = next(equation for equation in EQUATIONS if equation.name == "eq:linear_fl_mcc")
        x = {name: np.array([1.0]) for name in ("x7", "x8", "x14", "x15", "lr")} | {"le": np.array([0.0])}
        with self.assertRaisesRegex(ValueError, "eq:linear_fl_mcc"):
            mcc.basis(x)


class RefitTest(unittest.TestCase):
    def test_refit_recovers_the_weights_of_an_exact_fit(self) -> None:
        rng = np.random.default_rng(1)
        basis = rng.uniform(1, 5, size=(40, 2))
        truth = basis @ np.array([0.3, -2.0])
        train = np.arange(40) < 30
        predicted = ficloud.refit(basis, truth)(train, ~train)
        np.testing.assert_allclose(predicted, truth[~train])

    def test_refit_uses_only_the_training_rows(self) -> None:
        basis = np.arange(1.0, 11.0)[:, None]
        truth = np.r_[2.0 * basis[:5, 0], 7.0 * basis[5:, 0]]
        train = np.arange(10) < 5
        np.testing.assert_allclose(ficloud.refit(basis, truth)(train, ~train), 2.0 * basis[5:, 0])

    def test_refit_tolerates_an_all_zero_term(self) -> None:
        basis = np.column_stack([np.arange(1.0, 11.0), np.zeros(10)])
        truth = 2.0 * basis[:, 0]
        every = np.ones(10, dtype=bool)
        np.testing.assert_allclose(ficloud.refit(basis, truth)(every, every), truth)


class ScopeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = _corpus()
        self.by_name = {equation.name: equation for equation in EQUATIONS}

    def test_rows_per_equation(self) -> None:
        classification = (self.frame["task"] == "classification").to_numpy()
        decentralized = self.frame["fl_algo"].str.starts_with("Decentralized").to_numpy()
        expected = {
            "eq:linear_mcc": {"classification": classification},
            "eq:linear_n_epochs": {"classification": classification},
            "eq:linear_exec": {"classification": classification, "all": np.ones(self.frame.height, dtype=bool)},
            "eq:linear_fl_mcc": {"Decentralized classification": classification & decentralized},
            "eq:linear_fl_n_epochs": {"Decentralized classification": classification & decentralized},
            "eq:linear_fl_exec": {
                "Decentralized classification": classification & decentralized,
                "Decentralized all": decentralized,
            },
        }
        for name, scopes in expected.items():
            with self.subTest(name):
                found = {scope.label: scope.rows for scope in ficloud.scopes(self.by_name[name], self.frame)}
                self.assertEqual(found.keys(), scopes.keys())
                for label, rows in scopes.items():
                    np.testing.assert_array_equal(found[label], rows)

    def test_mcc_equations_skip_classification_runs_scored_by_another_metric(self) -> None:
        frame = self.frame.with_columns(
            pl.when(pl.col("dataset") == "clf_b")
            .then(pl.lit("accuracy"))
            .otherwise(pl.col("main_metric"))
            .alias("main_metric")
        )
        clf_a = (frame["dataset"] == "clf_a").to_numpy()
        classification = (frame["task"] == "classification").to_numpy()
        decentralized = frame["fl_algo"].str.starts_with("Decentralized").to_numpy()
        expected = {
            "eq:linear_mcc": clf_a,
            "eq:linear_fl_mcc": clf_a & decentralized,
            "eq:linear_n_epochs": classification,
            "eq:linear_fl_n_epochs": classification & decentralized,
        }
        for name, rows in expected.items():
            with self.subTest(name):
                (scope,) = ficloud.scopes(self.by_name[name], frame)
                np.testing.assert_array_equal(scope.rows, rows)

    def test_corpus_columns_map_to_the_paper_features(self) -> None:
        frame = pl.DataFrame({"n_samples": [1000], "n_features": [40], "n_classes": [3], "local_epochs": [4],
                              "batch_size": [512], "learning_rate": [0.002]})  # fmt: skip
        found = {name: float(values[0]) for name, values in ficloud.inputs(frame).items()}
        self.assertEqual(found, {"x1": 1000.0, "x2": 40.0, "x3": 3.0, "x9": 0.04, "x14": 25.0, "le": 4.0,
                                 "bs": 512.0, "lr": 0.002})  # fmt: skip

    def test_protocols_hold_out_the_right_groups(self) -> None:
        held, notes = ficloud.protocols(self.frame)
        self.assertEqual(notes, [])
        self.assertEqual(set(held), {"loo_dataset", "loo_model", "extrapolate_workers", "loo_distribution"})
        for label, column in (("loo_dataset", "dataset"), ("loo_model", "fl_algo"), ("loo_distribution", "strategy")):
            with self.subTest(label):
                values = self.frame[column].to_numpy()
                for fold in held[label].folds:
                    self.assertEqual(len(set(values[fold.test])), 1)
                    self.assertNotIn(values[fold.test][0], set(values[fold.train]))
        workers = self.frame["num_workers"].to_numpy()
        (fold,) = held["extrapolate_workers"].folds
        np.testing.assert_array_equal(fold.train, workers <= 34)
        np.testing.assert_array_equal(fold.test, workers >= 36)

    def test_x7_as_a_pair_count(self) -> None:
        frame = pl.DataFrame({"n_samples": [100], "n_features": [20], "n_classes": [2], "local_epochs": [1],
                              "batch_size": [256], "learning_rate": [0.01], "nr_cor_attr": [0.05],
                              "nr_attr": [20.0]})  # fmt: skip
        self.assertAlmostEqual(float(ficloud.inputs(frame, X7_PROPORTION)["x7"][0]), 0.05)
        self.assertAlmostEqual(float(ficloud.inputs(frame, X7_COUNT)["x7"][0]), 9.5)


class ScaleTest(unittest.TestCase):
    def test_log_scale_floors_negative_seconds(self) -> None:
        truth, predicted = np.array([1.0, 10.0, 100.0]), np.array([-5.0, 10.0, 90.0])
        scored = ficloud._scored(truth, predicted, log_scale=True)
        self.assertEqual(scored["n_floored"], 1)
        self.assertAlmostEqual(float(scored["mae"]), float(np.mean(np.abs(np.log1p(truth) - np.log1p([0, 10, 90])))))


class RunTest(unittest.TestCase):
    def test_table_covers_every_equation_variant_protocol_and_scale(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            corpus, side = _write(Path(folder), _corpus(), SIDE)
            table, notes = ficloud.run(corpus, side)
        self.assertEqual(notes, [])
        self.assertEqual(set(table["protocol"]), set(ficloud.PROTOCOLS))
        self.assertEqual(set(table["variant"]), {"published", "refit"})
        self.assertEqual(set(table["equation"]), {equation.name for equation in EQUATIONS})
        self.assertEqual(set(table.filter(pl.col("scale") == "log1p")["target"]), {ficloud.TIME})
        for name in ("eq:linear_fl_mcc", "eq:linear_fl_n_epochs"):
            x7 = table.filter(pl.col("equation") == name)["x7"]
            self.assertEqual(set(x7), {X7_PROPORTION, X7_COUNT}, name)
        self.assertEqual(
            table.select(pl.struct(pl.exclude("r2", "mae", "n", "n_floored")).is_duplicated().any()).item(), False
        )

    def test_published_held_out_scores_only_the_held_out_rows(self) -> None:
        frame = _corpus()
        with tempfile.TemporaryDirectory() as folder:
            corpus, side = _write(Path(folder), frame, SIDE)
            table, _ = ficloud.run(corpus, side)
        rows = table.filter(
            (pl.col("equation") == "eq:linear_mcc") & (pl.col("variant") == "published")
        ).select("protocol", "n").rows()  # fmt: skip
        counts = dict(rows)
        clf = frame.filter(pl.col("task") == "classification")
        self.assertEqual(counts["in_sample"], clf.height)
        self.assertEqual(counts["extrapolate_workers"], clf.filter(pl.col("num_workers") >= 36).height)
        self.assertEqual(counts["loo_dataset"], clf.height)

    def test_published_mcc_in_sample_matches_a_direct_computation(self) -> None:
        frame = _corpus()
        with tempfile.TemporaryDirectory() as folder:
            corpus, side = _write(Path(folder), frame, SIDE)
            table, _ = ficloud.run(corpus, side)
        clf = frame.filter(pl.col("task") == "classification")
        predicted = 0.809 - 6.48 * (clf["n_features"] / clf["n_samples"]).to_numpy()
        mae = float(np.mean(np.abs(clf["performance"].to_numpy() - predicted)))
        row = table.filter(
            (pl.col("equation") == "eq:linear_mcc") & (pl.col("variant") == "published")
            & (pl.col("protocol") == "in_sample")
        )  # fmt: skip
        self.assertAlmostEqual(row["mae"].item(), mae)

    def test_time_scores_on_both_scales(self) -> None:
        frame = _corpus()
        with tempfile.TemporaryDirectory() as folder:
            corpus, side = _write(Path(folder), frame, SIDE)
            table, _ = ficloud.run(corpus, side)
        decentralized = frame.filter(pl.col("fl_algo").str.starts_with("Decentralized"))
        x14 = (frame["n_samples"] / frame["n_features"]).to_numpy()
        truth = frame["total_time_s"].to_numpy()
        refit = x14 * float(np.linalg.lstsq(x14[:, None], truth, rcond=None)[0][0])
        dx14 = (decentralized["n_samples"] / decentralized["n_features"]).to_numpy()
        le, bs, lr = (decentralized[name].to_numpy().astype(np.float64)
                      for name in ("local_epochs", "batch_size", "learning_rate"))  # fmt: skip
        x3 = decentralized["n_classes"].to_numpy().astype(np.float64)
        fl_exec = dx14 * (le / (bs + 31.9 * (-1 + 0.177 / (lr * x3**2)) ** 2) + 0.00751)
        cases = {
            ("eq:linear_exec", "published", "all"): (truth, 0.0187 * x14),
            ("eq:linear_exec", "refit", "all"): (truth, refit),
            ("eq:linear_fl_exec", "published", "Decentralized all"): (
                decentralized["total_time_s"].to_numpy(),
                fl_exec,
            ),
        }
        for (name, variant, rows_label), (observed, predicted) in cases.items():
            expected = {
                "raw": float(np.mean(np.abs(observed - predicted))),
                "log1p": float(np.mean(np.abs(np.log1p(observed) - np.log1p(np.maximum(predicted, 0.0))))),
            }
            rows = table.filter(
                (pl.col("equation") == name) & (pl.col("variant") == variant)
                & (pl.col("rows") == rows_label) & (pl.col("protocol") == "in_sample")
            )  # fmt: skip
            found = dict(zip(rows["scale"].to_list(), rows["mae"].to_list(), strict=True))
            self.assertEqual(found.keys(), expected.keys(), name)
            for scale, mae in expected.items():
                self.assertAlmostEqual(found[scale], mae, msg=f"{name} {variant} {scale}")

    def test_refit_held_out_scores_match_a_per_fold_fit_clipped_to_the_training_range(self) -> None:
        scale = pl.col("dataset").replace_strict({"clf_a": 0.01, "clf_b": 0.5, "reg_a": 2.0})
        frame = _corpus().with_columns((pl.col("n_samples") / pl.col("n_features") * scale).alias("total_time_s"))
        exec_equation = next(equation for equation in EQUATIONS if equation.name == "eq:linear_exec")
        (_, every) = ficloud.scopes(exec_equation, frame)
        table, _ = ficloud.score_equation(exec_equation, frame, every, None)
        x14 = (frame["n_samples"] / frame["n_features"]).to_numpy()
        truth = frame["total_time_s"].to_numpy()
        datasets = frame["dataset"].to_numpy()
        predicted, unclipped = np.empty_like(truth), np.empty_like(truth)
        for dataset in np.unique(datasets):
            test, train = datasets == dataset, datasets != dataset
            weight = np.linalg.lstsq(x14[train, None], truth[train], rcond=None)[0][0]
            unclipped[test] = weight * x14[test]
            predicted[test] = np.clip(unclipped[test], truth[train].min(), truth[train].max())
        mae = pl.DataFrame(table).filter(
            (pl.col("variant") == "refit") & (pl.col("protocol") == "loo_dataset") & (pl.col("scale") == "raw")
        )["mae"].item()  # fmt: skip
        self.assertAlmostEqual(mae, float(np.mean(np.abs(truth - predicted))))
        self.assertNotAlmostEqual(mae, float(np.mean(np.abs(truth - unclipped))))

    def test_x7_pair_count_rows_score_the_pair_count(self) -> None:
        frame = _corpus()
        with tempfile.TemporaryDirectory() as folder:
            corpus, side = _write(Path(folder), frame, SIDE)
            table, _ = ficloud.run(corpus, side)
        rows = frame.filter(
            (pl.col("task") == "classification") & pl.col("fl_algo").str.starts_with("Decentralized")
        ).join(pl.DataFrame([{"dataset": name, **values} for name, values in SIDE.items()]), on="dataset")  # fmt: skip
        attributes = rows["nr_attr"].to_numpy()
        x14 = (rows["n_samples"] / rows["n_features"]).to_numpy()
        le, lr = rows["local_epochs"].to_numpy().astype(np.float64), rows["learning_rate"].to_numpy()
        found = {}
        for label, x7 in ((X7_PROPORTION, rows["nr_cor_attr"].to_numpy()),
                          (X7_COUNT, rows["nr_cor_attr"].to_numpy() * attributes * (attributes - 1) / 2)):  # fmt: skip
            predicted = -0.0263 * rows["nr_norm"].to_numpy() + 1 / (
                0.948 + x7 + 1 / (le * (lr * x14 * rows["nr_outliers"].to_numpy() + 0.112))
            )
            found[label] = table.filter(
                (pl.col("equation") == "eq:linear_fl_mcc") & (pl.col("variant") == "published")
                & (pl.col("protocol") == "in_sample") & (pl.col("x7") == label)
            )["mae"].item()  # fmt: skip
            expected = float(np.mean(np.abs(rows["performance"].to_numpy() - predicted)))
            self.assertAlmostEqual(found[label], expected, msg=label)
        self.assertNotAlmostEqual(found[X7_PROPORTION], found[X7_COUNT])

    def test_a_corpus_mixing_early_stop_rules_is_an_error(self) -> None:
        corpus_frame = _corpus()
        split = pl.col("num_workers") > 20
        mixed = {
            "min_epochs varies": corpus_frame.with_columns(
                pl.lit("validation_loss").alias("early_stop_on"), split.cast(pl.Int64).alias("min_epochs")
            ),
            "early_stop_on varies": corpus_frame.with_columns(
                pl.when(split).then(pl.lit("loss")).otherwise(pl.lit("mcc")).alias("early_stop_on"),
                pl.lit(10).alias("min_epochs"),
            ),
            "only min_epochs present": corpus_frame.with_columns(split.cast(pl.Int64).alias("min_epochs")),
        }
        for label, frame in mixed.items():
            with self.subTest(label), tempfile.TemporaryDirectory() as folder:
                corpus, side = _write(Path(folder), frame, SIDE)
                with self.assertRaisesRegex(ValueError, "mixes early-stop rules"):
                    ficloud.load_corpus(corpus, side)
        with tempfile.TemporaryDirectory() as folder:
            single = corpus_frame.with_columns(pl.lit("loss").alias("early_stop_on"), pl.lit(10).alias("min_epochs"))
            corpus, side = _write(Path(folder), single, SIDE)
            self.assertIn("min_epochs", ficloud.load_corpus(corpus, side).columns)

    def test_a_repeated_side_table_dataset_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            corpus, side = _write(Path(folder), _corpus(), SIDE)
            side_frame = pl.read_csv(side)
            pl.concat([side_frame, side_frame.filter(pl.col("dataset") == "clf_a")]).write_csv(side)
            with self.assertRaisesRegex(ValueError, "repeat datasets: \\['clf_a'\\]"):
                ficloud.load_corpus(corpus, side)

    def test_missing_or_negative_targets_are_an_error(self) -> None:
        clf_a, clf_b = pl.col("dataset") == "clf_a", pl.col("dataset") == "clf_b"
        cases = {
            ("total_time_s", "negative"): pl.when(clf_a).then(-1.0).otherwise(pl.col("total_time_s")),
            ("performance", "missing"): pl.when(clf_b).then(None).otherwise(pl.col("performance")),
            ("performance", "infinite"): pl.when(clf_b).then(float("inf")).otherwise(pl.col("performance")),
        }
        for (column, label), value in cases.items():
            with self.subTest(column=column, value=label), tempfile.TemporaryDirectory() as folder:
                corpus, side = _write(Path(folder), _corpus().with_columns(value.alias(column)), SIDE)
                with self.assertRaisesRegex(ValueError, f"{column} has missing, non-finite or negative values"):
                    ficloud.run(corpus, side)

    def test_a_negative_mcc_is_scored(self) -> None:
        frame = _corpus().with_columns(
            pl.when(pl.col("dataset") == "clf_a").then(-0.25).otherwise(pl.col("performance")).alias("performance")
        )
        with tempfile.TemporaryDirectory() as folder:
            corpus, side = _write(Path(folder), frame, SIDE)
            table, _ = ficloud.run(corpus, side)
        self.assertTrue(table.filter(pl.col("target") == ficloud.MCC).height > 0)

    def test_side_table_dataset_missing_from_the_corpus_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            corpus, side = _write(Path(folder), _corpus(), SIDE | {"clf_z": SIDE["clf_a"]})
            with self.assertRaisesRegex(ValueError, "clf_z"):
                ficloud.load_corpus(corpus, side)

    def test_main_writes_the_table_and_notes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            corpus, side = _write(Path(folder), _corpus(), SIDE)
            output = Path(folder) / "out"
            ficloud.main(["--corpus", str(corpus), "--meta-features", str(side), "--output", str(output)])
            self.assertTrue((output / "ficloud_scores.csv").is_file())
            self.assertEqual((output / "ficloud_notes.txt").read_text(), "")


class StageScriptTest(unittest.TestCase):
    def test_load_dataset_concatenates_numeric_and_object_splits(self) -> None:
        spec = importlib.util.spec_from_file_location("exp_stage_ficloud_features", STAGE_SCRIPT)
        assert spec is not None and spec.loader is not None
        stage = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stage)
        splits = {
            "train": np.array([[1.0, 2.0], [3.0, 4.0]]),
            "val": np.array([[5, 6.5]], dtype=object),
            "test": np.array([[7.0, 8.0]]),
        }
        with tempfile.TemporaryDirectory() as folder:
            for index, (split, x) in enumerate(splits.items()):
                np.save(Path(folder) / f"x_{split}.npy", x, allow_pickle=True)
                np.save(Path(folder) / f"y_{split}.npy", np.arange(len(x)) + 10 * index)
            self.assertTrue(stage._object_array(Path(folder) / "x_val.npy"))
            self.assertFalse(stage._object_array(Path(folder) / "x_train.npy"))
            x, y = stage.load_dataset(Path(folder))
        self.assertEqual(x.dtype, np.float64)
        np.testing.assert_array_equal(x, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.5], [7.0, 8.0]])
        np.testing.assert_array_equal(y, [0, 1, 10, 20])


if __name__ == "__main__":
    unittest.main()
