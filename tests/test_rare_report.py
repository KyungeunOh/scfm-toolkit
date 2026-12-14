import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline.rare_report import (build_n_train, compute_class_report, rare_summary_text,  # noqa: E402
                                  save_rare_class_report)


class _Ad:
    def __init__(self, obs):
        self.obs = obs


def _data():
    y_true = ["A"] * 20 + ["B"] * 10 + ["C"] * 4
    y_pred = ["A"] * 18 + ["B", "B"] + ["B"] * 9 + ["A"] + ["C"] * 2 + ["A", "B"]
    return y_true, y_pred


def test_matches_sklearn():
    from sklearn.metrics import f1_score
    yt, yp = _data()
    rows, s = compute_class_report(yt, yp, {"A": 50, "B": 12, "C": 3}, 10)
    assert abs(s["macro_f1_all"] - f1_score(yt, yp, average="macro", labels=["A", "B", "C"])) < 1e-12
    assert s["n_rare"] == 1 and s["rare_classes"][0]["class"] == "C"
    per = f1_score(yt, yp, average=None, labels=["A", "B", "C"])
    assert abs(s["macro_f1_n_ge_min_train"] - float(np.mean(per[:2]))) < 1e-12
    assert abs(s["macro_f1_rare"] - per[2]) < 1e-12


def test_threshold_is_strict_less_than():
    yt, yp = _data()
    _, s = compute_class_report(yt, yp, {"A": 50, "B": 10, "C": 9}, 10)
    assert [r["class"] for r in s["rare_classes"]] == ["C"]


def test_missing_class_counts_as_zero_and_no_rare():
    yt, yp = ["A", "A", "B"], ["A", "B", "B"]
    _, s = compute_class_report(yt, yp, {"A": 100, "B": 100}, 10)
    assert s["n_rare"] == 0 and s["macro_f1_rare"] is None
    _, s2 = compute_class_report(yt, yp, {}, 10)
    assert s2["n_rare"] == 2


def test_build_n_train_and_save(tmp_path):
    yt, yp = _data()
    q = _Ad(pd.DataFrame({"ct": yt, "predictions": yp}))
    n, basis = build_n_train({"train_label_counts": {0: 50, 1: 12, 2: 3}}, {0: "A", 1: "B", 2: "C"})
    assert basis == "train_label_counts" and n == {"A": 50, "B": 12, "C": 3}
    ref = _Ad(pd.DataFrame({"ct": ["A"] * 5 + ["B"] * 2, "str_batch": ["0"] * 6 + ["1"]}))
    n2, basis2 = build_n_train({}, {}, ref, "ct")
    assert basis2 == "reference_counts" and n2 == {"A": 5, "B": 1}
    s = save_rare_class_report(q, tmp_path, "ct", (n, basis), 10)
    assert (tmp_path / "rare_class_report.csv").exists() and (tmp_path / "rare_class_report.json").exists()
    assert "C(n_train=3" in rare_summary_text(s)
    assert save_rare_class_report(_Ad(pd.DataFrame({"predictions": yp})), tmp_path, "ct", (n, basis)) is None


def test_absent_predicted_classes():
    yt = ["A"] * 6 + ["B"] * 4
    yp = ["A"] * 5 + ["Z"] + ["B"] * 3 + ["Y"]
    _, s = compute_class_report(yt, yp, {"A": 50, "B": 50}, 10)
    assert s["n_absent_predicted_classes"] == 2
    assert s["cells_predicted_in_absent_classes"] == 2
    assert abs(s["frac_cells_predicted_in_absent_classes"] - 0.2) < 1e-12
    assert abs(s["macro_f1_union"] - s["macro_f1_all"] * 2 / 4) < 1e-12
    assert "정답(query)에 없는 클래스" in rare_summary_text(s)
