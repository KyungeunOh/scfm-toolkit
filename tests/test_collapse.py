import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.collapse import check_collapse, collapse_warning_text  # noqa: E402


def test_single_class_is_collapse():
    r = check_collapse(["A"] * 100)
    assert r["collapsed"] and r["n_predicted_classes"] == 1 and r["top_class"] == "A" and r["top_share"] == 1.0


def test_two_classes_not_collapse():
    r = check_collapse(["A"] * 99 + ["B"])
    assert not r["collapsed"] and r["n_predicted_classes"] == 2


def test_small_query_is_not_judged():
    r = check_collapse(["A"] * 5)
    assert not r["collapsed"] and r["judged"] is False


def test_single_training_class_is_not_judged():
    r = check_collapse(["A"] * 100, n_train_classes=1)
    assert not r["collapsed"] and r["judged"] is False


def test_warning_text():
    assert "한 클래스" in collapse_warning_text(check_collapse(["A"] * 100))
    assert collapse_warning_text(check_collapse(["A"] * 50 + ["B"] * 50)) == ""
    assert collapse_warning_text(None) == ""
