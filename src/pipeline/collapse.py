"""
pipeline/collapse.py

학습 붕괴 감지 (모델 무관, 정답 label 불필요).

가장 단순한 규칙: query 예측이 한 클래스 이하로 몰렸으면 붕괴로 본다. 기존 벤치마크 752개 run(Brain, Pancreas, Myeloid;
scGPT, Geneformer, scFoundation)에서 이 규칙은 28개 run을 잡았고 오탐은 0개였다(모두 macro F1이 0.2 미만, lr 3e-4 이상).
다만 macro F1이 0.2 미만인 33개 중 5개(scFoundation의 극단적 lr, 예측 클래스 2~11개)는 놓친다.
세포 수가 너무 적거나 학습 클래스가 하나뿐이면 판정하지 않는다.
"""
from collections import Counter
from typing import Optional

MIN_CELLS_TO_JUDGE = 20


def check_collapse(y_pred, n_train_classes: Optional[int] = None, min_cells: int = MIN_CELLS_TO_JUDGE) -> dict:
    preds = [str(v) for v in y_pred]
    n = len(preds)
    counts = Counter(preds)
    top_class, top_n = counts.most_common(1)[0] if counts else ("", 0)
    judged = n >= min_cells and (n_train_classes is None or n_train_classes >= 2)
    return {"n_cells": n, "n_predicted_classes": len(counts), "top_class": top_class,
            "top_share": (top_n / n) if n else 0.0, "judged": bool(judged),
            "collapsed": bool(judged and len(counts) <= 1)}


def collapse_warning_text(result: Optional[dict]) -> str:
    """run.py 완료 패널에 덧붙일 rich 마크업 문자열 (붕괴가 아니면 빈 문자열)."""
    if not result or not result.get("collapsed"):
        return ""
    from rich.markup import escape
    return (f"\n[bold red]경고: 모든 세포({result['n_cells']}개)가 한 클래스({escape(str(result['top_class']))})로 예측됐습니다. "
            f"학습이 붕괴했을 가능성이 큽니다(학습률이 너무 클 때 생기는 경우가 많습니다). 학습률을 낮춰 다시 실행하세요.[/bold red]")
