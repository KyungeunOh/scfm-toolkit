"""
pipeline/rare_report.py

희귀 클래스 보고 (모델 무관). 교수님 승인(2026-11-23)한 평가 정책을 제품 경로에 연결한다:
  - 전체 macro F1이 기본, n_train >= min_train 클래스만의 macro F1(n>=10)이 보조 지표
  - 클래스별 n_train(학습에 쓴 세포 수)과 F1을 함께 보여 주고, n_train < min_train 인 클래스는 경고
정의는 benchmark/tools/rare_class_summary.py 와 같다: 희귀 = n_train < min_train(기본 10), macro는
query 정답에 한 번이라도 나온 클래스(support > 0)의 F1 평균. n>=10 분할은 결과를 본 뒤 정한 사후 분할이라
탐색적 지표다(report json에 note로 남김).
"""

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MIN_TRAIN = 10
ABSENT_WARN_FRAC = 0.01  # 정답(query)에 없는 클래스로 예측된 세포 비율이 이 값 이상이면 완료 패널에 경고


def build_n_train(prepared, id2type: Dict, adata=None, celltype_col: Optional[str] = None,
                  batch_col: str = "str_batch") -> Tuple[Dict[str, int], str]:
    """클래스 이름 -> 학습 세포 수, 그리고 그 값의 출처를 반환한다.

    1순위: prepared["train_label_counts"] ({클래스 id: 개수}, 어댑터가 실제 학습 셀로 센 값).
    2순위: reference(str_batch == "0") 셀의 클래스별 개수. 학습/검증 분할이나 부분 샘플링은 반영되지
           않으므로 출처를 "reference_counts"로 표시한다(실제 n_train보다 클 수 있음)."""
    counts = prepared.get("train_label_counts") if isinstance(prepared, dict) else None
    if counts:
        return {str(id2type[int(k)]): int(v) for k, v in counts.items()}, "train_label_counts"
    if adata is not None and celltype_col and celltype_col in adata.obs.columns:
        obs = adata.obs
        ref = obs[obs[batch_col].astype(str) == "0"] if batch_col in obs.columns else obs
        vc = ref[celltype_col].astype(str).value_counts()
        return {str(k): int(v) for k, v in vc.items()}, "reference_counts"
    return {}, "unknown"


def compute_class_report(y_true, y_pred, n_train: Dict[str, int],
                         min_train: int = DEFAULT_MIN_TRAIN) -> Tuple[List[Dict], Dict]:
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    rows = []
    for c in sorted(set(y_true)):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        nt = int(n_train.get(c, 0))
        rows.append({"class": c, "n_train": nt, "n_query": tp + fn, "precision": precision,
                     "recall": recall, "f1": f1, "rare": nt < min_train})

    def _mean(rs):
        return float(np.mean([r["f1"] for r in rs])) if rs else None

    rare = [r for r in rows if r["rare"]]
    common = [r for r in rows if not r["rare"]]
    summary = {
        "min_train": int(min_train),
        "n_classes": len(rows),
        "n_rare": len(rare),
        "macro_f1_all": _mean(rows),
        "macro_f1_n_ge_min_train": _mean(common),
        "macro_f1_rare": _mean(rare),
        "rare_classes": [{"class": r["class"], "n_train": r["n_train"], "f1": r["f1"]} for r in rare],
    }
    # 예측에는 나왔지만 정답(query)에는 없는 클래스: 위 macro F1 은 정답에 나온 클래스만 평균하므로 이 클래스는 빠진다.
    # sweep CSV 의 macro_f1 은 이 클래스를 F1=0 으로 평균에 넣으므로(합집합) 같은 정의를 macro_f1_union 으로 같이 기록한다.
    absent = sorted(set(y_pred) - set(y_true))
    n_absent_cells = int(np.isin(y_pred, absent).sum()) if absent else 0
    summary["n_absent_predicted_classes"] = len(absent)
    summary["cells_predicted_in_absent_classes"] = n_absent_cells
    summary["frac_cells_predicted_in_absent_classes"] = n_absent_cells / len(y_pred) if len(y_pred) else 0.0
    summary["macro_f1_union"] = (sum(r["f1"] for r in rows) / (len(rows) + len(absent))) if rows else None
    return rows, summary


def save_rare_class_report(adata_result, output_dir: Path, celltype_col: Optional[str],
                           n_train_and_basis: Tuple[Dict[str, int], str],
                           min_train: int = DEFAULT_MIN_TRAIN) -> Optional[Dict]:
    """output_dir 에 rare_class_report.csv / rare_class_report.json 을 쓰고 요약 dict 를 반환한다.
    정답 라벨(celltype_col)이 없는 예측 전용 실행이면 None."""
    if not celltype_col or celltype_col not in adata_result.obs.columns \
            or "predictions" not in adata_result.obs.columns:
        logger.info("정답 label이 없어 희귀 클래스 보고를 건너뜁니다 (예측 전용 실행).")
        return None
    n_train, basis = n_train_and_basis
    rows, summary = compute_class_report(adata_result.obs[celltype_col], adata_result.obs["predictions"],
                                         n_train, min_train)
    summary["n_train_basis"] = basis
    summary["note"] = ("n>=min_train 분할은 결과를 본 뒤 정한 사후 분할이라 탐색적 지표이고, 전체 macro F1이 기본이다."
                       + (" n_train은 학습 셀이 아니라 reference 전체 개수 기준이라 실제보다 클 수 있다."
                          if basis != "train_label_counts" else ""))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "rare_class_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "n_train", "n_query", "precision", "recall", "f1", "rare"])
        for r in sorted(rows, key=lambda r: (r["n_train"], r["class"])):
            w.writerow([r["class"], r["n_train"], r["n_query"], f"{r['precision']:.4f}",
                        f"{r['recall']:.4f}", f"{r['f1']:.4f}", int(r["rare"])])
    with open(output_dir / "rare_class_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"희귀 클래스 보고 저장: rare_class_report.csv/json (희귀 {summary['n_rare']}개, 기준 n_train<{min_train})")
    return summary


def rare_summary_text(summary: Optional[Dict]) -> str:
    """run.py 완료 패널에 덧붙일 rich 마크업 문자열 (summary가 None이면 빈 문자열)."""
    if not summary:
        return ""
    from rich.markup import escape

    def _f(x):
        return "n/a" if x is None else f"{x:.4f}"

    text = (f"\nmacro F1: 전체 {_f(summary['macro_f1_all'])} / n_train>={summary['min_train']}만 "
            f"{_f(summary['macro_f1_n_ge_min_train'])} / 희귀 {_f(summary['macro_f1_rare'])}")
    if summary["n_rare"]:
        items = ", ".join(f"{escape(r['class'])}(n_train={r['n_train']}, F1 {r['f1']:.2f})"
                          for r in summary["rare_classes"])
        text += (f"\n[bold yellow]주의: 학습 세포가 {summary['min_train']}개 미만인 클래스 {summary['n_rare']}개는 "
                 f"예측이 불안정할 수 있습니다: {items}[/bold yellow] (rare_class_report.csv 참고)")
    if summary.get("frac_cells_predicted_in_absent_classes", 0.0) >= ABSENT_WARN_FRAC:
        text += (f"\n[bold yellow]주의: 정답(query)에 없는 클래스 {summary['n_absent_predicted_classes']}개로 "
                 f"{summary['cells_predicted_in_absent_classes']}개 세포({summary['frac_cells_predicted_in_absent_classes']:.1%})가 "
                 f"예측됐습니다. reference에만 있는 클래스일 수 있습니다. 위 macro F1은 정답에 나온 클래스 기준이고, "
                 f"예측에 나온 클래스까지 평균하면 {_f(summary.get('macro_f1_union'))}입니다.[/bold yellow]")
    if summary.get("n_train_basis") != "train_label_counts":
        text += "\n(n_train은 reference 전체 개수 기준입니다)"
    return text
