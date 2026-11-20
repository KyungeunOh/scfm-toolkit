#!/usr/bin/env python3
"""memlever grid 결과 요약 (표준 라이브러리만). 같은 seed 안에서 기준(배치 8, 분할/체크포인팅 없음)과 비교한다.
  python3 benchmark/tools/summarize_memlever.py benchmark_results/geneformer_g3/g3_memlever.csv
출력: 변형별 macro F1 / 기준과의 차이 / 예측이 기준과 같은 셀 비율(preds 파일, cell_id 기준) / peak_allocated /
      기준 대비 peak 비율 / finetune 초 / 분할 비례 가정의 peak 예측값.
예측값은 가설이다: peak ≈ C + (기준 peak - C)/분할수, C = 3077MB (N=10/N=50 에서 peak = C + k*L^2 로 적합한 상수, 최대 잔차 109MB).
분할 시 activation 이 마이크로 배치 크기에 비례하고 C 는 그대로라는 가정이라 틀릴 수 있다(체크포인팅은 예측값 없음).
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

C = 3077.0


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def stage(notes, key):
    m = re.search(r"stage_s=([^|]*)", notes or "")
    if not m:
        return None
    mm = re.search(key + r":([0-9.]+)", m.group(1))
    return float(mm.group(1)) if mm else None


def load_preds(path):
    try:
        with open(path, encoding="utf-8") as f:
            return {r["cell_id"]: r["pred"] for r in csv.DictReader(f)}
    except OSError:
        return None


def variant(r):
    mb = int(float(r["micro_batch_size"] or 0))
    acc = int(float(r["grad_accum_steps"] or 1))
    ck = str(r["activation_checkpointing"]).strip().lower() in ("true", "1")
    return mb, acc, ck


def label(v):
    mb, acc, ck = v
    return f"배치 {mb} x 누적 {acc}" + (" + 체크포인팅" if ck else "")


def main():
    path = Path(sys.argv[1])
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8"))]
    bad = [r for r in rows if r["status"] != "success"]
    for r in bad:
        print(f"!! 실패: seed={r['seed']} {label(variant(r))} status={r['status']} {r['error_message'][:150]}")
    ok = [r for r in rows if r["status"] == "success"]
    preds_dir = path.with_name(path.stem + "_preds")
    by_seed = defaultdict(list)
    for r in ok:
        by_seed[int(float(r["seed"]))].append(r)
    for s in sorted(by_seed):
        rs = by_seed[s]
        base = [r for r in rs if variant(r) == (8, 1, False)]
        base = base[0] if base else None
        bp = load_preds(preds_dir / f"{base['run_id']}.csv") if base else None
        print(f"\n== seed {s} ==  (기준 = 배치 8 x 누적 1, 체크포인팅 없음{'' if base else ' -> 기준 run 없음'})")
        print("변형\tmacro_f1\tΔF1\t예측일치율\tpeak_mb\tpeak/기준\t예측peak(가설)\tfinetune_s\tn_train")
        for r in sorted(rs, key=lambda r: (variant(r) != (8, 1, False), variant(r))):
            v = variant(r)
            f1, pk = fnum(r["macro_f1"]), fnum(r["peak_allocated_mb"])
            d = f"{f1 - fnum(base['macro_f1']):+.4f}" if base and r is not base else "-"
            agree = "-"
            if bp is not None and r is not base:
                p = load_preds(preds_dir / f"{r['run_id']}.csv")
                if p:
                    common = [k for k in bp if k in p]
                    agree = f"{sum(bp[k] == p[k] for k in common) / len(common):.4f}({len(common)})" if common else "-"
            ratio = f"{pk / fnum(base['peak_allocated_mb']):.3f}" if base and pk and r is not base else "-"
            pred = "-"
            if base and v[2] is False and v[0] > 0 and r is not base:
                split = 8 / v[0]
                pred = f"{C + (fnum(base['peak_allocated_mb']) - C) / split:.0f}"
            n = re.search(r"n_train=(\d+)", r["notes"] or "")
            print(f"{label(v)}\t{f1:.4f}\t{d}\t{agree}\t{pk:.0f}\t{ratio}\t{pred}\t{stage(r['notes'], 'finetune')}\t{n.group(1) if n else ''}")
    print("\n읽는 법: ΔF1 은 같은 seed 기준 run 과의 차이. 분할/체크포인팅은 dropout 난수 소비 순서가 달라 셀 단위로 완전히 같지 않을 수 있다(미검증).")


if __name__ == "__main__":
    main()
