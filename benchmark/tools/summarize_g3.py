#!/usr/bin/env python3
"""Geneformer G3 sweep 결과 요약 (표준 라이브러리만 사용: 호스트 python 에서 바로 돈다).

  python3 benchmark/tools/summarize_g3.py benchmark_results/geneformer_g3/g3_lr_n10_XXXX.csv

출력: 실행 개요(환경 일관성) / run 별 표 / lr 별 평균·표준편차 / seed 쌍(paired) lr 차이 /
      같은 seed 의 reference 선택 일치 여부 / 메모리 / (있으면) type 별 F1.
주의: seed 5개짜리 표본이다. 표준편차와 승수는 기술 통계로만 읽고, 유의성 검정은 하지 않는다.
"""
import csv
import statistics as st
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def notes_dict(s):
    d = {}
    for part in (s or "").split(" | "):
        if "=" in part:
            k, v = part.split("=", 1)
            d[k.strip()] = v.strip()
        elif part.strip():
            d.setdefault("_flags", []).append(part.strip())
    return d


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    path = Path(sys.argv[1])
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        r["_n"] = notes_dict(r.get("notes", ""))
        r["_lr"] = fnum(r["lr"])
        r["_seed"] = int(float(r["seed"]))
        r["_f1"] = fnum(r["macro_f1"])
        r["_acc"] = fnum(r["accuracy"])
    ok = [r for r in rows if r["status"] == "success"]

    print(f"파일: {path}")
    print(f"행 {len(rows)}개, 상태: " + ", ".join(f"{k}={sum(1 for r in rows if r['status']==k)}" for k in sorted({r['status'] for r in rows})))
    for key, label in (("git_commit", "git_commit"), ("gpu_name", "gpu_name"), ("precision", "precision"),
                       ("micro_batch_size", "batch"), ("python_version", "python"), ("torch_version", "torch")):
        print(f"  {label}: {sorted({r[key] for r in rows})}")
    for key in ("gpu_uuid", "host", "geneformer_commit", "n_per_type", "epochs"):
        print(f"  {key}: {sorted({r['_n'].get(key, '') for r in rows})}")
    flags = sorted({f for r in rows for f in r["_n"].get("_flags", [])})
    if flags:
        print(f"  기타 notes 문구: {flags}")
    bad = [r for r in rows if r["status"] != "success"]
    for r in bad:
        print(f"  !! 실패: lr={r['lr']} seed={r['seed']} status={r['status']} {r['error_message'][:120]}")
    miss = [(r["lr"], r["seed"], r["_n"].get("n_missing_pred")) for r in ok if r["_n"].get("n_missing_pred") not in (None, "0")]
    print(f"  미예측 세포가 있는 run: {miss if miss else '없음'}")

    print("\n== run 별 (lr, seed 순) ==")
    print("lr\tseed\tmacro_f1\tacc\tn_train\tref_sha\tpred_sha\tpeak_ft_mb\tpeak_ft+pred_mb\tstage_s")
    for r in sorted(ok, key=lambda r: (r["_lr"], r["_seed"])):
        n = r["_n"]
        print(f"{r['lr']}\t{r['_seed']}\t{r['_f1']}\t{r['_acc']}\t{n.get('n_train')}\t{n.get('ref_sha')}\t{n.get('pred_sha')}\t"
              f"{r['peak_allocated_mb']}\t{n.get('peak_alloc_ft_pred_mb')}\t{n.get('stage_s')}")

    by_lr = defaultdict(dict)
    for r in ok:
        by_lr[r["_lr"]][r["_seed"]] = r
    lrs = sorted(by_lr)
    print("\n== lr 별 요약 (seed 간 평균 ± 표준편차[표본], 최소–최대) ==")
    for lr in lrs:
        f1s = [r["_f1"] for r in by_lr[lr].values()]
        accs = [r["_acc"] for r in by_lr[lr].values()]
        m, s = mean_sd(f1s)
        ma, sa = mean_sd(accs)
        print(f"lr={lr:g}  n={len(f1s)}  macro_f1 {m:.4f} ± {s:.4f} ({min(f1s):.4f}–{max(f1s):.4f})   acc {ma:.4f} ± {sa:.4f}")

    print("\n== 같은 seed 안에서 lr 쌍 비교 (a - b; 승 = a 가 더 높은 seed 수) ==")
    for a, b in combinations(lrs, 2):
        common = sorted(set(by_lr[a]) & set(by_lr[b]))
        d = [by_lr[a][s]["_f1"] - by_lr[b][s]["_f1"] for s in common]
        m, s = mean_sd(d)
        wins = sum(1 for x in d if x > 0)
        print(f"lr {a:g} - {b:g}: n={len(d)}  차이 평균 {m:+.4f} ± {s:.4f}  승 {wins}/{len(d)}  seed별: " + " ".join(f"{x:+.3f}" for x in d))

    print("\n== 같은 seed 이면 lr 이 달라도 reference 선택이 같아야 한다 ==")
    seed_ref = defaultdict(set)
    for r in ok:
        seed_ref[r["_seed"]].add(r["_n"].get("ref_sha"))
    for s in sorted(seed_ref):
        print(f"seed {s}: ref_sha {sorted(seed_ref[s])}  -> {'일치' if len(seed_ref[s]) == 1 else '!! 불일치'}")

    print("\n== 메모리: finetune 구간 peak 는 seed 에만 의존해야 한다(lr 무관) ==")
    seed_peak = defaultdict(set)
    for r in ok:
        seed_peak[r["_seed"]].add(r["peak_allocated_mb"])
    for s in sorted(seed_peak):
        print(f"seed {s}: peak_allocated_mb {sorted(seed_peak[s])}")
    allpeak = [fnum(r["_n"].get("peak_alloc_ft_pred_mb")) for r in ok]
    allpeak = [x for x in allpeak if x is not None]
    if allpeak:
        print(f"finetune+predict 전체 peak_allocated 최대 {max(allpeak):.1f} MB")
    resv = [fnum(r["peak_reserved_mb"]) for r in ok if fnum(r["peak_reserved_mb"])]
    if resv:
        print(f"finetune 구간 peak_reserved 최대 {max(resv):.1f} MB")

    pt_path = path.with_name(path.stem + "_pertype.csv")
    if pt_path.exists():
        pt = list(csv.DictReader(open(pt_path, encoding="utf-8")))
        okids = {r["run_id"] for r in ok}
        agg = defaultdict(list)
        ntrain = defaultdict(set)
        for r in pt:
            if r["run_id"] not in okids:
                continue
            f = fnum(r.get("f1"))
            if f is not None:
                agg[(r["celltype"], fnum(r["lr"]))].append(f)
            ntrain[r["celltype"]].add(r.get("n_train"))
        print("\n== type 별 F1 (seed 평균) ==  n_train 이 10 미만이면 희귀 유형")
        header = "celltype\tn_train" + "".join(f"\tlr={lr:g}" for lr in lrs)
        print(header)
        for ct in sorted(ntrain):
            vals = []
            for lr in lrs:
                xs = agg.get((ct, lr), [])
                vals.append(f"{st.mean(xs):.3f}" if xs else "-")
            nt = "/".join(sorted(x for x in ntrain[ct] if x is not None))
            print(f"{ct}\t{nt}\t" + "\t".join(vals))
    else:
        print(f"\n(per-type 파일 없음: {pt_path})")


if __name__ == "__main__":
    main()
