#!/bin/bash
# Geneformer 밤샘 배치(G3 확장). 무인 실행용: 한 조합이 실패해도 다음으로 넘어가고, 끝나면 요약을 파일로 남긴다.
#   기본 실행(전 단계):   bash ~/scfm-toolkit/scripts/run_geneformer_overnight.sh
#   일부만:               STAGES="1 2" bash ~/scfm-toolkit/scripts/run_geneformer_overnight.sh
# 단계 (가치가 큰 순서. 중간에 멈춰도 끝난 단계의 결과는 쓸 수 있다):
#   1  repeat3   : 정식 러너에서 같은 설정(lr 5e-5, seed 42, N=10) 3회 반복 -> 재현성   (3조합)
#   2  lr_n10 ext: N=10, lr {3e-5, 3e-4} x seed 42~46 -> lr 곡선 5점                      (10조합)
#   3  lr_n50    : N=50, lr {1e-5, 5e-5, 1e-4} x seed 42~46                               (15조합)
#   4  lr_all    : N=전체(reference 전체), lr 5e-5 x seed 42~44 탐침                      (3조합)
# GPU 가 정확히 1장 보이는 세션에서, 끊기지 않는 곳(tmux/screen)에서 실행한다.
# 커밋 안 된 변경이 있으면 시작하지 않는다(결과의 git_commit 에 -dirty 가 붙는 것을 막음). FORCE=1 로 무시.
REPO=${REPO:-~/scfm-toolkit}
WRAP=${WRAP:-$REPO/scripts/run_geneformer_sweep.sh}
STAGES=${STAGES:-"1 2 3 4"}
OUTDIR="$REPO/benchmark_results/geneformer_g3"
STAMP=$(date +%Y%m%dT%H%M%S)
SUMMARY="$OUTDIR/overnight_${STAMP}_summary.txt"
mkdir -p "$OUTDIR"

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "$NGPU" != "1" ]; then echo "GPU 가 정확히 1장 보이는 세션에서 실행하세요 (지금 보이는 GPU 수: $NGPU)"; exit 1; fi
if [ "${FORCE:-0}" != "1" ] && [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no -- src benchmark config scripts 2>/dev/null)" ]; then
  echo "커밋 안 된 변경이 있습니다. 먼저 커밋하세요(무시하려면 FORCE=1)."; git -C "$REPO" status --short -- src benchmark config scripts; exit 1
fi
AVAIL_GB=$(df -Pk "$REPO/benchmark_results" | awk 'NR==2{printf "%d", $4/1048576}')
echo "[OVERNIGHT] 시작 $(date '+%F %T') host=$(hostname) commit=$(git -C "$REPO" rev-parse --short HEAD) 단계=[$STAGES] 여유 디스크 ${AVAIL_GB}GB"
if [ "$AVAIL_GB" -lt 10 ]; then echo "여유 디스크 10GB 미만 - run 당 작업 폴더가 약 1.6GB 이므로 중단합니다."; exit 1; fi
if [ -n "${SLURM_JOB_ID:-}" ]; then echo "[OVERNIGHT] slurm job $SLURM_JOB_ID 시간제한/남은 시간: $(squeue -h -j "$SLURM_JOB_ID" -o '%l / %L' 2>/dev/null)"; fi

run_stage() {  # $1=번호 $2=이름 $3=csv이름 나머지=환경변수(KEY=VAL ...)
  local n=$1 name=$2 csv=$3; shift 3
  local t0=$(date +%s)
  echo; echo "################ [단계 $n: $name] $(date +%T) ################"
  env GO=1 OUT="$csv" "$@" bash "$WRAP" 2>&1 | tail -4
  local rc=${PIPESTATUS[0]} dt=$(( $(date +%s) - t0 ))
  echo "[OVERNIGHT] 단계 $n($name) 종료 rc=$rc 경과 ${dt}초 $(date +%T)"
  {
    echo; echo "======== 단계 $n: $name (rc=$rc, ${dt}초) ========"
    if [ -f "$OUTDIR/$csv" ]; then
      if [ "$name" = "repeat3" ]; then
        python3 - "$OUTDIR/$csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
sha = [next((p.split("=", 1)[1] for p in r["notes"].split(" | ") if p.startswith("pred_sha=")), "") for r in rows]
print("상태:", [r["status"] for r in rows])
print("macro_f1:", [r["macro_f1"] for r in rows], "accuracy:", [r["accuracy"] for r in rows])
print("pred_sha:", sha, "-> 서로 다른 값 %d개 (1개면 3회가 셀 단위까지 일치)" % len(set(sha)))
print("git_commit:", sorted({r["git_commit"] for r in rows}), "gpu_uuid:", sorted({next((p.split('=',1)[1] for p in r['notes'].split(' | ') if p.startswith('gpu_uuid=')), '') for r in rows}))
PY
      else
        python3 "$REPO/benchmark/tools/summarize_g3.py" "$OUTDIR/$csv" 2>&1
      fi
    else
      echo "(결과 CSV 없음: $csv)"
    fi
  } >> "$SUMMARY"
}

for s in $STAGES; do
  case "$s" in
    1) run_stage 1 repeat3 g3_repeat3.csv GRID=repeat3 ;;
    2) run_stage 2 lr_n10_ext g3_lr_n10_ext.csv GRID=lr_n10 LRS=3e-5,3e-4 ;;
    3) run_stage 3 lr_n50 g3_lr_n50.csv GRID=lr_n50 ;;
    4) run_stage 4 lr_all g3_lr_all.csv GRID=lr_all ;;
    *) echo "알 수 없는 단계: $s" ;;
  esac
done
echo; echo "[OVERNIGHT] 전체 종료 $(date '+%F %T'). 요약: $SUMMARY"
