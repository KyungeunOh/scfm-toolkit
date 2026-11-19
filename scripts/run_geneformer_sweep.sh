#!/bin/bash
# Geneformer 정식 sweep(G3). 기본은 실행하지 않고 docker 명령만 출력한다(DRY). 실제 실행은 GO=1.
#   명령만 보기:  GRID=lr_n10 bash ~/scfm-toolkit/scripts/run_geneformer_sweep.sh
#   실행:         GO=1 GRID=lr_n10 bash ~/scfm-toolkit/scripts/run_geneformer_sweep.sh
#   GRID:   smoke | repeat3 | lr_n10 | lr_n50   (필수)
#   LRS, SEEDS: 쉼표 구분으로 격자를 줄인다 (예: LRS=5e-5,1e-4 SEEDS=42,43,44)
#   OUT:    결과 CSV 이름 (기본 g3_<GRID>_<시각>.csv, benchmark_results/geneformer_g3/ 아래)
#           이어서 돌릴 때는 같은 OUT 을 주면 같은 CSV 에 이어 붙는다.
#   KEEP_WORK=1: run 별 작업 폴더(체크포인트, run 당 약 1.6GB)를 지우지 않는다.
#   ASROOT=1: root 로 실행 (기본은 내 계정)
# GPU 가 정확히 1장 보이는 srun 세션에서 실행한다. 조합마다 별도 프로세스로 돈다.
GRID=${GRID:-}
if [ -z "$GRID" ]; then echo "GRID 를 지정하세요: smoke | repeat3 | lr_n10 | lr_n50"; exit 1; fi
REPO=~/scfm-toolkit

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "$NGPU" != "1" ]; then
  echo "GPU 가 정확히 1장 보이는 srun 세션에서 실행하세요 (지금 보이는 GPU 수: $NGPU)"
  exit 1
fi
GPU=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | tr -d ' ')

# 컨테이너에는 .git 이 없으므로 호스트에서 구해 넘긴다 (코드가 커밋과 다르면 -dirty)
GIT_COMMIT=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no -- src benchmark config scripts 2>/dev/null)" ]; then
  GIT_COMMIT="${GIT_COMMIT}-dirty"
fi
GF_COMMIT=$(git -C ~/Geneformer rev-parse HEAD 2>/dev/null)

STAMP=$(date +%Y%m%dT%H%M%S)
OUTNAME=${OUT:-g3_${GRID}_${STAMP}.csv}
mkdir -p "$REPO/benchmark_results/logs" "$REPO/benchmark_results/geneformer_g3"
LOGFILE="$REPO/benchmark_results/logs/geneformer_g3_${GRID}_${STAMP}.log"

USER_ARGS=(--user "$(id -u):$(id -g)" -e HOME=/tmp)
if [ "${ASROOT:-0}" = "1" ]; then USER_ARGS=(); fi

EXTRA=()
[ -n "${LRS:-}" ] && EXTRA+=(--lrs "$LRS")
[ -n "${SEEDS:-}" ] && EXTRA+=(--seeds "$SEEDS")
[ "${KEEP_WORK:-0}" = "1" ] && EXTRA+=(--keep-work)

CMD=(docker run --rm --gpus "\"device=${GPU}\"" "${USER_ARGS[@]}"
  -e "SCFM_GIT_COMMIT=${GIT_COMMIT}" -e "GENEFORMER_COMMIT=${GF_COMMIT}"
  -e "SCFM_GPU_UUID=${GPU}" -e "SCFM_HOST=$(hostname)"
  -v "$REPO/data:/workspace/data:ro"
  -v ~/Geneformer:/workspace/Geneformer:ro
  -v "$REPO/config/config_geneformer.yaml:/workspace/config_geneformer.yaml:ro"
  -v "$REPO/src:/workspace/src:ro"
  -v "$REPO/benchmark:/workspace/benchmark:ro"
  -v "$REPO/benchmark_results:/workspace/benchmark_results"
  --entrypoint python scgpt-toolkit:v0.3-geneformer
  /workspace/benchmark/run_geneformer_sweep.py --config /workspace/config_geneformer.yaml
  --grid "$GRID" --out "/workspace/benchmark_results/geneformer_g3/${OUTNAME}" "${EXTRA[@]}")

if [ "${GO:-0}" != "1" ]; then
  echo "[DRY] host=$(hostname) GPU=${GPU} commit=${GIT_COMMIT} geneformer=${GF_COMMIT}"
  echo "[DRY] grid=${GRID} out=benchmark_results/geneformer_g3/${OUTNAME}"
  printf '%q ' "${CMD[@]}"; echo
  echo "(실행하려면 GO=1 을 앞에 붙이세요. 로그: $LOGFILE)"
  exit 0
fi
echo "[GO] 시작 $(date +%T) host=$(hostname) GPU=${GPU} commit=${GIT_COMMIT} grid=${GRID} out=${OUTNAME}"
"${CMD[@]}" 2>&1 | tee "$LOGFILE"
RC=${PIPESTATUS[0]}
echo "[GO] 종료 $(date +%T) rc=${RC} 로그=$LOGFILE"
exit $RC
