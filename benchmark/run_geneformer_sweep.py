"""
benchmark/run_geneformer_sweep.py
Geneformer 정식 sweep 러너 (G3). run_scfoundation_sweep.py 와 같은 구조(조합마다 별도 프로세스,
메인 CSV + per-type CSV)이되 Geneformer 어댑터를 부른다.

scFoundation 러너와 같은 점
  - reference subsample 함수: adapters.subsample_utils.stratified_subsample_indices(y, N, seed).
    y = 합친 adata 의 celltype 열 cat.codes(= load_data 가 만드는 celltype_id)에서 reference 세포만 뽑은 배열.
    같은 (seed, N)이면 scFoundation 과 같은 reference 세포가 뽑힌다(같은 데이터·같은 load_data 코드일 때).
  - 메인 CSV(benchmark/run_log.RUN_LOG_COLUMNS) + <out>_pertype.csv(type별 n_train 포함)
  - macro F1 = f1_score(average="macro", zero_division=0), accuracy = 일치 비율

Geneformer 고유 사항
  - 입력은 expm1 근사(원본 정수 count 가 아님) -> notes 에 기록.
  - 라벨->id 매핑은 어댑터가 정렬해서 고정(2026-11-19 labelorder), seed 는 어댑터 finetune 에서 건다(set_seed).
  - 미예측 세포(n_missing)는 오답으로 센다(분모에 포함). F1 의 라벨 집합에는 넣지 않는다.
  - peak_allocated_mb/peak_reserved_mb 열은 finetune 구간만이다. finetune+predict 전체 peak 는 notes 에 따로 적는다.
  - GPU UUID, 예측 파일 해시(pred_sha), 라벨 매핑 지문, 선택된 reference 세포 해시를 notes 에 적는다.
  - 학습 중간 산출물(체크포인트, run 당 약 1.6GB)은 성공/실패와 무관하게 끝나면 지운다. 남기려면 --keep-work.

사용 (컨테이너 안, scripts/ 의 래퍼 참고):
  python benchmark/run_geneformer_sweep.py --config config_geneformer.yaml --list --grid lr_n10     # 조합만 출력(GPU 불필요)
  python benchmark/run_geneformer_sweep.py --config config_geneformer.yaml --grid smoke --out <csv>
"""
import argparse
import copy
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("SCFM_SRC", str(_REPO_ROOT / "src")))
sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402

from benchmark import run_log as blog  # noqa: E402
from benchmark.memory_probe import measure  # noqa: E402

try:  # 조합 목록만 볼 때(--list)나 샌드박스에서는 torch 없이도 돈다
    import torch  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

_OVERRIDE_KEY_MAP = {"micro_batch_size": "batch_size"}

DEFAULT_LRS = (1e-5, 5e-5, 1e-4)
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


# ---------------------------------------------------------------------------
# 격자
# ---------------------------------------------------------------------------
def _grid(ns, lrs, seeds, epochs=10):
    """seed 가 바깥 반복이라 중간에 끊겨도 완성된 seed 단위로 남는다."""
    return [dict(lr=lr, seed=s, epochs=epochs, train_n_per_type=n) for s in seeds for n in ns for lr in lrs]


def grid_smoke(**_):
    return [dict(lr=5e-5, seed=42, epochs=1, train_n_per_type=10, n_query=100)]


def grid_repeat3(**_):
    """정식 코드의 같은 설정 반복(재현성 재확인): lr 5e-5, seed 42, N=10, 세 번."""
    return [dict(lr=5e-5, seed=42, epochs=10, train_n_per_type=10) for _ in range(3)]


def grid_lr_n10(lrs=DEFAULT_LRS, seeds=DEFAULT_SEEDS, **_):
    return _grid((10,), lrs, seeds)


def grid_lr_n50(lrs=DEFAULT_LRS, seeds=DEFAULT_SEEDS, **_):
    return _grid((50,), lrs, seeds)


def grid_lr_all(lrs=(5e-5,), seeds=(42, 43, 44), **_):  # 2026-11-20 lr_all
    """reference 전체(N=전체) 학습. 소요 시간과 메모리는 측정 전이라 기본은 lr 하나, seed 3개의 탐침이다."""
    return [dict(lr=lr, seed=s, epochs=10, train_n_per_type=None) for s in seeds for lr in lrs]


# 2026-11-20 memlever
_MEMLEVER_VARIANTS = (
    dict(),                                      # 기준: 배치 8, 분할/체크포인팅 없음
    dict(gradient_checkpointing=True),           # 체크포인팅(배치 8)
    dict(batch_size=4, grad_accum_steps=2),      # 마이크로 배치 4 x 누적 2 (유효 배치 8)
    dict(batch_size=2, grad_accum_steps=4),      # 마이크로 배치 2 x 누적 4 (유효 배치 8)
)


def grid_memlever(lrs=(5e-5,), seeds=(44, 46), **_):
    """메모리 절감 수단 동등성/메모리 시험. N=10, seed 44(finetune peak 최대)와 46(최소) 기준."""
    return [dict(lr=lr, seed=s, epochs=10, train_n_per_type=10, **v)
            for s in seeds for v in _MEMLEVER_VARIANTS for lr in lrs]


# 2026-11-20 memlever_all
def grid_memlever_all(lrs=(5e-5,), seeds=(42,), **_):
    """N=전체 + gradient checkpointing. 기존 lr_all(같은 lr, seed)과 같은 학습 셀이라 예측을 셀 단위로 비교할 수 있다."""
    return [dict(lr=lr, seed=s, epochs=10, train_n_per_type=None, gradient_checkpointing=True)
            for s in seeds for lr in lrs]


# 2026-11-21 cardfit_all
def grid_cardfit_all(lrs=(5e-5,), seeds=(42,), **_):
    """N=전체에서 기준과 체크포인팅을 한 카드에서 차례로. 기존 lr_all(같은 lr, seed)과 같은 학습 셀이다."""
    return [dict(lr=lr, seed=s, epochs=10, train_n_per_type=None, **v)
            for s in seeds for v in (dict(), dict(gradient_checkpointing=True)) for lr in lrs]


_GRID_FUNCS = {"smoke": grid_smoke, "repeat3": grid_repeat3, "lr_n10": grid_lr_n10, "lr_n50": grid_lr_n50,
               "lr_all": grid_lr_all, "memlever": grid_memlever, "memlever_all": grid_memlever_all, "cardfit_all": grid_cardfit_all}


# ---------------------------------------------------------------------------
# 서브샘플링 (scFoundation 과 같은 함수)
# ---------------------------------------------------------------------------
def subsample(adata, n_per_type, seed, n_query=0):
    """reference 는 type 별 최대 n_per_type 개(scFoundation 과 같은 stratified_subsample_indices),
    query 는 n_query 가 0/None 이면 전부, 아니면 seed 로 고정된 무작위 n_query 개.
    반환: (부분 adata, train_label_counts{celltype_id: 개수}, 선택 reference 세포 해시)."""
    from adapters.subsample_utils import stratified_subsample_indices

    batch = adata.obs["str_batch"].astype(str).to_numpy()
    ref_idx = np.flatnonzero(batch == "0")
    qry_idx = np.flatnonzero(batch == "1")
    y_all = adata.obs["celltype_id"].to_numpy()

    if n_per_type:
        sel = stratified_subsample_indices(y_all[ref_idx], int(n_per_type), int(seed))
        keep_ref = ref_idx[sel]
    else:
        keep_ref = ref_idx
    if n_query and int(n_query) < len(qry_idx):
        perm = np.random.RandomState([int(seed), 999]).permutation(len(qry_idx))
        keep_qry = qry_idx[np.sort(perm[: int(n_query)])]
    else:
        keep_qry = qry_idx

    u, c = np.unique(y_all[keep_ref], return_counts=True)
    train_counts = {int(k): int(v) for k, v in zip(u, c)}
    ref_ids = adata.obs_names[keep_ref].astype(str)
    ref_sha = hashlib.sha1("\n".join(ref_ids).encode()).hexdigest()[:10]
    sub = adata[np.sort(np.concatenate([keep_ref, keep_qry]))].copy()
    return sub, train_counts, ref_sha


# ---------------------------------------------------------------------------
# 환경 기록
# ---------------------------------------------------------------------------
def _gpu_uuid():
    """GPU 개체 식별(같은 모델명이라도 카드가 다를 수 있다). 래퍼가 넘긴 SCFM_GPU_UUID -> torch -> nvidia-smi -> NVIDIA_VISIBLE_DEVICES 순."""
    if os.environ.get("SCFM_GPU_UUID"):  # 2026-11-19 gpuuid
        return os.environ["SCFM_GPU_UUID"]
    try:
        if torch is not None and torch.cuda.is_available():
            u = getattr(torch.cuda.get_device_properties(0), "uuid", None)
            if u:
                return str(u)
    except Exception:
        pass
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=15)
        if r.returncode == 0:
            ids = [x.strip() for x in r.stdout.splitlines() if x.strip()]
            if ids:
                return ";".join(ids)
    except Exception:
        pass
    return os.environ.get("NVIDIA_VISIBLE_DEVICES", "")


def _mapping_fingerprint(prepared):
    """어댑터가 고정한 라벨->id 매핑의 지문(같은 설정 반복에서 같아야 한다)."""
    try:
        import pickle
        wd = Path(prepared["work_dir"])
        with open(wd / "reference_id_class_fixed.pkl", "rb") as f:
            d = pickle.load(f)
        return hashlib.sha1(json.dumps(sorted((int(k), str(v)) for k, v in d.items())).encode()).hexdigest()[:10]
    except Exception:
        return ""


def apply_overrides(base_cfg, override):
    cfg = copy.deepcopy(base_cfg)
    for k, v in override.items():
        cfg[_OVERRIDE_KEY_MAP.get(k, k)] = v
    return cfg


# ---------------------------------------------------------------------------
# 한 조합 실행
# ---------------------------------------------------------------------------
def run_one(cfg_base, override, csv_path, keep_work=False, run_dir=None, defer_cleanup=False):
    from adapters.geneformer_adapter import GeneformerAdapter
    from sklearn.metrics import f1_score

    cfg = apply_overrides(cfg_base, override)
    csv_path = Path(csv_path)
    run_id = blog.new_run_id()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if torch is not None else "cpu"
    seed = int(cfg.get("seed", 42))
    n_per_type = cfg.get("train_n_per_type")
    n_query = int(cfg.get("n_query", 0) or 0)
    celltype_col = cfg["celltype_col"]

    # 이 run 전용 작업 폴더(체크포인트 포함). 끝나면 지운다.
    # 2026-11-19 defer: 부모가 폴더를 정해 주면 그것을 쓰고, 삭제도 부모가 한다(자식이 쥔 파일은 NFS 에서 못 지움)
    run_dir = Path(run_dir) if run_dir else Path(cfg["output_dir"]) / f"g3_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg["output_dir"] = str(run_dir)

    env = blog.base_environment_fields()
    env["git_commit"] = os.environ.get("SCFM_GIT_COMMIT") or env.get("git_commit")
    rk = dict(
        run_id=run_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        model="geneformer", mode="finetune_predict",
        checkpoint=cfg.get("model_dir"), dataset=cfg.get("reference_path"),
        finetune_method="full_ft",
        # 2026-11-19 precision: classifier.py 와 어댑터에 fp16/bf16 설정이 없어(grep 확인) TrainingArguments 기본값(fp32)으로 학습한다
        precision=cfg.get("precision", "fp32"),
        micro_batch_size=cfg.get("batch_size"),
        grad_accum_steps=cfg.get("grad_accum_steps", ""),
        activation_checkpointing=bool(cfg.get("gradient_checkpointing", False)),
        lr=cfg.get("lr"), seed=seed,
        **env, **blog.gpu_fields(),
    )
    if "effective_batch_size" in blog.RUN_LOG_COLUMNS:
        rk["effective_batch_size"] = int(cfg.get("batch_size") or 0) * int(cfg.get("grad_accum_steps") or 1)
    notes = [f"n_per_type={n_per_type}", f"epochs={cfg.get('epochs')}", "input=expm1 근사",
             f"gpu_uuid={_gpu_uuid()}", f"cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES', '')}"]
    if os.environ.get("SCFM_HOST"):
        notes.append(f"host={os.environ['SCFM_HOST']}")
    if os.environ.get("GENEFORMER_COMMIT"):
        notes.append(f"geneformer_commit={os.environ['GENEFORMER_COMMIT']}")
    if n_query:
        notes.append(f"n_query={n_query}(부분 query: 정식 지표 아님)")
    stage_s = {}

    def _notes():
        return " | ".join(notes)

    def _fail(msg):
        blog.log_run(csv_path, status="error", error_message=msg[:900], notes=_notes(), **rk)

    try:
        try:
            adapter = GeneformerAdapter()
            t0 = time.time()
            adata, _raw, id2type, num_types = adapter.load_data(cfg)
            adata, vocab, model_configs = adapter.load_vocab_full(adata, cfg["model_dir"])
            # celltype_id: scFoundation 의 load_data 가 만드는 값과 같은 정의(합친 adata 의 celltype 열 cat.codes).
            # subsample 전에 전체 adata 로 만들어야 부분집합이어도 id 가 id2type 과 일치한다.
            codes = adata.obs[celltype_col].astype("category").cat.codes.to_numpy()
            labels_str = adata.obs[celltype_col].astype(str).to_numpy()
            if not all(str(id2type[int(c)]) == l for c, l in zip(codes[:2000], labels_str[:2000])):
                raise RuntimeError("celltype_id 와 id2type 불일치")
            adata.obs["celltype_id"] = codes
            rk["n_cells"] = int(adata.n_obs)
            rk["n_genes_input"] = int(adata.n_vars)
            try:
                rk["max_seq_len"] = int(model_configs["input_size"])
            except Exception:
                rk["max_seq_len"] = cfg.get("max_seq_len", "")
            adata, train_counts, ref_sha = subsample(adata, n_per_type, seed, n_query)
            notes.append(f"ref_sha={ref_sha}")
            notes.append(f"n_train={sum(train_counts.values())}")
            adata = adapter.preprocess(adata, cfg)
            # preprocess 가 세포를 제거했다면(어댑터 동작 미확인) 실제 학습에 들어가는 세포 수로 다시 센다
            _rm = (adata.obs["str_batch"].astype(str) == "0").to_numpy()
            _u, _c = np.unique(adata.obs["celltype_id"].to_numpy()[_rm], return_counts=True)
            _after = {int(k): int(v) for k, v in zip(_u, _c)}
            if _after != train_counts:
                notes.append(f"preprocess 후 reference {sum(train_counts.values())}->{sum(_after.values())}")
                train_counts = _after
            prepared = adapter.prepare_inputs(adata, cfg, vocab=vocab)
            prepared["train_label_counts"] = train_counts
            model = adapter.load_model(cfg, num_types, device, vocab=vocab, model_configs=model_configs)
            stage_s["prep"] = round(time.time() - t0, 1)
        except Exception as e:
            _fail(f"load/subsample/preprocess/prepare_inputs/load_model 실패: {e}\n{traceback.format_exc()[-500:]}")
            return

        holder = {}
        try:
            with measure(device) as mem:
                holder["model"] = adapter.finetune(model, prepared, cfg, device)
        except Exception as e:  # OOM 이 아닌 예외(measure 가 다시 던진 것)도 CSV 에 남긴다
            _fail(f"finetune 실패: {e}\n{traceback.format_exc()[-500:]}")
            return
        stage_s["finetune"] = round(mem.seconds, 1)
        if mem.status == "oom":
            blog.log_run(csv_path, status="oom", error_message=mem.error_message,
                         peak_allocated_mb=mem.peak_allocated_mb, peak_reserved_mb=mem.peak_reserved_mb,
                         total_seconds=round(mem.seconds, 2), notes=_notes(), **rk)
            return

        macro_f1 = accuracy = ""
        try:
            t1 = time.time()
            res = adapter.predict(holder["model"], adata, prepared, id2type, cfg, device)
            stage_s["predict"] = round(time.time() - t1, 1)
            # finetune+predict 전체 peak(measure 는 finetune 구간만 열에 넣는다)
            if torch is not None and torch.cuda.is_available():
                notes.append(f"peak_alloc_ft_pred_mb={round(torch.cuda.max_memory_allocated() / 2**20, 1)}")
                notes.append(f"peak_resv_ft_pred_mb={round(torch.cuda.max_memory_reserved() / 2**20, 1)}")

            y_true = res.obs[celltype_col].astype(str).to_numpy()
            pred_raw = res.obs["predictions"]
            missing = pred_raw.isna().to_numpy()
            # pandas 버전에 따라 astype(str) 이 NaN 을 문자열로 바꾸기도/그대로 두기도 해서, 미예측은 명시 토큰으로 바꾼다
            y_pred = pred_raw.where(~pred_raw.isna(), "__missing__").astype(str).to_numpy()
            labels = sorted(set(y_true) | set(y_pred[~missing]))
            macro_f1 = round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4)
            accuracy = round(float((y_true == y_pred).mean()), 4)  # 미예측("nan")은 오답
            notes.append(f"n_missing_pred={int(missing.sum())}")

            ids = res.obs["_scfm_cell_id"].astype(str).to_numpy() if "_scfm_cell_id" in res.obs.columns else res.obs_names.astype(str).to_numpy()
            order = np.argsort(ids)
            pred_sha = hashlib.sha1("\n".join(f"{ids[i]},{y_pred[i]}" for i in order).encode()).hexdigest()[:10]
            notes.append(f"pred_sha={pred_sha}")
            mfp = _mapping_fingerprint(prepared)
            if mfp:
                notes.append(f"label_map_fp={mfp}")

            # 예측 파일(작다): <out>_preds/<run_id>.csv
            pdir = csv_path.with_name(csv_path.stem + "_preds")
            pdir.mkdir(parents=True, exist_ok=True)
            import pandas as pd
            pd.DataFrame({"cell_id": ids, "true": y_true, "pred": y_pred,
                          "score": res.obs["pred_score"].to_numpy() if "pred_score" in res.obs.columns else ""}
                         ).to_csv(pdir / f"{run_id}.csv", index=False)

            _write_pertype(csv_path, run_id, cfg, rk, prepared, id2type, y_true, y_pred)
        except Exception as e:
            notes.append(f"predict/f1 계산 실패: {e}")
            blog.log_run(csv_path, status="error", error_message=f"predict/평가 실패: {e}\n{traceback.format_exc()[-500:]}"[:900],
                         peak_allocated_mb=mem.peak_allocated_mb, peak_reserved_mb=mem.peak_reserved_mb,
                         total_seconds=round(mem.seconds, 2), notes=_notes(), **rk)
            return

        notes.append("stage_s=" + ",".join(f"{k}:{v}" for k, v in stage_s.items()))
        blog.log_run(csv_path, status="success",
                     peak_allocated_mb=mem.peak_allocated_mb, peak_reserved_mb=mem.peak_reserved_mb,
                     seconds_per_epoch=round(mem.seconds / max(int(cfg.get("epochs", 1) or 1), 1), 2),
                     total_seconds=round(mem.seconds, 2),
                     macro_f1=macro_f1, accuracy=accuracy, notes=_notes(), **rk)
    finally:
        if not keep_work and not defer_cleanup:
            _cleanup_run_dir(run_dir)  # 2026-11-19 cleanup


def _cleanup_run_dir(run_dir, tries=3):
    """run 작업 폴더를 지운다. 삭제 에러는 숨기지 않고 출력하며, 1초 간격으로 재시도한다.
    그래도 남으면 경고만 출력한다(결과 기록은 이미 끝났으므로 run 자체를 실패로 만들지 않는다)."""
    errs = []

    def _onerr(func, path, exc_info):
        errs.append(f"{getattr(func, '__name__', func)} {path}: {exc_info[1]}")

    for _ in range(tries):
        errs.clear()
        shutil.rmtree(run_dir, onerror=_onerr)
        if not Path(run_dir).exists():
            return
        time.sleep(1)
    left = sum(1 for _ in Path(run_dir).rglob("*"))
    print(f"  [경고] 작업 폴더 삭제 불완전: {run_dir} (남은 항목 {left}개). 에러: {errs[:3]}", flush=True)


def _write_pertype(csv_path, run_id, cfg, rk, prepared, id2type, y_true, y_pred):
    from benchmark import pertype_metrics as ptm
    labels = [str(id2type[i]) for i in sorted(id2type)]
    train_counts = {str(id2type[k]): v for k, v in (prepared.get("train_label_counts") or {}).items()}
    meta = dict(run_id=run_id, scope=rk.get("finetune_method"), n_per_type=cfg.get("train_n_per_type", ""),
                seed=cfg.get("seed", 42), epochs=cfg.get("epochs", ""),
                micro_batch_size=rk.get("micro_batch_size"), lr=rk.get("lr"))
    ptm.write_pertype(Path(csv_path), meta, y_true, y_pred, labels, train_counts)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _load_cfg(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _csv_floats(s):
    return tuple(float(x) for x in s.split(",")) if s else None


def _csv_ints(s):
    return tuple(int(x) for x in s.split(",")) if s else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--grid", choices=sorted(_GRID_FUNCS))
    ap.add_argument("--lrs", help="쉼표 구분(예: 5e-5,1e-4). 없으면 격자 기본값")
    ap.add_argument("--seeds", help="쉼표 구분(예: 42,43,44). 없으면 격자 기본값")
    ap.add_argument("--out", help="메인 CSV 경로 (per-type 은 <out>_pertype.csv)")
    ap.add_argument("--list", action="store_true", help="조합만 출력하고 끝낸다(GPU 불필요)")
    ap.add_argument("--keep-work", action="store_true", help="run 별 작업 폴더(체크포인트)를 지우지 않는다")
    ap.add_argument("--override-json", help="(내부용) 한 조합을 이 프로세스에서 실행")
    ap.add_argument("--run-dir", help="(내부용) 이 조합의 작업 폴더. 지정되면 삭제는 부모 프로세스가 한다")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s", handlers=[logging.StreamHandler(sys.stdout)])
    logging.getLogger("adapters.geneformer_adapter").setLevel(logging.INFO)

    if args.override_json:  # 자식 프로세스: 조합 1개
        if not args.out:
            ap.error("--out 필요")
        run_one(_load_cfg(args.config), json.loads(args.override_json), Path(args.out), keep_work=args.keep_work,
                run_dir=args.run_dir, defer_cleanup=bool(args.run_dir))
        return

    if not args.grid:
        ap.error("--grid 필요")
    kw = {}
    if _csv_floats(args.lrs):
        kw["lrs"] = _csv_floats(args.lrs)
    if _csv_ints(args.seeds):
        kw["seeds"] = _csv_ints(args.seeds)
    combos = _GRID_FUNCS[args.grid](**kw)

    if args.list:
        print(f"grid={args.grid}: {len(combos)}개 조합")
        for i, c in enumerate(combos, 1):
            print(f"  [{i}] {c}")
        return
    if not args.out:
        ap.error("--out 필요")

    out_path = Path(args.out)
    this = str(Path(__file__).resolve())
    print(f"\n{len(combos)}개 조합 실행 (grid={args.grid}, 조합별 프로세스 격리) -> {out_path}", flush=True)
    n_fail = 0
    for i, ov in enumerate(combos, 1):
        print(f"\n######## [{i}/{len(combos)}] {ov} ########", flush=True)
        t0 = time.time()
        run_dir = Path(_load_cfg(args.config)["output_dir"]) / f"g3_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{i:03d}"
        cmd = [sys.executable, this, "--config", args.config, "--out", str(out_path),
               "--override-json", json.dumps(ov), "--run-dir", str(run_dir)]
        if args.keep_work:
            cmd.append("--keep-work")
        rc = subprocess.run(cmd).returncode
        if not args.keep_work:
            _cleanup_run_dir(run_dir)  # 자식이 끝나 파일이 풀린 뒤에 지운다
        if rc != 0:
            n_fail += 1
            print(f"  !! 비정상 종료 rc={rc} ({time.time() - t0:.1f}초) - 이 조합은 CSV 에 안 남았을 수 있음", flush=True)
        else:
            print(f"  완료 ({time.time() - t0:.1f}초)", flush=True)
    print(f"\n전체 완료: 비정상 종료 {n_fail}/{len(combos)}. 결과: {out_path}", flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
