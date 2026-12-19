"""GPU 메모리 예산에 맞춰 activation checkpointing 사용 여부를 고르는 선택기 (v1).

정책(11/02 정의 문서): micro-batch는 기본 유지 -> 메모리가 모자라면 checkpointing을 먼저 켠다
-> 그래도 모자라면 시작 전에 이유와 함께 거부한다. micro-batch 축소는 결과가 달라질 수 있어
(11/03: 8x1 > 4x2 > 2x4) 자동으로 하지 않는다.

추정치는 Brain 데이터셋(reference 7,844셀)에서 잰 peak_allocated(MiB)에서 가져왔다.
세포당 발현 유전자가 이보다 훨씬 긴 데이터셋에서는 낙관적일 수 있다(승인 시험으로 확인한다).
카드 총 용량의 10%를 여유로 남긴다: 3090에서 마진 0.7%는 OOM, 2080 Ti에서 마진 8.6%는 통과했다.
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

SAFETY_FRACTION = 0.10

# 모델별 checkpointing 설정 키 (adapters 확인 필요: scfoundation은 grep으로 확정할 것)
CKPT_KEY = {
    "scgpt": "activation_checkpointing",
    "geneformer": "gradient_checkpointing",
    "scfoundation": "activation_checkpointing",
}


def _scgpt(cfg: dict) -> Tuple[float, float, bool, str]:
    b = int(cfg.get("batch_size", 8))
    # fp16, max_seq_len 3001, 전체 파라미터 학습. batch 8/12/16 측정(9/16)으로 맞춘 선형식.
    return 878 + 1137 * b, 779 + 174 * b, True, "scGPT fp16 (Brain 9/16 측정: batch 8 9.74GB, 16 18.63GB; ckpt batch 32 6.17GB)"


def _geneformer(cfg: dict) -> Tuple[float, float, bool, str]:
    b = int(cfg.get("batch_size", 8))
    n = cfg.get("train_n_per_type")
    small = n is not None and int(n) <= 10
    no8, ck8 = (17744.0, 3584.0) if small else (23976.0, 4378.0)  # batch 8 기준 MiB
    s = b / 8.0
    note = "Geneformer V2-104M fp32 (Brain 11/20 측정: N=전체 23,976/4,378 MiB, N=10 17,744/약 3,584 MiB, batch에 비례 환산)"
    return no8 * s, ck8 * s, True, note


def _scfoundation(cfg: dict) -> Tuple[float, float, bool, str]:
    b = int(cfg.get("batch_size", 8))
    u = int(cfg.get("scfoundation_unfrozen_layers", 2))
    u = max(0, min(12, u))
    no = (3553.0 + 1263.0 * (max(u, 2) - 2)) * (b / 8.0)  # u=2: 3,553 MiB(9/23), u=12: 약 16,183 MiB(Brain full 15.8GB)
    if u >= 4:
        ratio = 0.62 + (0.27 - 0.62) * (u - 4) / 8.0       # u=4 -38%, u=12 -73%(11/04), 사이는 선형 보간(추정)
        return no, no * ratio, True, "scFoundation (Brain 측정; 4~12 block 사이 값은 보간 추정)"
    return no, no, False, "scFoundation: 학습 block 3 이하에서는 checkpointing 이득 없음(11/04)"


PROFILES: Dict[str, Callable[[dict], Tuple[float, float, bool, str]]] = {
    "scgpt": _scgpt, "geneformer": _geneformer, "scfoundation": _scfoundation,
}


@dataclass
class Decision:
    model: str
    action: str          # as_is | enable_checkpointing | refuse | user_setting | no_profile
    total_mib: float
    usable_mib: float
    est_no_ckpt_mib: float = 0.0
    est_ckpt_mib: float = 0.0
    overrides: dict = field(default_factory=dict)
    message: str = ""


def _gib(mib: float) -> str:
    return f"{mib / 1024:.1f}GiB"


def resolve_budget_mib(cfg: dict, detect: Optional[Callable[[], float]] = None) -> Optional[float]:
    """memory_budget_gb: 없음(null) -> None(선택기 끔), 'auto' -> 카드 총 용량, 숫자 -> GiB로 해석."""
    v = cfg.get("memory_budget_gb")
    if v is None or v is False:
        return None
    if isinstance(v, str) and v.strip().lower() == "auto":
        return float(detect()) if detect else None
    return float(v) * 1024.0


def detect_total_mib() -> float:
    import torch
    return torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0)


def choose(model: str, cfg: dict, total_mib: float, safety: float = SAFETY_FRACTION) -> Decision:
    usable = total_mib * (1.0 - safety)
    if model not in PROFILES:
        return Decision(model, "no_profile", total_mib, usable,
                        message=f"{model}: 메모리 추정 근거가 없어 설정을 바꾸지 않습니다.")
    no, ck, gain, note = PROFILES[model](cfg)
    key = CKPT_KEY[model]
    d = Decision(model, "as_is", total_mib, usable, est_no_ckpt_mib=no, est_ckpt_mib=ck)
    if cfg.get(key) is not None:  # 사용자가 직접 정했으면 존중하고 부족해 보이면 경고만(null이면 선택기에 맡김)
        want = bool(cfg[key])
        need = ck if want else no
        d.action = "user_setting"
        d.message = (f"{key}={want}를 사용자가 지정했습니다. 예상 최대 메모리 {_gib(need)}, 사용 가능 {_gib(usable)}"
                     + (" -> 부족할 수 있습니다." if need > usable else " -> 들어갑니다."))
        return d
    if no <= usable:
        d.overrides = {key: False}  # 기록용: 선택기가 끈 상태로 정했음을 resolved_config에 남긴다
        d.message = f"예상 최대 메모리 {_gib(no)}가 사용 가능 {_gib(usable)}(카드 {_gib(total_mib)}의 90%) 안에 들어가 설정을 바꾸지 않습니다."
        return d
    if gain and ck <= usable:
        d.action = "enable_checkpointing"
        d.overrides = {key: True}
        d.message = (f"예상 최대 메모리 {_gib(no)}가 사용 가능 {_gib(usable)}를 넘어 {key}=True를 켭니다"
                     f"(예상 {_gib(ck)}, 학습 시간은 늘 수 있고 결과는 같은 GPU에서 같게 나옵니다).")
        return d
    d.action = "refuse"
    best = ck if gain else no
    d.message = (f"예상 최대 메모리 {_gib(best)}가 사용 가능 {_gib(usable)}(카드 {_gib(total_mib)}의 90%)를 넘습니다. "
                 f"micro-batch를 줄이거나 더 큰 GPU를 사용하세요. 근거: {note}")
    return d


def apply_decision(cfg: dict, decision: Decision) -> dict:
    out = dict(cfg)
    out.update(decision.overrides)
    return out
