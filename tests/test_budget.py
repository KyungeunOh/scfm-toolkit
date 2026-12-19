import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pipeline.budget import choose, resolve_budget_mib, apply_decision

# 카드 총 용량 MiB (실측 총 용량: 3090 24,156, 2080 Ti 약 10.57GiB=10,824, A6000 약 48GB)
C3090, C2080, CA6000 = 24156.0, 10824.0, 48000.0


def test_geneformer_full_matches_observed_outcomes():
    cfg = {"batch_size": 8}
    assert choose("geneformer", cfg, C3090).action == "enable_checkpointing"   # 실제로 기준 설정이 OOM
    assert choose("geneformer", cfg, C2080).action == "enable_checkpointing"   # checkpointing으로 완주
    assert choose("geneformer", cfg, CA6000).action == "as_is"                 # 기준 설정이 A6000에서 완주


def test_scfoundation_scopes():
    full = {"batch_size": 8, "scfoundation_unfrozen_layers": 12}
    assert choose("scfoundation", full, C3090).action == "as_is"               # Brain full 15.8GB가 24GB에서 완주
    assert choose("scfoundation", full, C2080).action == "enable_checkpointing"
    two = {"batch_size": 8, "scfoundation_unfrozen_layers": 2}
    assert choose("scfoundation", two, C2080).action == "as_is"                # 2-block은 11GB에서도 완주


def test_scgpt_batch():
    assert choose("scgpt", {"batch_size": 8}, C3090).action == "as_is"
    assert choose("scgpt", {"batch_size": 8}, C2080).action == "enable_checkpointing"
    assert choose("scgpt", {"batch_size": 32}, C3090).action == "enable_checkpointing"  # 24GB에서 batch 32 no-ckpt는 OOM(9/16)


def test_refuse_and_user_setting_and_budget():
    d = choose("geneformer", {"batch_size": 8}, 4000.0)
    assert d.action == "refuse" and "micro-batch" in d.message
    u = choose("geneformer", {"batch_size": 8, "gradient_checkpointing": False}, C3090)
    assert u.action == "user_setting" and "부족할 수 있습니다" in u.message and not u.overrides
    assert resolve_budget_mib({}) is None
    assert resolve_budget_mib({"memory_budget_gb": 12}) == 12 * 1024.0
    assert resolve_budget_mib({"memory_budget_gb": "auto"}, detect=lambda: 24156.0) == 24156.0
    cfg = apply_decision({"batch_size": 8}, choose("geneformer", {"batch_size": 8}, C3090))
    assert cfg["gradient_checkpointing"] is True


def test_unknown_model():
    assert choose("other", {}, C3090).action == "no_profile"


def test_null_means_unset_and_string_is_user_setting():
    d = choose("geneformer", {"batch_size": 8, "gradient_checkpointing": None}, C3090)
    assert d.action == "enable_checkpointing" and d.overrides == {"gradient_checkpointing": True}
    # 문자열(예: "auto")은 어댑터에서 참으로 읽히므로 사용자 지정으로 취급한다
    assert choose("geneformer", {"batch_size": 8, "gradient_checkpointing": "auto"}, C3090).action == "user_setting"
    assert choose("geneformer", {"batch_size": 8}, 48000.0).overrides == {"gradient_checkpointing": False}
