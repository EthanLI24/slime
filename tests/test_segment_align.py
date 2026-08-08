"""Unit tests for the absolute-risk segment gate and safe-region alignment.

These are pure-torch tests (no Megatron / no cluster). They are skipped when
torch is unavailable.
"""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from slime.utils.ppo_utils import compute_rollout_align_loss  # noqa: E402
from slime.utils.segment_gate import (  # noqa: E402
    SegmentGateConfig,
    analyze_segment_gate,
    apply_segment_pg_weights,
    build_reference_payload,
    calibrate_segment_gate,
    compute_segment_repair_loss,
    exact_higher_quantiles,
    load_fixed_segment_gate_policy,
    load_partial_state,
    load_segment_gate_state,
    local_gate_statistics,
    materialize_segment_weights,
    merge_reference_shards,
    new_partial_state,
    parse_fixed_segment_gate_policy,
    partial_shard_dir,
    reconcile_partial_state,
    remove_reference_shards,
    resolve_segment_repair_batch_tau,
    resolve_segment_repair_tau,
    save_partial_state,
    save_reference_round_shard,
    save_segment_gate_state,
    segment_gate_fingerprint,
    segment_gate_is_active,
    select_budgeted_segments,
    snapshot_fixed_segment_gate_policy,
    validate_final_state_resume,
    validate_partial_shards,
    validate_segment_gate_training_args,
    validate_segment_repair_training_args,
)


def _fixed_policy_payload(*, apply_scope="q3", activation_rollout=75, weight_min=0.1):
    return {
        "schema_version": 1,
        "algorithm": "absolute_risk_segment_gate_v1",
        "delta_definition": "old_train_logprob_minus_rollout_logprob",
        "window_size": 128,
        "activation_rollout": activation_rollout,
        "apply_scope": apply_scope,
        "weight_min": weight_min,
        "budget_max": 0.25,
        "thresholds": {
            "tau_deep": 1.459674596786499,
            "tau_repair": 0.5251059532165527,
            "x1": {
                "active": True,
                "theta_ref": 0.07388893514871597,
                "theta_full": 0.17912808060646057,
            },
            "x2": {
                "active": True,
                "theta_ref": 0.0234375,
                "theta_full": 0.046875,
            },
        },
        "provenance": {"source": "unit test"},
    }


def _reference_config(**kwargs):
    defaults = dict(
        window_size=2,
        apply_scope="q3",
        ref_start_rollout=0,
        ref_rounds=1,
        target_fpr=0.25,
        quantile_deep=0.75,
        quantile_repair=0.5,
        quantile_full=0.875,
        weight_min=0.1,
        budget_max=1.0,
    )
    defaults.update(kwargs)
    return SegmentGateConfig(**defaults)


def _calibrated_state():
    config = _reference_config()
    depths = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0, 2.0]
    raw_delta = torch.tensor([value for depth in depths for value in (-depth, -depth)])
    payload = build_reference_payload(
        raw_delta_list=[raw_delta],
        advantages_list=[torch.full_like(raw_delta, -1.0)],
        loss_masks=[torch.ones_like(raw_delta)],
        window_size=config.window_size,
    )
    state = calibrate_segment_gate(
        reference_rounds=[payload],
        collected_rollout_ids=[0],
        config=config,
    )
    return config, state, payload


def test_fixed_policy_loads_all_runtime_controls_and_has_independent_activation(tmp_path):
    policy_path = tmp_path / "fixed.json"
    policy_path.write_text(json.dumps(_fixed_policy_payload(apply_scope="whole")), encoding="utf-8")

    policy = load_fixed_segment_gate_policy(policy_path)

    assert policy.config.mode == "fixed"
    assert policy.config.window_size == 128
    assert policy.config.apply_scope == "whole"
    assert policy.config.weight_min == pytest.approx(0.1)
    assert policy.config.budget_max == pytest.approx(0.25)
    assert policy.config.activation_rollout == 75
    assert policy.state["thresholds"]["tau_deep"] == pytest.approx(1.459674596786499)
    assert not segment_gate_is_active(policy.config, 74)
    assert segment_gate_is_active(policy.config, 75)
    assert segment_gate_is_active(policy.config, 100)


def test_fixed_policy_fingerprint_tracks_behavior_but_not_provenance():
    base = _fixed_policy_payload()
    changed_provenance = _fixed_policy_payload()
    changed_provenance["provenance"] = {"source": "different pilot"}
    changed_scope = _fixed_policy_payload(apply_scope="whole")
    changed_weight = _fixed_policy_payload(weight_min=0.3)

    base_policy = parse_fixed_segment_gate_policy(base)
    assert parse_fixed_segment_gate_policy(changed_provenance).fingerprint == base_policy.fingerprint
    assert parse_fixed_segment_gate_policy(changed_scope).fingerprint != base_policy.fingerprint
    assert parse_fixed_segment_gate_policy(changed_weight).fingerprint != base_policy.fingerprint


def test_fixed_policy_snapshot_keeps_multiple_debug_configs_without_blocking(tmp_path):
    first = parse_fixed_segment_gate_policy(_fixed_policy_payload())
    second = parse_fixed_segment_gate_policy(_fixed_policy_payload(weight_min=0.3))

    first_path, first_existing = snapshot_fixed_segment_gate_policy(tmp_path, first)
    second_path, second_existing = snapshot_fixed_segment_gate_policy(tmp_path, second)

    assert first_existing == []
    assert first_path.exists()
    assert second_path.exists()
    assert second_existing == [first_path]
    assert load_fixed_segment_gate_policy(first_path).fingerprint == first.fingerprint
    assert load_fixed_segment_gate_policy(second_path).fingerprint == second.fingerprint


def test_fixed_policy_is_numerically_equivalent_to_the_same_manual_gate_state():
    payload = _fixed_policy_payload(weight_min=0.1)
    payload["window_size"] = 4
    payload["thresholds"] = {
        "tau_deep": 1.0,
        "tau_repair": 0.5,
        "x1": {"active": True, "theta_ref": 0.5, "theta_full": 1.5},
        "x2": {"active": False, "theta_ref": 0.0, "theta_full": 0.0},
    }
    policy = parse_fixed_segment_gate_policy(payload)
    manual_config = _reference_config(window_size=4, apply_scope="q3", weight_min=0.1)
    manual_state = {"thresholds": payload["thresholds"]}
    raw_delta = [torch.tensor([-2.0, -2.0, 0.5, 0.5])]
    advantages = [torch.full((4,), -1.0)]
    masks = [torch.ones(4)]

    def analyze(config, state):
        return analyze_segment_gate(
            raw_delta_list=raw_delta,
            advantages_list=advantages,
            loss_masks=masks,
            state=state,
            config=config,
            tis_clip_low=0.0,
            tis_clip_high=2.0,
            dp_rank=0,
        )

    fixed_analysis = analyze(policy.config, policy.state)
    manual_analysis = analyze(manual_config, manual_state)
    assert torch.equal(fixed_analysis.candidate_keys, manual_analysis.candidate_keys)
    assert torch.equal(fixed_analysis.candidate_flat_indices, manual_analysis.candidate_flat_indices)
    assert torch.allclose(fixed_analysis.candidate_stats, manual_analysis.candidate_stats)
    assert torch.allclose(fixed_analysis.candidate_weights, manual_analysis.candidate_weights)
    assert fixed_analysis.denominator == pytest.approx(manual_analysis.denominator)
    assert fixed_analysis.proposed_pg_cost == pytest.approx(manual_analysis.proposed_pg_cost)

    fixed_accepted = select_budgeted_segments(
        candidate_keys=fixed_analysis.candidate_keys,
        candidate_e=fixed_analysis.candidate_stats[:, 0],
        candidate_pg_cost=fixed_analysis.candidate_stats[:, 1],
        denominator=fixed_analysis.denominator,
        budget_max=policy.config.budget_max,
    )
    manual_accepted = select_budgeted_segments(
        candidate_keys=manual_analysis.candidate_keys,
        candidate_e=manual_analysis.candidate_stats[:, 0],
        candidate_pg_cost=manual_analysis.candidate_stats[:, 1],
        denominator=manual_analysis.denominator,
        budget_max=manual_config.budget_max,
    )
    assert torch.equal(fixed_accepted, manual_accepted)

    fixed_weights = materialize_segment_weights(
        raw_delta_list=raw_delta,
        loss_masks=masks,
        analysis=fixed_analysis,
        accepted_candidate_mask=fixed_accepted,
    )
    manual_weights = materialize_segment_weights(
        raw_delta_list=raw_delta,
        loss_masks=masks,
        analysis=manual_analysis,
        accepted_candidate_mask=manual_accepted,
    )
    assert torch.equal(fixed_weights[0], manual_weights[0])
    assert local_gate_statistics(fixed_analysis, fixed_accepted) == local_gate_statistics(
        manual_analysis, manual_accepted
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda payload: payload.update(schema_version=2), "schema"),
        (lambda payload: payload.update(delta_definition="current_minus_rollout"), "delta_definition"),
        (lambda payload: payload.update(apply_scope="random"), "apply_scope"),
        (lambda payload: payload.update(weight_min=float("nan")), "finite"),
        (lambda payload: payload.update(budget_max=1.1), "budget_max"),
        (lambda payload: payload.update(activation_rollout=-1), "activation_rollout"),
        (
            lambda payload: payload["thresholds"].update(tau_deep=0.5, tau_repair=0.5),
            "tau_deep must be greater",
        ),
        (
            lambda payload: payload["thresholds"]["x1"].update(theta_full=0.01),
            "theta_full > theta_ref",
        ),
        (
            lambda payload: (
                payload["thresholds"]["x1"].update(active=False),
                payload["thresholds"]["x2"].update(active=False),
            ),
            "at least one active",
        ),
    ],
)
def test_fixed_policy_rejects_invalid_behavior_fields(mutate, message):
    payload = _fixed_policy_payload()
    mutate(payload)
    with pytest.raises(ValueError, match=message):
        parse_fixed_segment_gate_policy(payload)


def test_fixed_policy_and_calibration_state_are_not_interchangeable(tmp_path):
    config, state, _ = _calibrated_state()
    calibration_path = tmp_path / "calibration.json"
    fixed_path = tmp_path / "fixed.json"
    save_segment_gate_state(calibration_path, state)
    fixed_path.write_text(json.dumps(_fixed_policy_payload()), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown fields"):
        load_fixed_segment_gate_policy(calibration_path)
    with pytest.raises(ValueError, match="fingerprint"):
        load_segment_gate_state(fixed_path, config)


def test_checked_in_a3_fixed_policies_differ_only_by_apply_scope():
    policy_dir = Path(__file__).resolve().parents[1] / "scripts" / "segments" / "configs"
    whole = json.loads((policy_dir / "a3-whole.fixed.json").read_text(encoding="utf-8"))
    vanilla = json.loads((policy_dir / "a3-vanilla.fixed.json").read_text(encoding="utf-8"))

    assert whole.pop("apply_scope") == "whole"
    assert vanilla.pop("apply_scope") == "q3"
    assert whole == vanilla


def test_reference_payload_respects_masks_tail_segments_and_advantage():
    config = _reference_config(window_size=4)
    raw_delta = [
        torch.tensor([-9.0, -1.0, 1.0, -2.0, -3.0]),
        torch.tensor([-4.0, -4.0]),
    ]
    advantages = [torch.full((5,), -1.0), torch.ones(2)]
    masks = [torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0]), torch.ones(2)]
    payload = build_reference_payload(
        raw_delta_list=raw_delta,
        advantages_list=advantages,
        loss_masks=masks,
        window_size=config.window_size,
    )

    # The masked -9 token is excluded. The positive-advantage sample contributes
    # to token depth calibration, but not to A<0 segment features.
    assert torch.allclose(
        payload["all_negative_depths"],
        torch.tensor([1.0, 2.0, 3.0, 4.0, 4.0]),
    )
    assert payload["num_eligible_segments"] == 2
    assert payload["segment_valid_counts"].tolist() == [3, 1]
    assert payload["segment_x1"].tolist() == pytest.approx([2 / 3, 3.0])
    assert payload["eligible_negative_depths"].tolist() == [1.0, 2.0, 3.0]
    assert payload["eligible_negative_segment_ids"].tolist() == [0, 0, 1]


def test_reference_calibration_controls_empirical_union_fpr():
    config, state, payload = _calibrated_state()

    assert state["thresholds"]["union_fpr"] <= config.target_fpr
    assert state["thresholds"]["x1"]["active"]
    assert state["counts"]["eligible_segments"] == payload["num_eligible_segments"]
    assert state["thresholds"]["tau_deep"] == pytest.approx(1.0)
    assert state["thresholds"]["tau_repair"] == pytest.approx(0.5)
    for feature_name in ("x1", "x2"):
        feature = state["thresholds"][feature_name]
        if not feature["active"]:
            assert feature["marginal_fpr"] == 0.0


def test_reference_calibration_rejects_two_degenerate_features():
    config = _reference_config()
    raw_delta = torch.full((16,), -1.0)
    payload = build_reference_payload(
        raw_delta_list=[raw_delta],
        advantages_list=[torch.full_like(raw_delta, -1.0)],
        loss_masks=[torch.ones_like(raw_delta)],
        window_size=config.window_size,
    )

    with pytest.raises(ValueError, match="features are degenerate"):
        calibrate_segment_gate(
            reference_rounds=[payload],
            collected_rollout_ids=[0],
            config=config,
        )


def test_exact_higher_quantiles_match_torch_with_duplicates_and_boundaries():
    values = torch.tensor([4.0, 1.0, 4.0, 2.0, 3.0, 4.0])
    quantiles = [0.0, 0.2, 0.5, 0.95, 1.0]
    actual = exact_higher_quantiles(values, quantiles)
    expected = [torch.quantile(values, quantile, interpolation="higher").item() for quantile in quantiles]
    assert actual == expected


def test_exact_higher_quantiles_support_more_than_2_to_24_values(monkeypatch):
    values = torch.zeros((1 << 24) + 1, dtype=torch.float32)
    values[-1] = 1.0

    def forbidden_torch_quantile(*args, **kwargs):
        raise AssertionError("exact_higher_quantiles must not call torch.quantile")

    monkeypatch.setattr(torch, "quantile", forbidden_torch_quantile)
    assert exact_higher_quantiles(values, [0.5, 1.0], inplace=True) == [0.0, 1.0]


def test_segment_weight_is_continuous_and_only_applies_to_q3_tokens():
    config = _reference_config(window_size=4, weight_min=0.1)
    state = {
        "thresholds": {
            "tau_deep": 1.0,
            "x1": {
                "theta_ref": 0.5,
                "theta_full": 1.5,
                "active": True,
            },
            "x2": {
                "theta_ref": 0.0,
                "theta_full": 0.0,
                "active": False,
            },
        }
    }
    # Segment mean is -0.75 => x1=0.75 => e=0.25 => w=0.775.
    raw_delta = [torch.tensor([-2.0, -2.0, 0.5, 0.5])]
    advantages = [torch.full((4,), -1.0)]
    masks = [torch.ones(4)]
    analysis = analyze_segment_gate(
        raw_delta_list=raw_delta,
        advantages_list=advantages,
        loss_masks=masks,
        state=state,
        config=config,
        tis_clip_low=0.0,
        tis_clip_high=2.0,
        dp_rank=0,
    )
    weights = materialize_segment_weights(
        raw_delta_list=raw_delta,
        loss_masks=masks,
        analysis=analysis,
        accepted_candidate_mask=torch.ones(analysis.num_candidates, dtype=torch.bool),
    )

    assert analysis.num_candidates == 1
    assert analysis.candidate_stats[0, 0].item() == pytest.approx(0.25)
    assert torch.allclose(weights[0], torch.tensor([0.775, 0.775, 1.0, 1.0]))


def test_whole_scope_applies_weight_and_budget_cost_to_q3_and_q4_tokens():
    config = _reference_config(window_size=2, apply_scope="whole", weight_min=0.1)
    state = {
        "thresholds": {
            "tau_deep": 1.0,
            "x1": {
                "theta_ref": 0.0,
                "theta_full": 1.0,
                "active": True,
            },
            "x2": {
                "theta_ref": 0.0,
                "theta_full": 0.0,
                "active": False,
            },
        }
    }
    raw_delta = [torch.tensor([-2.0, 1.0])]
    advantages = [torch.full((2,), -1.0)]
    masks = [torch.ones(2)]
    analysis = analyze_segment_gate(
        raw_delta_list=raw_delta,
        advantages_list=advantages,
        loss_masks=masks,
        state=state,
        config=config,
        tis_clip_low=0.2,
        tis_clip_high=2.0,
        dp_rank=0,
    )
    weights = materialize_segment_weights(
        raw_delta_list=raw_delta,
        loss_masks=masks,
        analysis=analysis,
        accepted_candidate_mask=torch.ones(analysis.num_candidates, dtype=torch.bool),
    )

    # x1=0.5 -> e=0.5 -> weight=0.55. Whole scope applies the same segment
    # weight to the negative-delta Q3 token and positive-delta Q4 token.
    expected_tis = torch.exp(raw_delta[0]).clamp(min=0.2, max=2.0)
    assert analysis.apply_scope == "whole"
    assert analysis.q3_tokens == 1
    assert analysis.applied_tokens == 2
    assert torch.allclose(weights[0], torch.tensor([0.55, 0.55]))
    assert analysis.candidate_stats[0, 1].item() == pytest.approx((1.0 - 0.55) * expected_tis.sum().item())
    assert analysis.candidate_stats[0, 2].item() == pytest.approx((1.0 - 0.55) * 2)
    assert analysis.candidate_stats[0, 3].item() == pytest.approx(1.0 - 0.55)
    accepted = select_budgeted_segments(
        candidate_keys=analysis.candidate_keys,
        candidate_e=analysis.candidate_stats[:, 0],
        candidate_pg_cost=analysis.candidate_stats[:, 1],
        denominator=analysis.denominator,
        budget_max=0.25,
    )
    assert not accepted.any()

    statistics = local_gate_statistics(
        analysis,
        torch.ones(analysis.num_candidates, dtype=torch.bool),
    )
    assert statistics["applied_weight_sum"] / statistics["applied_tokens"] == pytest.approx(0.55)
    assert statistics["q3_weight_sum"] / statistics["q3_tokens"] == pytest.approx(0.55)


def test_apply_scope_does_not_change_reference_calibration_fingerprint():
    q3_config = _reference_config(apply_scope="q3")
    whole_config = replace(q3_config, apply_scope="whole")
    assert segment_gate_fingerprint(q3_config) == segment_gate_fingerprint(whole_config)


def test_positive_advantage_and_fully_masked_segments_are_not_gated():
    config = _reference_config(window_size=2)
    _, state, _ = _calibrated_state()
    raw_delta = [torch.full((4,), -5.0)]
    analysis = analyze_segment_gate(
        raw_delta_list=raw_delta,
        advantages_list=[torch.tensor([1.0, 1.0, -1.0, -1.0])],
        loss_masks=[torch.tensor([1.0, 1.0, 0.0, 0.0])],
        state=state,
        config=config,
        tis_clip_low=0.0,
        tis_clip_high=2.0,
        dp_rank=0,
    )
    weights = materialize_segment_weights(
        raw_delta_list=raw_delta,
        loss_masks=[torch.tensor([1.0, 1.0, 0.0, 0.0])],
        analysis=analysis,
        accepted_candidate_mask=torch.zeros(analysis.num_candidates, dtype=torch.bool),
    )

    assert analysis.num_candidates == 0
    assert torch.equal(weights[0], torch.ones(4))


def test_budget_cost_uses_the_same_clamped_tis_weights_as_loss():
    config = _reference_config(window_size=2, weight_min=0.1)
    state = {
        "thresholds": {
            "tau_deep": 1.0,
            "x1": {
                "theta_ref": 0.0,
                "theta_full": 1.0,
                "active": True,
            },
            "x2": {
                "theta_ref": 0.0,
                "theta_full": 0.0,
                "active": False,
            },
        }
    }
    raw_delta = [torch.tensor([-2.0, 1.0])]
    advantages = [torch.full((2,), -1.0)]
    masks = [torch.ones(2)]
    analysis = analyze_segment_gate(
        raw_delta_list=raw_delta,
        advantages_list=advantages,
        loss_masks=masks,
        state=state,
        config=config,
        tis_clip_low=0.2,
        tis_clip_high=2.0,
        dp_rank=0,
    )

    expected_tis = torch.exp(raw_delta[0]).clamp(min=0.2, max=2.0)
    # x1=0.5 -> e=0.5 -> weight=0.55. Only the negative-delta token
    # contributes to removable Q3 PG mass.
    assert analysis.denominator == pytest.approx(expected_tis.sum().item())
    assert analysis.candidate_stats[0, 1].item() == pytest.approx((1.0 - 0.55) * expected_tis[0].item())


def test_vectorized_runtime_matches_scalar_segment_oracle():
    config = _reference_config(window_size=3, weight_min=0.2)
    state = {
        "thresholds": {
            "tau_deep": 1.0,
            "x1": {
                "theta_ref": 0.2,
                "theta_full": 1.2,
                "active": True,
            },
            "x2": {
                "theta_ref": 0.2,
                "theta_full": 0.8,
                "active": True,
            },
        }
    }
    raw_delta = [
        torch.tensor([-2.0, 0.4, -0.5, -3.0, 2.0]),
        torch.tensor([-4.0, -4.0, -4.0, -2.0]),
    ]
    advantages = [
        torch.full((5,), -1.0),
        torch.tensor([1.0, 1.0, 1.0, -1.0]),
    ]
    masks = [
        torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]),
        torch.ones(4),
    ]
    analysis = analyze_segment_gate(
        raw_delta_list=raw_delta,
        advantages_list=advantages,
        loss_masks=masks,
        state=state,
        config=config,
        tis_clip_low=0.1,
        tis_clip_high=2.0,
        dp_rank=3,
    )

    expected_keys = []
    expected_stats = []
    expected_weights = [torch.ones_like(delta) for delta in raw_delta]
    for sample_index, (delta, advantage, mask) in enumerate(zip(raw_delta, advantages, masks, strict=True)):
        tis = torch.exp(delta).clamp(min=0.1, max=2.0)
        for segment_index, start in enumerate(range(0, delta.numel(), 3)):
            end = min(start + 3, delta.numel())
            valid = mask[start:end] > 0
            if not valid.any() or advantage[start:end][valid].mean().item() >= 0:
                continue
            valid_delta = delta[start:end][valid]
            x1 = -valid_delta.mean().item()
            x2 = (valid_delta < -1.0).float().mean().item()
            e = max((x1 - 0.2) / 1.0, (x2 - 0.2) / 0.6)
            if e <= 0:
                continue
            weight = 1.0 - 0.8 * min(e, 1.0)
            q3 = valid & (delta[start:end] < 0)
            pg_cost = ((1.0 - weight) * tis[start:end] * q3).sum().item()
            token_removed = ((1.0 - weight) * q3.sum()).item()
            expected_keys.append([3, sample_index, segment_index])
            expected_stats.append([e, pg_cost, token_removed, token_removed])
            expected_weights[sample_index][start:end][q3] = weight

    assert analysis.candidate_keys.tolist() == expected_keys
    assert torch.allclose(
        analysis.candidate_stats,
        torch.tensor(expected_stats, dtype=torch.float64),
        atol=1e-6,
    )
    actual_weights = materialize_segment_weights(
        raw_delta_list=raw_delta,
        loss_masks=masks,
        analysis=analysis,
        accepted_candidate_mask=torch.ones(analysis.num_candidates, dtype=torch.bool),
    )
    for actual, expected in zip(actual_weights, expected_weights, strict=True):
        assert torch.allclose(actual, expected)


def test_budget_selection_stops_before_overshoot_and_is_deterministic():
    keys = torch.tensor([[1, 0, 0], [0, 0, 0], [0, 0, 1]])
    exceedance = torch.tensor([3.0, 2.0, 1.0])
    costs = torch.tensor([2.0, 1.0, 0.1])
    accepted_mask = select_budgeted_segments(
        candidate_keys=keys,
        candidate_e=exceedance,
        candidate_pg_cost=costs,
        denominator=10.0,
        budget_max=0.25,
    )
    assert keys[accepted_mask].tolist() == [[1, 0, 0]]
    assert costs[accepted_mask].sum().item() / 10.0 <= 0.25

    accepted_unbound_mask = select_budgeted_segments(
        candidate_keys=keys,
        candidate_e=exceedance,
        candidate_pg_cost=costs,
        denominator=10.0,
        budget_max=1.0,
    )
    assert accepted_unbound_mask.all()

    tied_keys = torch.tensor([[1, 0, 0], [0, 0, 0]])
    tied_mask = select_budgeted_segments(
        candidate_keys=tied_keys,
        candidate_e=torch.ones(2),
        candidate_pg_cost=torch.ones(2),
        denominator=1.0,
        budget_max=1.0,
    )
    assert tied_keys[tied_mask].tolist() == [[0, 0, 0]]


def test_precomputed_segment_weights_compose_with_tis():
    pg_loss = torch.tensor([1.0, 2.0, 3.0])
    segment_weights = [torch.tensor([0.5, 1.0]), torch.tensor([0.25])]
    tis_weights = torch.tensor([0.2, 1.5, 2.0])

    weighted = apply_segment_pg_weights(pg_loss, segment_weights) * tis_weights
    assert torch.allclose(weighted, torch.tensor([0.1, 3.0, 1.5]))

    with pytest.raises(ValueError, match="does not match"):
        apply_segment_pg_weights(pg_loss, [torch.ones(2)])


def test_final_and_partial_state_round_trip_and_fingerprint_validation(tmp_path):
    config, state, payload = _calibrated_state()
    state_path = tmp_path / "segment_gate.json"
    partial_path = tmp_path / "segment_gate.json.partial.pt"

    save_segment_gate_state(state_path, state)
    loaded_state = load_segment_gate_state(state_path, config)
    assert loaded_state["fingerprint"] == state["fingerprint"]

    partial = new_partial_state(config)
    entry = save_reference_round_shard(state_path, 0, payload)
    partial["collected_rollout_ids"].append(0)
    partial["rounds"].append(entry)
    save_partial_state(partial_path, partial)
    loaded_partial = load_partial_state(partial_path, config)
    validate_partial_shards(state_path, loaded_partial)
    assert loaded_partial["collected_rollout_ids"] == [0]
    merged = merge_reference_shards(state_path, loaded_partial)
    assert torch.equal(
        merged["all_negative_depths"],
        payload["all_negative_depths"],
    )

    mismatched_config = replace(config, window_size=4)
    with pytest.raises(ValueError, match="fingerprint"):
        load_segment_gate_state(state_path, mismatched_config)


def test_partial_state_truncates_when_checkpoint_rolls_back(tmp_path):
    config, _, payload = _calibrated_state()
    config = replace(config, ref_rounds=4)
    state_path = tmp_path / "segment_gate.json"
    partial_path = tmp_path / "segment_gate.json.partial.pt"
    partial = new_partial_state(config)
    for rollout_id in range(4):
        partial["collected_rollout_ids"].append(rollout_id)
        partial["rounds"].append(save_reference_round_shard(state_path, rollout_id, payload))
    save_partial_state(partial_path, partial)

    removed = reconcile_partial_state(partial, start_rollout_id=2, config=config)
    save_partial_state(partial_path, partial)
    remove_reference_shards(state_path, removed)
    assert partial["collected_rollout_ids"] == [0, 1]
    assert [entry["rollout_id"] for entry in removed] == [2, 3]
    assert (partial_shard_dir(state_path) / "rollout_00000001.pt").exists()
    assert not (partial_shard_dir(state_path) / "rollout_00000002.pt").exists()

    with pytest.raises(ValueError, match="behind the loaded checkpoint"):
        reconcile_partial_state(partial, start_rollout_id=3, config=config)


def test_legacy_monolithic_partial_state_is_rejected(tmp_path):
    config = _reference_config()
    partial_path = tmp_path / "segment_gate.json.partial.pt"
    torch.save(
        {
            "schema_version": 1,
            "reference_rounds": [],
        },
        partial_path,
    )

    with pytest.raises(ValueError, match="legacy monolithic"):
        load_partial_state(partial_path, config)


def test_final_state_rejects_checkpoint_before_activation():
    config = _reference_config(ref_rounds=4)
    with pytest.raises(ValueError, match="before activation rollout"):
        validate_final_state_resume(3, config)
    validate_final_state_resume(4, config)


def _valid_training_args(**overrides):
    values = {
        "seg_enable": True,
        "seg_repair_enable": False,
        "seg_repair_coef": 0.1,
        "seg_repair_huber_kappa": 1.0,
        "compute_advantages_and_returns": True,
        "advantage_estimator": "grpo",
        "use_tis": True,
        "custom_tis_function_path": None,
        "use_opsm": False,
        "custom_pg_loss_reducer_function_path": None,
        "loss_type": "policy_loss",
        "custom_loss_function_path": None,
        "calculate_per_token_loss": True,
        "use_opd": False,
        "use_rollout_logprobs": False,
        "update_weights_interval": 1,
        "num_steps_per_rollout": None,
        "rollout_batch_size": 8,
        "n_samples_per_prompt": 2,
        "global_batch_size": 16,
        "context_parallel_size": 1,
        "tensor_model_parallel_size": 1,
        "seg_mode": "calibrate",
        "seg_config_path": None,
        "seg_window_size": 128,
        "seg_apply_scope": "q3",
        "seg_ref_start_rollout": 0,
        "seg_ref_rounds": 20,
        "seg_fpr": 0.05,
        "seg_quantile_deep": 0.99,
        "seg_quantile_repair": 0.95,
        "seg_quantile_full": 0.999,
        "seg_weight_min": 0.1,
        "seg_budget_max": 0.25,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_training_arg_validation_catches_implicit_multi_step_and_missing_advantages():
    validate_segment_gate_training_args(_valid_training_args())
    validate_segment_gate_training_args(_valid_training_args(num_steps_per_rollout=1))
    with pytest.raises(ValueError, match="requires --calculate-per-token-loss"):
        validate_segment_gate_training_args(_valid_training_args(calculate_per_token_loss=False))
    validate_segment_gate_training_args(
        _valid_training_args(
            loss_type="custom_loss",
            custom_loss_function_path="infix_gp95_loss.a3gate_custom_loss",
            calculate_per_token_loss=False,
        )
    )
    with pytest.raises(ValueError, match="requires --calculate-per-token-loss"):
        validate_segment_gate_training_args(
            _valid_training_args(loss_type="custom_loss", calculate_per_token_loss=False)
        )
    with pytest.raises(ValueError, match="num-steps-per-rollout 1"):
        validate_segment_gate_training_args(_valid_training_args(num_steps_per_rollout=2))
    with pytest.raises(ValueError, match="exactly one optimizer step"):
        validate_segment_gate_training_args(_valid_training_args(global_batch_size=8))
    with pytest.raises(ValueError, match="advantage and old-logprob"):
        validate_segment_gate_training_args(_valid_training_args(compute_advantages_and_returns=False))
    with pytest.raises(ValueError, match="tensor_model_parallel_size=1"):
        validate_segment_gate_training_args(_valid_training_args(tensor_model_parallel_size=2))
    with pytest.raises(ValueError, match="apply_scope"):
        validate_segment_gate_training_args(_valid_training_args(seg_apply_scope="random"))


def test_training_arg_validation_loads_fixed_mode_from_unified_path(tmp_path):
    fixed_path = tmp_path / "fixed.json"
    fixed_path.write_text(json.dumps(_fixed_policy_payload(apply_scope="whole")), encoding="utf-8")

    config = validate_segment_gate_training_args(
        _valid_training_args(seg_mode="fixed", seg_config_path=str(fixed_path))
    )
    assert config.mode == "fixed"
    assert config.apply_scope == "whole"
    assert config.activation_rollout == 75

    with pytest.raises(ValueError, match="requires --seg-config-path"):
        validate_segment_gate_training_args(_valid_training_args(seg_mode="fixed"))


def test_training_arg_validation_rejects_mode_and_file_type_mismatch(tmp_path):
    config, state, _ = _calibrated_state()
    calibration_path = tmp_path / "calibration.json"
    fixed_path = tmp_path / "fixed.json"
    save_segment_gate_state(calibration_path, state)
    fixed_path.write_text(json.dumps(_fixed_policy_payload()), encoding="utf-8")

    with pytest.raises(ValueError, match="fingerprint"):
        validate_segment_gate_training_args(
            _valid_training_args(seg_mode="calibrate", seg_config_path=str(fixed_path))
        )
    with pytest.raises(ValueError, match="unknown fields"):
        validate_segment_gate_training_args(
            _valid_training_args(seg_mode="fixed", seg_config_path=str(calibration_path))
        )


def test_segment_repair_exact_huber_and_bounded_gradient():
    raw_delta = torch.tensor([-0.75, -1.5, -3.0], requires_grad=True)
    advantages = torch.full((3,), -1.0)

    huber_sum, trigger_count, excess_sum = compute_segment_repair_loss(
        raw_delta_grad=raw_delta,
        advantages_detached=advantages,
        tau_repair=0.5,
        huber_kappa=1.0,
        reduce_tokens=torch.sum,
    )

    # u = [0.25, 1.0, 2.5], so H = [u^2/2, u^2/2, u-0.5].
    assert huber_sum.item() == pytest.approx(0.03125 + 0.5 + 2.0)
    assert trigger_count.item() == 3
    assert excess_sum.item() == pytest.approx(3.75)

    coef = 0.1
    (coef * huber_sum).backward()
    # dL/ddelta is negative, so gradient descent increases delta. Its magnitude
    # is bounded by lambda * kappa.
    assert raw_delta.grad.tolist() == pytest.approx([-0.025, -0.1, -0.1])


def test_segment_repair_strict_q3_trigger_and_detached_mask():
    raw_delta = torch.tensor(
        [0.5, -1.0, -1.0, 0.5, -1.0, -0.5, -0.5001],
        requires_grad=True,
    )
    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0, 0.0, -1.0, -1.0])

    huber_sum, trigger_count, excess_sum = compute_segment_repair_loss(
        raw_delta_grad=raw_delta,
        advantages_detached=advantages,
        tau_repair=0.5,
        huber_kappa=1.0,
        reduce_tokens=torch.sum,
    )

    # Only Q3 tokens strictly below -tau trigger. Q1/Q2/Q4, A==0, and the
    # exact-boundary token remain untouched.
    assert trigger_count.item() == 2
    assert excess_sum.item() == pytest.approx(0.5001)
    huber_sum.backward()
    assert raw_delta.grad.tolist() == pytest.approx(
        [0.0, 0.0, -0.5, 0.0, 0.0, 0.0, -0.0001],
        abs=1e-6,
    )


def test_segment_repair_uses_original_mask_and_is_additive_to_pg():
    raw_delta = torch.tensor([-1.0, -2.0, -3.0], requires_grad=True)
    advantages = torch.full((3,), -1.0)
    valid_mask = torch.tensor([1.0, 1.0, 0.0])

    def masked_sum(value):
        return (value * valid_mask).sum()

    huber_sum, trigger_count, excess_sum = compute_segment_repair_loss(
        raw_delta_grad=raw_delta,
        advantages_detached=advantages,
        tau_repair=0.5,
        huber_kappa=1.0,
        reduce_tokens=masked_sum,
    )

    assert trigger_count.item() == 2
    assert excess_sum.item() == pytest.approx(2.0)
    assert huber_sum.item() == pytest.approx(0.125 + 1.0)

    pg_loss = torch.tensor([2.0, 3.0, 5.0])
    segment_weights = torch.tensor([0.1, 0.2, 0.3])
    tis_weights = torch.tensor([0.5, 1.5, 0.0])
    pg_term = masked_sum(pg_loss * segment_weights * tis_weights)
    total = pg_term + 0.1 * huber_sum
    assert (total - pg_term).item() == pytest.approx(0.1 * huber_sum.item())


def test_segment_repair_threshold_and_argument_validation():
    assert resolve_segment_repair_tau([0.5, 0.5]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="active segment-gate calibration"):
        resolve_segment_repair_tau(None)
    with pytest.raises(ValueError, match="missing a numeric"):
        resolve_segment_repair_tau([None])
    with pytest.raises(ValueError, match="identical tau_repair"):
        resolve_segment_repair_tau([0.5, 0.6])
    # tau_repair == 0 would widen the trigger from the deep region to all of Q3.
    for degenerate_tau in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and positive"):
            resolve_segment_repair_tau([degenerate_tau])
        with pytest.raises(ValueError, match="finite and positive"):
            compute_segment_repair_loss(
                raw_delta_grad=torch.full((2,), -3.0),
                advantages_detached=torch.full((2,), -1.0),
                tau_repair=degenerate_tau,
                huber_kappa=1.0,
                reduce_tokens=torch.sum,
            )

    assert resolve_segment_repair_batch_tau([None, None]) is None
    assert resolve_segment_repair_batch_tau([0.5, 0.5]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="segment-gate manager"):
        resolve_segment_repair_batch_tau(None)
    with pytest.raises(ValueError, match="numeric tau_repair"):
        resolve_segment_repair_batch_tau([None, 0.5])

    validate_segment_repair_training_args(_valid_training_args(seg_repair_enable=True))
    with pytest.raises(ValueError, match="requires --seg-enable"):
        validate_segment_repair_training_args(_valid_training_args(seg_enable=False, seg_repair_enable=True))
    with pytest.raises(ValueError, match="seg-repair-coef"):
        validate_segment_repair_training_args(_valid_training_args(seg_repair_enable=True, seg_repair_coef=0.0))
    with pytest.raises(ValueError, match="seg-repair-huber-kappa"):
        validate_segment_repair_training_args(
            _valid_training_args(
                seg_repair_enable=True,
                seg_repair_huber_kappa=float("inf"),
            )
        )


def _single_sample_mean(mask):
    def fn(x):
        return (x * mask).sum() / torch.clamp_min(mask.sum(), 1)

    return fn


class _Args:
    rollout_align_huber_beta = 1.0
    rollout_align_delta_min = -6.0
    rollout_align_delta_max = -0.5
    rollout_align_adv_min = 0.0
    rollout_align_adv_max = None


def test_align_window_selection():
    # token0: d=-0.3 (above -0.5) -> out
    # token1: d=-1.0 in [-6,-0.5], adv>0 -> IN
    # token2: d=-7.0 below -6 -> out
    # token3: d=-1.0 in window but adv<=0 -> out
    raw_delta_grad = torch.tensor([-0.3, -1.0, -7.0, -1.0], requires_grad=True)
    adv = torch.tensor([1.0, 1.0, 1.0, -0.5])
    mask = torch.ones(4)

    align_loss, align_frac = compute_rollout_align_loss(
        raw_delta_grad=raw_delta_grad,
        advantages_detached=adv,
        args=_Args(),
        sum_of_sample_mean=_single_sample_mean(mask),
    )

    # only token1 in window; huber(-1.0, beta=1) = |x| - 0.5 = 0.5
    assert pytest.approx(align_frac.item()) == 1 / 4
    assert pytest.approx(align_loss.item(), abs=1e-6) == 0.5 / 4

    # gradient flows to the in-window token
    align_loss.backward()
    grad = raw_delta_grad.grad
    assert grad[1].item() != 0.0
    assert grad[0].item() == 0.0
    assert grad[2].item() == 0.0
    assert grad[3].item() == 0.0


def test_align_adv_max_bound():
    args = _Args()
    args.rollout_align_adv_max = 0.5  # exclude adv >= 0.5
    raw_delta_grad = torch.tensor([-1.0, -1.0])
    adv = torch.tensor([0.2, 1.0])  # first inside (<0.5), second excluded
    mask = torch.ones(2)
    align_loss, align_frac = compute_rollout_align_loss(
        raw_delta_grad=raw_delta_grad,
        advantages_detached=adv,
        args=args,
        sum_of_sample_mean=_single_sample_mean(mask),
    )
    assert pytest.approx(align_frac.item()) == 1 / 2
