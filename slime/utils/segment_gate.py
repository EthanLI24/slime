"""Absolute-risk segment gate calibration and weighting utilities.

This module intentionally contains no Megatron dependencies. Distributed
collection/orchestration lives in ``slime.backends.megatron_utils.segment_gate``;
the functions here operate on local tensors and serializable CPU state.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


SEGMENT_GATE_SCHEMA_VERSION = 1
SEGMENT_GATE_PARTIAL_SCHEMA_VERSION = 2
SEGMENT_GATE_ALGORITHM = "absolute_risk_segment_gate_v1"
SEGMENT_GATE_DELTA_DEFINITION = "old_train_logprob_minus_rollout_logprob"
SEGMENT_GATE_APPLY_SCOPES = frozenset({"q3", "whole"})
SEGMENT_GATE_MODES = frozenset({"calibrate", "fixed"})
QUANTILE_INTERPOLATION = "higher"
REFERENCE_TENSOR_FIELDS = {
    "all_negative_depths": torch.float32,
    "segment_x1": torch.float32,
    "segment_valid_counts": torch.int32,
    "eligible_negative_depths": torch.float32,
    "eligible_negative_segment_ids": torch.int32,
}


@dataclass(frozen=True)
class SegmentGateConfig:
    mode: str = "calibrate"
    window_size: int = 128
    apply_scope: str = "q3"
    ref_start_rollout: int = 0
    ref_rounds: int = 20
    target_fpr: float = 0.05
    quantile_deep: float = 0.99
    quantile_repair: float = 0.95
    quantile_full: float = 0.999
    weight_min: float = 0.1
    budget_max: float = 0.25
    fixed_activation_rollout: int | None = None

    @property
    def activation_rollout(self) -> int:
        if self.mode == "fixed":
            assert self.fixed_activation_rollout is not None
            return self.fixed_activation_rollout
        return self.ref_start_rollout + self.ref_rounds

    def validate(self) -> None:
        if self.mode not in SEGMENT_GATE_MODES:
            raise ValueError(
                "absolute-risk segment gate mode must be one of " f"{sorted(SEGMENT_GATE_MODES)}, got {self.mode!r}"
            )
        if self.window_size <= 0:
            raise ValueError("absolute-risk segment gate window_size must be positive")
        if self.apply_scope not in SEGMENT_GATE_APPLY_SCOPES:
            raise ValueError(
                "absolute-risk segment gate apply_scope must be one of "
                f"{sorted(SEGMENT_GATE_APPLY_SCOPES)}, got {self.apply_scope!r}"
            )
        if self.mode == "fixed":
            if self.fixed_activation_rollout is None or self.fixed_activation_rollout < 0:
                raise ValueError("fixed segment gate activation_rollout must be a non-negative integer")
        else:
            if self.fixed_activation_rollout is not None:
                raise ValueError("calibrate segment gate cannot set fixed_activation_rollout")
            if self.ref_start_rollout < 0:
                raise ValueError("absolute-risk segment gate ref_start_rollout must be non-negative")
            if self.ref_rounds <= 0:
                raise ValueError("absolute-risk segment gate ref_rounds must be positive")
            for name, value in [
                ("target_fpr", self.target_fpr),
                ("quantile_deep", self.quantile_deep),
                ("quantile_repair", self.quantile_repair),
                ("quantile_full", self.quantile_full),
            ]:
                if not 0 < value < 1:
                    raise ValueError(f"absolute-risk segment gate {name} must be in (0, 1), got {value}")
            if self.quantile_deep <= self.quantile_repair:
                raise ValueError("absolute-risk segment gate quantile_deep must be greater than quantile_repair")
        if not 0 <= self.weight_min <= 1:
            raise ValueError(f"absolute-risk segment gate weight_min must be in [0, 1], got {self.weight_min}")
        if not 0 <= self.budget_max <= 1:
            raise ValueError(f"absolute-risk segment gate budget_max must be in [0, 1], got {self.budget_max}")

    def calibration_parameters(self) -> dict[str, Any]:
        """Return parameters that determine the frozen reference thresholds."""

        return {
            "algorithm": SEGMENT_GATE_ALGORITHM,
            "schema_version": SEGMENT_GATE_SCHEMA_VERSION,
            "window_size": self.window_size,
            "ref_start_rollout": self.ref_start_rollout,
            "ref_rounds": self.ref_rounds,
            "target_fpr": self.target_fpr,
            "quantile_deep": self.quantile_deep,
            "quantile_repair": self.quantile_repair,
            "quantile_full": self.quantile_full,
            "quantile_interpolation": QUANTILE_INTERPOLATION,
            "delta_definition": SEGMENT_GATE_DELTA_DEFINITION,
        }


@dataclass(frozen=True)
class FixedSegmentGatePolicy:
    config: SegmentGateConfig
    state: dict[str, Any]
    effective_policy: dict[str, Any]
    fingerprint: str


def segment_gate_is_active(config: SegmentGateConfig, rollout_id: int) -> bool:
    """Return whether the gate changes PG weights at this rollout."""

    return rollout_id >= config.activation_rollout


def segment_gate_fingerprint(config: SegmentGateConfig) -> str:
    payload = json.dumps(config.calibration_parameters(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_json_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"fixed segment-gate policy {name} must be a JSON object")
    return value


def _require_json_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"fixed segment-gate policy {name} must be an integer >= {minimum}")
    return value


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"fixed segment-gate policy {name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"fixed segment-gate policy {name} must be a finite number")
    return result


def _fixed_feature_from_json(
    thresholds: dict[str, Any],
    name: str,
) -> dict[str, bool | float]:
    feature = _require_json_mapping(thresholds.get(name), f"thresholds.{name}")
    allowed = {"active", "theta_ref", "theta_full"}
    unknown = set(feature) - allowed
    if unknown:
        raise ValueError(f"fixed segment-gate policy thresholds.{name} has unknown fields: {sorted(unknown)}")
    active = feature.get("active")
    if not isinstance(active, bool):
        raise ValueError(f"fixed segment-gate policy thresholds.{name}.active must be boolean")
    theta_ref = _require_finite_number(feature.get("theta_ref"), f"thresholds.{name}.theta_ref")
    theta_full = _require_finite_number(feature.get("theta_full"), f"thresholds.{name}.theta_full")
    if active and theta_full <= theta_ref:
        raise ValueError(f"fixed segment-gate policy active thresholds.{name} requires theta_full > theta_ref")
    if not active and theta_full < theta_ref:
        raise ValueError(f"fixed segment-gate policy inactive thresholds.{name} requires theta_full >= theta_ref")
    if name == "x2" and not (0 <= theta_ref <= 1 and 0 <= theta_full <= 1):
        raise ValueError("fixed segment-gate policy thresholds.x2 values must be in [0, 1]")
    return {
        "active": active,
        "theta_ref": theta_ref,
        "theta_full": theta_full,
    }


def parse_fixed_segment_gate_policy(payload: Any) -> FixedSegmentGatePolicy:
    """Validate and canonicalize a complete fixed segment-gate policy."""

    policy = _require_json_mapping(payload, "root")
    allowed = {
        "schema_version",
        "algorithm",
        "delta_definition",
        "window_size",
        "activation_rollout",
        "apply_scope",
        "weight_min",
        "budget_max",
        "thresholds",
        "provenance",
    }
    unknown = set(policy) - allowed
    if unknown:
        raise ValueError(f"fixed segment-gate policy has unknown fields: {sorted(unknown)}")
    if policy.get("schema_version") != SEGMENT_GATE_SCHEMA_VERSION:
        raise ValueError(
            "unsupported fixed segment-gate policy schema "
            f"{policy.get('schema_version')}; expected {SEGMENT_GATE_SCHEMA_VERSION}"
        )
    if policy.get("algorithm") != SEGMENT_GATE_ALGORITHM:
        raise ValueError(f"unexpected fixed segment-gate policy algorithm {policy.get('algorithm')}")
    if policy.get("delta_definition") != SEGMENT_GATE_DELTA_DEFINITION:
        raise ValueError(
            "unexpected fixed segment-gate policy delta_definition " f"{policy.get('delta_definition')!r}"
        )

    window_size = _require_json_int(policy.get("window_size"), "window_size", minimum=1)
    activation_rollout = _require_json_int(policy.get("activation_rollout"), "activation_rollout")
    apply_scope = policy.get("apply_scope")
    if apply_scope not in SEGMENT_GATE_APPLY_SCOPES:
        raise ValueError(
            "fixed segment-gate policy apply_scope must be one of "
            f"{sorted(SEGMENT_GATE_APPLY_SCOPES)}, got {apply_scope!r}"
        )
    weight_min = _require_finite_number(policy.get("weight_min"), "weight_min")
    budget_max = _require_finite_number(policy.get("budget_max"), "budget_max")
    if not 0 <= weight_min <= 1:
        raise ValueError("fixed segment-gate policy weight_min must be in [0, 1]")
    if not 0 <= budget_max <= 1:
        raise ValueError("fixed segment-gate policy budget_max must be in [0, 1]")

    thresholds = _require_json_mapping(policy.get("thresholds"), "thresholds")
    threshold_allowed = {"tau_deep", "tau_repair", "x1", "x2"}
    threshold_unknown = set(thresholds) - threshold_allowed
    if threshold_unknown:
        raise ValueError(f"fixed segment-gate policy thresholds has unknown fields: {sorted(threshold_unknown)}")
    tau_deep = _require_finite_number(thresholds.get("tau_deep"), "thresholds.tau_deep")
    tau_repair = _require_finite_number(thresholds.get("tau_repair"), "thresholds.tau_repair")
    if tau_deep <= 0 or tau_repair <= 0:
        raise ValueError("fixed segment-gate policy tau_deep and tau_repair must be positive")
    if tau_deep <= tau_repair:
        raise ValueError("fixed segment-gate policy tau_deep must be greater than tau_repair")
    x1 = _fixed_feature_from_json(thresholds, "x1")
    x2 = _fixed_feature_from_json(thresholds, "x2")
    if not x1["active"] and not x2["active"]:
        raise ValueError("fixed segment-gate policy must have at least one active feature")

    provenance = policy.get("provenance", {})
    _require_json_mapping(provenance, "provenance")
    effective_policy = {
        "schema_version": SEGMENT_GATE_SCHEMA_VERSION,
        "algorithm": SEGMENT_GATE_ALGORITHM,
        "delta_definition": SEGMENT_GATE_DELTA_DEFINITION,
        "window_size": window_size,
        "activation_rollout": activation_rollout,
        "apply_scope": apply_scope,
        "weight_min": weight_min,
        "budget_max": budget_max,
        "thresholds": {
            "tau_deep": tau_deep,
            "tau_repair": tau_repair,
            "x1": x1,
            "x2": x2,
        },
    }
    canonical = json.dumps(effective_policy, sort_keys=True, separators=(",", ":"), allow_nan=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    state = {
        "schema_version": SEGMENT_GATE_SCHEMA_VERSION,
        "algorithm": SEGMENT_GATE_ALGORITHM,
        "thresholds": effective_policy["thresholds"],
        "fixed_policy_fingerprint": fingerprint,
    }
    config = SegmentGateConfig(
        mode="fixed",
        window_size=window_size,
        apply_scope=apply_scope,
        weight_min=weight_min,
        budget_max=budget_max,
        fixed_activation_rollout=activation_rollout,
    )
    config.validate()
    return FixedSegmentGatePolicy(
        config=config,
        state=state,
        effective_policy=effective_policy,
        fingerprint=fingerprint,
    )


def load_fixed_segment_gate_policy(path: str | Path) -> FixedSegmentGatePolicy:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"fixed segment-gate policy does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid fixed segment-gate policy JSON at {path}: {exc}") from exc
    return parse_fixed_segment_gate_policy(payload)


def _pad_to_segments(value: torch.Tensor, num_segments: int, window_size: int) -> torch.Tensor:
    padded_length = num_segments * window_size
    if value.numel() < padded_length:
        value = F.pad(value, (0, padded_length - value.numel()))
    return value.view(num_segments, window_size)


def _cat_or_empty(values: list[torch.Tensor], *, dtype: torch.dtype) -> torch.Tensor:
    if not values:
        return torch.empty(0, dtype=dtype)
    return torch.cat(
        [value.detach().to(device="cpu", dtype=dtype).reshape(-1) for value in values],
        dim=0,
    )


def _device_cat_to_cpu(values: list[torch.Tensor], *, dtype: torch.dtype) -> torch.Tensor:
    """Concatenate on the producer device and perform one bulk device-to-host copy."""

    if not values:
        return torch.empty(0, dtype=dtype)
    device = values[0].device
    concatenated = torch.cat(
        [value.detach().to(device=device, dtype=dtype).reshape(-1) for value in values],
        dim=0,
    )
    return concatenated.cpu()


def build_reference_payload(
    *,
    raw_delta_list: list[torch.Tensor],
    advantages_list: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    window_size: int,
) -> dict[str, torch.Tensor | int]:
    """Build exact sufficient statistics for one local reference shard.

    Segment reductions are vectorized per sample. Device tensors are concatenated
    before being copied to CPU, so the number of synchronizing copies is fixed and
    does not grow with the number of segments.
    """

    if not (len(raw_delta_list) == len(advantages_list) == len(loss_masks)):
        raise ValueError("raw_delta_list, advantages_list, and loss_masks must have equal lengths")
    if window_size <= 0:
        raise ValueError("window_size must be positive")

    all_negative_depths: list[torch.Tensor] = []
    segment_x1: list[torch.Tensor] = []
    segment_valid_counts: list[torch.Tensor] = []
    eligible_negative_depths: list[torch.Tensor] = []
    eligible_negative_segment_ids: list[torch.Tensor] = []
    valid_token_counts: list[torch.Tensor] = []
    next_segment_id = 0

    for raw_delta, advantages, loss_mask in zip(
        raw_delta_list,
        advantages_list,
        loss_masks,
        strict=True,
    ):
        if not (raw_delta.ndim == advantages.ndim == loss_mask.ndim == 1):
            raise ValueError("absolute-risk segment gate inputs must be 1D per-sample tensors")
        if not (raw_delta.numel() == advantages.numel() == loss_mask.numel()):
            raise ValueError("raw_delta, advantages, and loss_mask lengths must match")
        if raw_delta.numel() == 0:
            continue

        delta = raw_delta.detach().float()
        advantage = advantages.detach().float().to(delta.device)
        mask = loss_mask.detach().to(delta.device) > 0
        valid_token_counts.append(mask.sum())
        all_negative_depths.append(-delta[mask & (delta < 0)])

        num_segments = (delta.numel() + window_size - 1) // window_size
        delta_2d = _pad_to_segments(delta, num_segments, window_size)
        advantage_2d = _pad_to_segments(advantage, num_segments, window_size)
        mask_2d = _pad_to_segments(mask, num_segments, window_size)

        counts = mask_2d.sum(dim=1)
        denominator = counts.clamp_min(1).to(delta_2d.dtype)
        mean_delta = (delta_2d * mask_2d).sum(dim=1) / denominator
        mean_advantage = (advantage_2d * mask_2d).sum(dim=1) / denominator
        eligible = (counts > 0) & (mean_advantage < 0)

        eligible_x1 = (-mean_delta)[eligible]
        segment_x1.append(eligible_x1)
        segment_valid_counts.append(counts[eligible])

        local_segment_ids = eligible.to(torch.int64).cumsum(dim=0) - 1 + next_segment_id
        eligible_negative = eligible.unsqueeze(1) & mask_2d & (delta_2d < 0)
        eligible_negative_depths.append(-delta_2d[eligible_negative])
        eligible_negative_segment_ids.append(local_segment_ids.unsqueeze(1).expand_as(delta_2d)[eligible_negative])
        next_segment_id += eligible_x1.numel()

    if valid_token_counts:
        num_valid_tokens = int(torch.stack(valid_token_counts).sum().cpu().item())
    else:
        num_valid_tokens = 0

    return {
        "all_negative_depths": _device_cat_to_cpu(
            all_negative_depths,
            dtype=torch.float32,
        ),
        "segment_x1": _device_cat_to_cpu(segment_x1, dtype=torch.float32),
        "segment_valid_counts": _device_cat_to_cpu(
            segment_valid_counts,
            dtype=torch.int32,
        ),
        "eligible_negative_depths": _device_cat_to_cpu(
            eligible_negative_depths,
            dtype=torch.float32,
        ),
        "eligible_negative_segment_ids": _device_cat_to_cpu(
            eligible_negative_segment_ids,
            dtype=torch.int32,
        ),
        "num_valid_tokens": num_valid_tokens,
        "num_eligible_segments": next_segment_id,
    }


def _validate_reference_payload(payload: dict[str, torch.Tensor | int]) -> None:
    for field, dtype in REFERENCE_TENSOR_FIELDS.items():
        value = payload.get(field)
        if not isinstance(value, torch.Tensor) or value.ndim != 1:
            raise ValueError(f"reference payload field {field} must be a 1D tensor")
        if value.dtype != dtype:
            raise ValueError(f"reference payload field {field} has dtype {value.dtype}; expected {dtype}")
    if payload["eligible_negative_depths"].numel() != payload["eligible_negative_segment_ids"].numel():
        raise ValueError("eligible negative depth and segment-id counts do not match")
    if payload["segment_x1"].numel() != payload["segment_valid_counts"].numel():
        raise ValueError("segment feature and valid-count lengths do not match")
    if int(payload["num_eligible_segments"]) != payload["segment_x1"].numel():
        raise ValueError("reference payload has an inconsistent eligible-segment count")


def merge_reference_payloads(
    payloads: list[dict[str, torch.Tensor | int]],
) -> dict[str, torch.Tensor | int]:
    """Merge reference shards while remapping per-shard segment ids."""

    all_negative_depths: list[torch.Tensor] = []
    segment_x1: list[torch.Tensor] = []
    segment_valid_counts: list[torch.Tensor] = []
    eligible_negative_depths: list[torch.Tensor] = []
    eligible_negative_segment_ids: list[torch.Tensor] = []
    segment_offset = 0
    num_valid_tokens = 0

    for payload in payloads:
        _validate_reference_payload(payload)
        all_negative_depths.append(payload["all_negative_depths"])
        segment_x1.append(payload["segment_x1"])
        segment_valid_counts.append(payload["segment_valid_counts"])
        eligible_negative_depths.append(payload["eligible_negative_depths"])
        eligible_negative_segment_ids.append(payload["eligible_negative_segment_ids"] + segment_offset)
        segment_offset += int(payload["num_eligible_segments"])
        num_valid_tokens += int(payload["num_valid_tokens"])

    return {
        "all_negative_depths": _cat_or_empty(
            all_negative_depths,
            dtype=torch.float32,
        ),
        "segment_x1": _cat_or_empty(segment_x1, dtype=torch.float32),
        "segment_valid_counts": _cat_or_empty(
            segment_valid_counts,
            dtype=torch.int32,
        ),
        "eligible_negative_depths": _cat_or_empty(
            eligible_negative_depths,
            dtype=torch.float32,
        ),
        "eligible_negative_segment_ids": _cat_or_empty(
            eligible_negative_segment_ids,
            dtype=torch.int32,
        ),
        "num_valid_tokens": num_valid_tokens,
        "num_eligible_segments": segment_offset,
    }


def _higher_index(num_values: int, quantile: float) -> int:
    if num_values <= 0:
        raise ValueError("cannot compute a quantile from an empty tensor")
    if not 0 <= quantile <= 1:
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")
    return min(math.ceil(float(quantile) * (num_values - 1)), num_values - 1)


def exact_higher_quantiles(
    values: torch.Tensor,
    quantiles: list[float] | tuple[float, ...],
    *,
    inplace: bool = False,
) -> list[float]:
    """Compute exact empirical ``higher`` quantiles without torch.quantile.

    NumPy's order-statistic partition has no PyTorch 2^24-element restriction.
    ``inplace=True`` is reserved for calibration-owned tensors whose ordering is
    no longer needed after threshold extraction.
    """

    if values.numel() == 0:
        raise ValueError("cannot compute a quantile from an empty tensor")
    if not quantiles:
        return []
    cpu_values = values.detach().to(device="cpu", dtype=torch.float32).contiguous()
    array = cpu_values.numpy()
    if not inplace:
        array = array.copy()
    indices = [_higher_index(array.size, quantile) for quantile in quantiles]
    array.partition(np.unique(np.asarray(indices, dtype=np.intp)))
    return [float(array[index]) for index in indices]


def _higher_from_sorted(sorted_values: np.ndarray, quantile: float) -> float:
    return float(sorted_values[_higher_index(sorted_values.size, quantile)])


def _calibrate_shared_feature_quantile(
    x1: torch.Tensor,
    x2: torch.Tensor,
    target_fpr: float,
) -> tuple[float, float, float, float, float, float, np.ndarray, np.ndarray]:
    """Find the largest empirical shared tail fraction whose union rate is <= p0."""

    num_segments = x1.numel()
    if num_segments == 0 or x2.numel() != num_segments:
        raise ValueError("x1 and x2 must be non-empty and have the same length")

    x1_values = x1.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    x2_values = x2.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    sorted_x1 = np.sort(x1_values.copy())
    sorted_x2 = np.sort(x2_values.copy())

    def evaluate(k: int) -> tuple[float, float, float, float, float]:
        pf = k / num_segments
        quantile = 1.0 - pf
        theta1 = _higher_from_sorted(sorted_x1, quantile)
        theta2 = _higher_from_sorted(sorted_x2, quantile)
        hit1 = x1_values > theta1
        hit2 = x2_values > theta2
        return (
            theta1,
            theta2,
            float(np.count_nonzero(hit1 | hit2) / num_segments),
            float(np.count_nonzero(hit1) / num_segments),
            float(np.count_nonzero(hit2) / num_segments),
        )

    low, high = 0, num_segments
    while low < high:
        mid = (low + high + 1) // 2
        if evaluate(mid)[2] <= target_fpr + 1e-12:
            low = mid
        else:
            high = mid - 1

    theta1, theta2, union_rate, x1_rate, x2_rate = evaluate(low)
    return (
        low / num_segments,
        theta1,
        theta2,
        union_rate,
        x1_rate,
        x2_rate,
        sorted_x1,
        sorted_x2,
    )


def calibrate_segment_gate(
    *,
    collected_rollout_ids: list[int],
    config: SegmentGateConfig,
    reference_rounds: list[dict[str, torch.Tensor | int]] | None = None,
    merged_reference: dict[str, torch.Tensor | int] | None = None,
) -> dict[str, Any]:
    """Calibrate frozen thresholds from exact reference sufficient statistics."""

    config.validate()
    if (reference_rounds is None) == (merged_reference is None):
        raise ValueError("provide exactly one of reference_rounds or merged_reference")
    expected_ids = list(range(config.ref_start_rollout, config.activation_rollout))
    if collected_rollout_ids != expected_ids:
        raise ValueError(f"reference rollout ids must be exactly {expected_ids}, got {collected_rollout_ids}")

    merged = merge_reference_payloads(reference_rounds) if reference_rounds is not None else merged_reference
    assert merged is not None
    _validate_reference_payload(merged)
    negative_depths = merged["all_negative_depths"]
    if negative_depths.numel() == 0:
        raise ValueError("reference window contains no valid negative logprob deltas")

    tau_repair, tau_deep = exact_higher_quantiles(
        negative_depths,
        [config.quantile_repair, config.quantile_deep],
        inplace=True,
    )

    x1 = merged["segment_x1"].float()
    valid_counts = merged["segment_valid_counts"].float()
    if x1.numel() == 0:
        raise ValueError("reference window contains no valid A<0 segments")

    negative_segment_ids = merged["eligible_negative_segment_ids"].long()
    eligible_negative_depths = merged["eligible_negative_depths"].float()
    if eligible_negative_depths.numel() == 0:
        deep_counts = torch.zeros(x1.numel(), dtype=torch.float32)
    else:
        is_deep = eligible_negative_depths > tau_deep
        deep_counts = torch.bincount(
            negative_segment_ids[is_deep],
            minlength=x1.numel(),
        ).float()
    x2 = deep_counts / valid_counts.clamp_min(1)

    (
        pf,
        theta1_ref,
        theta2_ref,
        _,
        _,
        _,
        sorted_x1,
        sorted_x2,
    ) = _calibrate_shared_feature_quantile(x1, x2, config.target_fpr)
    theta1_full = _higher_from_sorted(sorted_x1, config.quantile_full)
    theta2_full = _higher_from_sorted(sorted_x2, config.quantile_full)
    x1_active = theta1_full > theta1_ref
    x2_active = theta2_full > theta2_ref
    if not (x1_active or x2_active):
        raise ValueError(
            "both absolute-risk segment-gate features are degenerate: "
            "theta_full must exceed theta_ref for at least one feature"
        )

    x1_values = x1.numpy()
    x2_values = x2.numpy()
    deployed_hit1 = (x1_values > theta1_ref) if x1_active else np.zeros_like(x1_values, dtype=bool)
    deployed_hit2 = (x2_values > theta2_ref) if x2_active else np.zeros_like(x2_values, dtype=bool)
    x1_fpr = float(np.count_nonzero(deployed_hit1) / x1.numel())
    x2_fpr = float(np.count_nonzero(deployed_hit2) / x2.numel())
    union_fpr = float(np.count_nonzero(deployed_hit1 | deployed_hit2) / x1.numel())

    return {
        "schema_version": SEGMENT_GATE_SCHEMA_VERSION,
        "algorithm": SEGMENT_GATE_ALGORITHM,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "fingerprint": segment_gate_fingerprint(config),
        "calibration_config": config.calibration_parameters(),
        "runtime_defaults": {
            "weight_min": config.weight_min,
            "budget_max": config.budget_max,
        },
        "reference_window": {
            "rollout_ids": collected_rollout_ids,
            "activation_rollout": config.activation_rollout,
        },
        "quantile_interpolation": QUANTILE_INTERPOLATION,
        "quantile_backend": "exact_numpy_partition",
        "thresholds": {
            "tau_deep": tau_deep,
            "tau_repair": tau_repair,
            "pf": pf,
            "x1": {
                "theta_ref": theta1_ref,
                "theta_full": theta1_full,
                "active": x1_active,
                "marginal_fpr": x1_fpr,
            },
            "x2": {
                "theta_ref": theta2_ref,
                "theta_full": theta2_full,
                "active": x2_active,
                "marginal_fpr": x2_fpr,
            },
            "union_fpr": union_fpr,
        },
        "counts": {
            "valid_tokens": int(merged["num_valid_tokens"]),
            "negative_tokens": int(negative_depths.numel()),
            "eligible_segments": int(x1.numel()),
        },
    }


def validate_segment_gate_state(state: dict[str, Any], config: SegmentGateConfig) -> None:
    if state.get("schema_version") != SEGMENT_GATE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported absolute-risk segment-gate state schema {state.get('schema_version')}; "
            f"expected {SEGMENT_GATE_SCHEMA_VERSION}"
        )
    if state.get("algorithm") != SEGMENT_GATE_ALGORITHM:
        raise ValueError(f"unexpected absolute-risk segment-gate algorithm {state.get('algorithm')}")
    expected_fingerprint = segment_gate_fingerprint(config)
    if state.get("fingerprint") != expected_fingerprint:
        raise ValueError(
            "absolute-risk segment-gate state fingerprint does not match " "the current calibration parameters"
        )
    if state.get("reference_window", {}).get("activation_rollout") != config.activation_rollout:
        raise ValueError("absolute-risk segment-gate state has an unexpected activation rollout")
    thresholds = state.get("thresholds", {})
    if not thresholds.get("x1", {}).get("active") and not thresholds.get("x2", {}).get("active"):
        raise ValueError("absolute-risk segment-gate state has no active feature")
    for name in ("x1", "x2"):
        feature = thresholds.get(name, {})
        if feature.get("active") and not feature.get("theta_full", 0) > feature.get(
            "theta_ref",
            0,
        ):
            raise ValueError(f"absolute-risk segment-gate state has invalid active feature {name}")


def partial_state_path(state_path: str | Path) -> Path:
    return Path(f"{state_path}.partial.pt")


def partial_shard_dir(state_path: str | Path) -> Path:
    return Path(f"{state_path}.partial.d")


def _atomic_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}")


def _fsync_file(path: Path) -> None:
    with path.open("rb") as file:
        os.fsync(file.fileno())


def save_segment_gate_state(path: str | Path, state: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _atomic_path(path)
    try:
        with tmp_path.open("w", encoding="utf-8") as file:
            json.dump(state, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def snapshot_fixed_segment_gate_policy(
    save_dir: str | Path,
    policy: FixedSegmentGatePolicy,
) -> tuple[Path, list[Path]]:
    """Persist a hash-named policy snapshot without blocking policy changes."""

    snapshot_dir = Path(save_dir)
    snapshot_path = snapshot_dir / f"segment_gate_effective_policy.{policy.fingerprint}.json"
    existing = sorted(
        path for path in snapshot_dir.glob("segment_gate_effective_policy.*.json") if path != snapshot_path
    )
    if not snapshot_path.exists():
        save_segment_gate_state(snapshot_path, policy.effective_policy)
    return snapshot_path, existing


def load_segment_gate_state(
    path: str | Path,
    config: SegmentGateConfig,
) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        state = json.load(file)
    validate_segment_gate_state(state, config)
    return state


def new_partial_state(config: SegmentGateConfig) -> dict[str, Any]:
    return {
        "schema_version": SEGMENT_GATE_PARTIAL_SCHEMA_VERSION,
        "algorithm": SEGMENT_GATE_ALGORITHM,
        "fingerprint": segment_gate_fingerprint(config),
        "collected_rollout_ids": [],
        "rounds": [],
    }


def _round_entry(payload: dict[str, torch.Tensor | int], rollout_id: int) -> dict[str, Any]:
    _validate_reference_payload(payload)
    return {
        "rollout_id": rollout_id,
        "shard_file": f"rollout_{rollout_id:08d}.pt",
        "field_lengths": {field: int(payload[field].numel()) for field in REFERENCE_TENSOR_FIELDS},
        "num_valid_tokens": int(payload["num_valid_tokens"]),
        "num_eligible_segments": int(payload["num_eligible_segments"]),
    }


def validate_partial_state(partial: dict[str, Any], config: SegmentGateConfig) -> None:
    if "reference_rounds" in partial:
        raise ValueError(
            "legacy monolithic absolute-risk segment-gate partial state is unsupported; " "delete it and recalibrate"
        )
    if partial.get("schema_version") != SEGMENT_GATE_PARTIAL_SCHEMA_VERSION:
        raise ValueError("unsupported absolute-risk segment-gate partial-state schema")
    if partial.get("algorithm") != SEGMENT_GATE_ALGORITHM:
        raise ValueError("unexpected absolute-risk segment-gate partial-state algorithm")
    if partial.get("fingerprint") != segment_gate_fingerprint(config):
        raise ValueError(
            "absolute-risk segment-gate partial-state fingerprint does not match " "current calibration parameters"
        )

    rollout_ids = partial.get("collected_rollout_ids", [])
    if len(rollout_ids) > config.ref_rounds:
        raise ValueError("absolute-risk segment-gate partial state contains too many reference rounds")
    expected_prefix = list(
        range(
            config.ref_start_rollout,
            config.ref_start_rollout + len(rollout_ids),
        )
    )
    if rollout_ids != expected_prefix:
        raise ValueError(
            "absolute-risk segment-gate partial rollout ids must be a contiguous "
            f"reference prefix; got {rollout_ids}"
        )

    rounds = partial.get("rounds", [])
    if len(rounds) != len(rollout_ids):
        raise ValueError("absolute-risk segment-gate partial state has inconsistent round metadata")
    for rollout_id, entry in zip(rollout_ids, rounds, strict=True):
        expected_file = f"rollout_{rollout_id:08d}.pt"
        if entry.get("rollout_id") != rollout_id or entry.get("shard_file") != expected_file:
            raise ValueError(f"absolute-risk segment-gate partial metadata is invalid for rollout {rollout_id}")
        lengths = entry.get("field_lengths", {})
        if set(lengths) != set(REFERENCE_TENSOR_FIELDS):
            raise ValueError(
                f"absolute-risk segment-gate partial metadata has invalid fields for rollout {rollout_id}"
            )
        if any(not isinstance(length, int) or length < 0 for length in lengths.values()):
            raise ValueError(
                f"absolute-risk segment-gate partial metadata has invalid lengths for rollout {rollout_id}"
            )


def save_partial_state(path: str | Path, partial: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _atomic_path(path)
    try:
        torch.save(partial, tmp_path)
        _fsync_file(tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _safe_torch_load(path: str | Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_partial_state(
    path: str | Path,
    config: SegmentGateConfig,
) -> dict[str, Any]:
    partial = _safe_torch_load(path)
    validate_partial_state(partial, config)
    return partial


def save_reference_round_shard(
    state_path: str | Path,
    rollout_id: int,
    payload: dict[str, torch.Tensor | int],
) -> dict[str, Any]:
    entry = _round_entry(payload, rollout_id)
    shard_dir = partial_shard_dir(state_path)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / entry["shard_file"]
    tmp_path = _atomic_path(shard_path)
    try:
        torch.save(payload, tmp_path)
        _fsync_file(tmp_path)
        os.replace(tmp_path, shard_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return entry


def load_reference_round_shard(
    state_path: str | Path,
    entry: dict[str, Any],
) -> dict[str, torch.Tensor | int]:
    rollout_id = int(entry["rollout_id"])
    expected_file = f"rollout_{rollout_id:08d}.pt"
    if entry.get("shard_file") != expected_file:
        raise ValueError(f"invalid reference shard filename for rollout {rollout_id}")
    shard_path = partial_shard_dir(state_path) / expected_file
    if not shard_path.exists():
        raise FileNotFoundError(f"missing absolute-risk segment-gate reference shard: {shard_path}")
    payload = _safe_torch_load(shard_path)
    _validate_reference_payload(payload)
    actual_lengths = {field: int(payload[field].numel()) for field in REFERENCE_TENSOR_FIELDS}
    if actual_lengths != entry["field_lengths"]:
        raise ValueError(f"reference shard lengths do not match manifest for rollout {rollout_id}")
    if int(payload["num_valid_tokens"]) != int(entry["num_valid_tokens"]):
        raise ValueError(f"reference shard valid-token count does not match manifest for rollout {rollout_id}")
    if int(payload["num_eligible_segments"]) != int(entry["num_eligible_segments"]):
        raise ValueError(f"reference shard segment count does not match manifest for rollout {rollout_id}")
    return payload


def validate_partial_shards(state_path: str | Path, partial: dict[str, Any]) -> None:
    for entry in partial["rounds"]:
        load_reference_round_shard(state_path, entry)


def merge_reference_shards(
    state_path: str | Path,
    partial: dict[str, Any],
) -> dict[str, torch.Tensor | int]:
    """Merge manifest shards using one preallocated destination per field."""

    total_lengths = {
        field: sum(entry["field_lengths"][field] for entry in partial["rounds"]) for field in REFERENCE_TENSOR_FIELDS
    }
    merged = {
        field: torch.empty(total_lengths[field], dtype=dtype) for field, dtype in REFERENCE_TENSOR_FIELDS.items()
    }
    field_offsets = {field: 0 for field in REFERENCE_TENSOR_FIELDS}
    segment_offset = 0
    num_valid_tokens = 0

    for entry in partial["rounds"]:
        payload = load_reference_round_shard(state_path, entry)
        for field, dtype in REFERENCE_TENSOR_FIELDS.items():
            value = payload[field].to(device="cpu", dtype=dtype)
            if field == "eligible_negative_segment_ids":
                value = value + segment_offset
            start = field_offsets[field]
            end = start + value.numel()
            merged[field][start:end].copy_(value)
            field_offsets[field] = end
        segment_offset += int(payload["num_eligible_segments"])
        num_valid_tokens += int(payload["num_valid_tokens"])

    merged["num_valid_tokens"] = num_valid_tokens
    merged["num_eligible_segments"] = segment_offset
    _validate_reference_payload(merged)
    return merged


def reconcile_partial_state(
    partial: dict[str, Any],
    start_rollout_id: int,
    config: SegmentGateConfig,
) -> list[dict[str, Any]]:
    """Reconcile a leading partial state with the loaded model checkpoint."""

    validate_partial_state(partial, config)
    expected_start = config.ref_start_rollout + len(partial["collected_rollout_ids"])
    if start_rollout_id > expected_start:
        raise ValueError(
            "absolute-risk segment-gate partial state is behind the loaded checkpoint: "
            f"expected start_rollout_id at most {expected_start}, got {start_rollout_id}"
        )
    keep_count = max(start_rollout_id - config.ref_start_rollout, 0)
    keep_count = min(keep_count, len(partial["collected_rollout_ids"]))
    removed = list(partial["rounds"][keep_count:])
    partial["collected_rollout_ids"] = partial["collected_rollout_ids"][:keep_count]
    partial["rounds"] = partial["rounds"][:keep_count]
    validate_partial_state(partial, config)
    return removed


def validate_final_state_resume(
    start_rollout_id: int,
    config: SegmentGateConfig,
) -> None:
    if start_rollout_id < config.activation_rollout:
        raise ValueError(
            "absolute-risk segment-gate final state was calibrated by a later "
            f"trajectory, but the loaded checkpoint resumes at rollout "
            f"{start_rollout_id} before activation rollout "
            f"{config.activation_rollout}; remove the state and recalibrate or "
            "load a newer checkpoint"
        )


def remove_reference_shards(
    state_path: str | Path,
    entries: list[dict[str, Any]],
) -> None:
    shard_dir = partial_shard_dir(state_path)
    for entry in entries:
        rollout_id = int(entry["rollout_id"])
        expected_file = f"rollout_{rollout_id:08d}.pt"
        if entry.get("shard_file") != expected_file:
            raise ValueError(f"refusing to remove invalid reference shard for rollout {rollout_id}")
        shard_path = shard_dir / expected_file
        if shard_path.exists():
            shard_path.unlink()
    if shard_dir.exists():
        try:
            shard_dir.rmdir()
        except OSError:
            # An unreferenced shard can remain after a crash between shard and
            # manifest commits. It is ignored by recovery and left untouched.
            pass


@dataclass
class SegmentGateAnalysis:
    """Tensorized local segment analysis.

    Candidate ranking data lives on CPU after a fixed number of bulk transfers.
    Candidate segment indices and weights stay on the producer device for
    vectorized token-weight materialization.
    """

    candidate_keys: torch.Tensor
    candidate_stats: torch.Tensor
    candidate_flat_indices: torch.Tensor
    candidate_weights: torch.Tensor
    sample_segment_offsets: list[int]
    sample_num_segments: list[int]
    sample_lengths: list[int]
    window_size: int
    apply_scope: str
    total_segments: int
    denominator: float
    proposed_pg_cost: float
    valid_tokens: float
    q3_tokens: float
    applied_tokens: float
    eligible_segments: float
    x1_triggered_segments: float
    x2_triggered_segments: float
    positive_e_sum: float
    positive_e_max: float

    @property
    def num_candidates(self) -> int:
        return self.candidate_keys.shape[0]


def _normalized_exceedance_tensor(
    values: torch.Tensor,
    feature: dict[str, Any],
) -> torch.Tensor:
    if not feature["active"]:
        return torch.full_like(values, float("-inf"))
    return (values - float(feature["theta_ref"])) / (float(feature["theta_full"]) - float(feature["theta_ref"]))


def _sum_scalars(values: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    if not values:
        return torch.zeros((), device=device, dtype=torch.float64)
    return torch.stack([value.to(dtype=torch.float64) for value in values]).sum()


def analyze_segment_gate(
    *,
    raw_delta_list: list[torch.Tensor],
    advantages_list: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    state: dict[str, Any],
    config: SegmentGateConfig,
    tis_clip_low: float,
    tis_clip_high: float,
    dp_rank: int,
) -> SegmentGateAnalysis:
    """Vectorize local segment features and proposed PG-mass costs per sample."""

    if not (len(raw_delta_list) == len(advantages_list) == len(loss_masks)):
        raise ValueError("raw_delta_list, advantages_list, and loss_masks must have equal lengths")
    thresholds = state["thresholds"]
    tau_deep = float(thresholds["tau_deep"])
    device = raw_delta_list[0].device if raw_delta_list else torch.device("cpu")

    candidate_keys: list[torch.Tensor] = []
    candidate_stats: list[torch.Tensor] = []
    candidate_flat_indices: list[torch.Tensor] = []
    candidate_weights: list[torch.Tensor] = []
    denominators: list[torch.Tensor] = []
    proposed_costs: list[torch.Tensor] = []
    valid_token_counts: list[torch.Tensor] = []
    q3_token_counts: list[torch.Tensor] = []
    applied_token_counts: list[torch.Tensor] = []
    eligible_counts: list[torch.Tensor] = []
    x1_trigger_counts: list[torch.Tensor] = []
    x2_trigger_counts: list[torch.Tensor] = []
    positive_e_sums: list[torch.Tensor] = []
    positive_e_maxima: list[torch.Tensor] = []
    sample_segment_offsets: list[int] = []
    sample_num_segments: list[int] = []
    sample_lengths: list[int] = []
    total_segments = 0

    for sample_index, (raw_delta, advantages, loss_mask) in enumerate(
        zip(raw_delta_list, advantages_list, loss_masks, strict=True)
    ):
        if not (raw_delta.ndim == advantages.ndim == loss_mask.ndim == 1):
            raise ValueError("absolute-risk segment gate inputs must be 1D per-sample tensors")
        if not (raw_delta.numel() == advantages.numel() == loss_mask.numel()):
            raise ValueError("raw_delta, advantages, and loss_mask lengths must match")

        length = raw_delta.numel()
        sample_segment_offsets.append(total_segments)
        sample_lengths.append(length)
        if length == 0:
            sample_num_segments.append(0)
            continue

        delta = raw_delta.detach().float()
        advantage = advantages.detach().float().to(delta.device)
        mask = loss_mask.detach().to(delta.device) > 0
        tis = torch.exp(delta).clamp(min=tis_clip_low, max=tis_clip_high)
        denominators.append((tis * advantage.abs() * mask).sum())
        valid_token_counts.append(mask.sum())

        num_segments = (length + config.window_size - 1) // config.window_size
        sample_num_segments.append(num_segments)
        delta_2d = _pad_to_segments(delta, num_segments, config.window_size)
        advantage_2d = _pad_to_segments(
            advantage,
            num_segments,
            config.window_size,
        )
        mask_2d = _pad_to_segments(mask, num_segments, config.window_size)
        tis_2d = _pad_to_segments(tis, num_segments, config.window_size)

        counts = mask_2d.sum(dim=1)
        denominator = counts.clamp_min(1).to(delta_2d.dtype)
        mean_delta = (delta_2d * mask_2d).sum(dim=1) / denominator
        mean_advantage = (advantage_2d * mask_2d).sum(dim=1) / denominator
        eligible = (counts > 0) & (mean_advantage < 0)
        eligible_counts.append(eligible.sum())

        x1 = -mean_delta
        x2 = ((delta_2d < -tau_deep) & mask_2d).sum(dim=1).to(delta_2d.dtype) / denominator
        e1 = _normalized_exceedance_tensor(x1, thresholds["x1"])
        e2 = _normalized_exceedance_tensor(x2, thresholds["x2"])
        exceedance = torch.maximum(e1, e2)
        triggered = eligible & (exceedance > 0)

        x1_triggered = eligible & bool(thresholds["x1"]["active"]) & (x1 > float(thresholds["x1"]["theta_ref"]))
        x2_triggered = eligible & bool(thresholds["x2"]["active"]) & (x2 > float(thresholds["x2"]["theta_ref"]))
        x1_trigger_counts.append(x1_triggered.sum())
        x2_trigger_counts.append(x2_triggered.sum())
        positive_e_sums.append(torch.where(triggered, exceedance, 0).sum())
        positive_e_maxima.append(
            torch.where(
                triggered,
                exceedance,
                torch.full_like(exceedance, float("-inf")),
            ).max()
        )

        weight = 1.0 - (1.0 - config.weight_min) * exceedance.clamp(min=0, max=1)
        q3_mask = eligible.unsqueeze(1) & mask_2d & (delta_2d < 0)
        applied_mask = q3_mask if config.apply_scope == "q3" else eligible.unsqueeze(1) & mask_2d
        q3_token_counts.append(q3_mask.sum())
        applied_token_counts.append(applied_mask.sum())
        pg_base = (tis_2d * advantage_2d.abs() * applied_mask).sum(dim=1)
        pg_cost = (1.0 - weight) * pg_base
        token_removed = (1.0 - weight) * applied_mask.sum(dim=1)
        q3_token_removed = (1.0 - weight) * q3_mask.sum(dim=1)
        proposed_costs.append(pg_cost[triggered].sum())

        segment_indices = torch.arange(
            num_segments,
            device=delta.device,
            dtype=torch.int64,
        )[triggered]
        num_candidates = segment_indices.numel()
        if num_candidates > 0:
            candidate_keys.append(
                torch.stack(
                    [
                        torch.full_like(segment_indices, dp_rank),
                        torch.full_like(segment_indices, sample_index),
                        segment_indices,
                    ],
                    dim=1,
                )
            )
            candidate_stats.append(
                torch.stack(
                    [
                        exceedance[triggered],
                        pg_cost[triggered],
                        token_removed[triggered],
                        q3_token_removed[triggered],
                    ],
                    dim=1,
                )
            )
            candidate_flat_indices.append(segment_indices + total_segments)
            candidate_weights.append(weight[triggered])

        total_segments += num_segments

    if candidate_keys:
        candidate_keys_cpu = torch.cat(candidate_keys, dim=0).detach().cpu()
        candidate_stats_cpu = torch.cat(candidate_stats, dim=0).detach().to(device="cpu", dtype=torch.float64)
        candidate_flat_indices_device = torch.cat(candidate_flat_indices, dim=0)
        candidate_weights_device = torch.cat(candidate_weights, dim=0)
    else:
        candidate_keys_cpu = torch.empty((0, 3), dtype=torch.int64)
        candidate_stats_cpu = torch.empty((0, 4), dtype=torch.float64)
        candidate_flat_indices_device = torch.empty(0, device=device, dtype=torch.int64)
        candidate_weights_device = torch.empty(0, device=device, dtype=torch.float32)

    max_e = torch.stack(positive_e_maxima).max() if positive_e_maxima else torch.tensor(float("-inf"), device=device)
    max_e = torch.where(torch.isfinite(max_e), max_e, torch.zeros_like(max_e))
    metric_tensor = (
        torch.stack(
            [
                _sum_scalars(denominators, device),
                _sum_scalars(proposed_costs, device),
                _sum_scalars(valid_token_counts, device),
                _sum_scalars(q3_token_counts, device),
                _sum_scalars(applied_token_counts, device),
                _sum_scalars(eligible_counts, device),
                _sum_scalars(x1_trigger_counts, device),
                _sum_scalars(x2_trigger_counts, device),
                _sum_scalars(positive_e_sums, device),
                max_e.to(dtype=torch.float64),
            ]
        )
        .detach()
        .cpu()
    )
    (
        denominator_value,
        proposed_cost_value,
        valid_tokens_value,
        q3_tokens_value,
        applied_tokens_value,
        eligible_segments_value,
        x1_triggered_value,
        x2_triggered_value,
        positive_e_sum_value,
        positive_e_max_value,
    ) = metric_tensor.tolist()

    return SegmentGateAnalysis(
        candidate_keys=candidate_keys_cpu,
        candidate_stats=candidate_stats_cpu,
        candidate_flat_indices=candidate_flat_indices_device,
        candidate_weights=candidate_weights_device,
        sample_segment_offsets=sample_segment_offsets,
        sample_num_segments=sample_num_segments,
        sample_lengths=sample_lengths,
        window_size=config.window_size,
        apply_scope=config.apply_scope,
        total_segments=total_segments,
        denominator=denominator_value,
        proposed_pg_cost=proposed_cost_value,
        valid_tokens=valid_tokens_value,
        q3_tokens=q3_tokens_value,
        applied_tokens=applied_tokens_value,
        eligible_segments=eligible_segments_value,
        x1_triggered_segments=x1_triggered_value,
        x2_triggered_segments=x2_triggered_value,
        positive_e_sum=positive_e_sum_value,
        positive_e_max=positive_e_max_value,
    )


def select_budgeted_segments(
    *,
    candidate_keys: torch.Tensor,
    candidate_e: torch.Tensor,
    candidate_pg_cost: torch.Tensor,
    denominator: float,
    budget_max: float,
) -> torch.Tensor:
    """Return a mask for the highest-risk whole-segment prefix within budget.

    NumPy ``lexsort`` applies the exact ``(-e, dp, sample, segment)`` key
    without constructing one Python object per candidate. The first cumulative
    cost that exceeds the budget terminates the accepted prefix, preserving the
    documented ``break`` behavior.
    """

    if candidate_keys.ndim != 2 or candidate_keys.shape[1] != 3:
        raise ValueError("candidate_keys must have shape [num_candidates, 3]")
    num_candidates = candidate_keys.shape[0]
    if candidate_e.shape != (num_candidates,) or candidate_pg_cost.shape != (num_candidates,):
        raise ValueError("candidate feature and cost tensors must match candidate_keys")
    if num_candidates == 0:
        return torch.empty(0, dtype=torch.bool)

    keys = candidate_keys.detach().to(device="cpu", dtype=torch.int64).numpy()
    exceedance = candidate_e.detach().to(device="cpu", dtype=torch.float64).numpy()
    costs = candidate_pg_cost.detach().to(device="cpu", dtype=torch.float64).numpy()
    if np.any(costs < 0):
        raise ValueError("candidate PG costs must be non-negative")
    order = np.lexsort(
        (
            keys[:, 2],
            keys[:, 1],
            keys[:, 0],
            -exceedance,
        )
    )
    budget = max(denominator, 0.0) * budget_max
    tolerance = max(1e-12, budget * 1e-12)
    cumulative_cost = np.cumsum(costs[order], dtype=np.float64)
    over_budget = cumulative_cost > budget + tolerance
    prefix_length = int(np.flatnonzero(over_budget)[0]) if np.any(over_budget) else num_candidates
    accepted = np.zeros(num_candidates, dtype=np.bool_)
    accepted[order[:prefix_length]] = True
    return torch.from_numpy(accepted)


def materialize_segment_weights(
    *,
    raw_delta_list: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    analysis: SegmentGateAnalysis,
    accepted_candidate_mask: torch.Tensor,
) -> list[torch.Tensor]:
    """Vectorize accepted segment weights back to the configured token scope."""

    if len(raw_delta_list) != len(loss_masks):
        raise ValueError("raw_delta_list and loss_masks must have equal lengths")
    if len(raw_delta_list) != len(analysis.sample_lengths):
        raise ValueError("segment analysis does not match the number of rollout samples")
    device = raw_delta_list[0].device if raw_delta_list else torch.device("cpu")
    if accepted_candidate_mask.shape != (analysis.num_candidates,):
        raise ValueError("accepted candidate mask does not match segment analysis")
    flat_segment_weights = torch.ones(
        analysis.total_segments,
        device=device,
        dtype=torch.float32,
    )
    if analysis.num_candidates > 0:
        accepted_mask = accepted_candidate_mask.to(device=device, dtype=torch.bool)
        accepted_indices = analysis.candidate_flat_indices[accepted_mask]
        flat_segment_weights[accepted_indices] = analysis.candidate_weights[accepted_mask]

    weights: list[torch.Tensor] = []
    for sample_index, (raw_delta, loss_mask) in enumerate(zip(raw_delta_list, loss_masks, strict=True)):
        length = analysis.sample_lengths[sample_index]
        num_segments = analysis.sample_num_segments[sample_index]
        if length == 0:
            weights.append(torch.empty_like(raw_delta, dtype=torch.float32))
            continue
        segment_offset = analysis.sample_segment_offsets[sample_index]
        segment_weights = flat_segment_weights[segment_offset : segment_offset + num_segments]
        token_weights = segment_weights.unsqueeze(1).expand(num_segments, analysis.window_size).reshape(-1)[:length]
        valid_mask = loss_mask.to(raw_delta.device) > 0
        apply_mask = (raw_delta < 0) & valid_mask if analysis.apply_scope == "q3" else valid_mask
        weights.append(
            torch.where(
                apply_mask,
                token_weights.to(raw_delta.device),
                torch.ones_like(raw_delta, dtype=torch.float32),
            )
        )
    return weights


def apply_segment_pg_weights(
    pg_loss: torch.Tensor,
    segment_pg_weights: list[torch.Tensor],
) -> torch.Tensor:
    """Apply precomputed rollout-level weights to a concatenated token PG loss."""

    weights = torch.cat(segment_pg_weights, dim=0).to(
        device=pg_loss.device,
        dtype=pg_loss.dtype,
    )
    if weights.shape != pg_loss.shape:
        raise ValueError(f"segment_pg_weights shape {weights.shape} does not match pg_loss {pg_loss.shape}")
    return pg_loss * weights


def resolve_segment_repair_tau(
    tau_values: list[float | None] | tuple[float | None, ...] | None,
) -> float:
    """Resolve one frozen repair threshold shared by a training microbatch."""

    if not tau_values:
        raise ValueError(
            "segment repair requires an active segment-gate calibration with "
            "segment_repair_tau attached to the training batch"
        )
    try:
        tau_repair = float(tau_values[0])
    except (TypeError, ValueError) as exc:
        raise ValueError("segment repair state is missing a numeric tau_repair threshold") from exc
    # tau_repair == 0 would degenerate the deep-region trigger into all of Q3,
    # which is a different method. Calibration cannot produce it (negative
    # depths are strictly positive), so reject it rather than represent it.
    if not math.isfinite(tau_repair) or tau_repair <= 0:
        raise ValueError("segment repair tau_repair must be finite and positive, " f"got {tau_repair}")
    try:
        inconsistent = any(float(value) != tau_repair for value in tau_values[1:])
    except (TypeError, ValueError) as exc:
        raise ValueError("segment repair requires numeric tau_repair values for every sample") from exc
    if inconsistent:
        raise ValueError("segment repair requires one identical tau_repair value for every " "sample in a microbatch")
    return tau_repair


def resolve_segment_repair_batch_tau(
    tau_values: list[float | None] | tuple[float | None, ...] | None,
) -> float | None:
    """Return ``None`` for the inactive reference window, else one valid tau."""

    if tau_values is None:
        raise ValueError("segment repair requires segment_repair_tau from the segment-gate manager")
    if not tau_values or all(value is None for value in tau_values):
        return None
    return resolve_segment_repair_tau(tau_values)


def compute_segment_repair_loss(
    *,
    raw_delta_grad: torch.Tensor,
    advantages_detached: torch.Tensor,
    tau_repair: float,
    huber_kappa: float,
    reduce_tokens: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the Q3 deep-gap repair objective and additive statistics.

    The trigger is evaluated from detached tensors and is therefore fixed for
    this forward/backward pass. Only the exact Huber interior keeps gradient:

    ``u = -tau_repair - raw_delta_grad``

    ``H(u) = 0.5 * u**2`` for ``u <= kappa`` and
    ``H(u) = kappa * (u - 0.5 * kappa)`` otherwise.

    ``reduce_tokens`` is expected to apply the original valid-token mask. Under
    the component-one fixed-token setup it returns additive token sums; the
    training loop applies the common ``sum(mask)`` denominator afterwards.

    Returns:
        ``(huber_sum, trigger_count, excess_sum)``. The coefficient ``lambda``
        is intentionally applied by the caller so the helper exactly represents
        the unscaled repair geometry.
    """

    if raw_delta_grad.ndim != 1 or advantages_detached.ndim != 1:
        raise ValueError("segment repair inputs must be 1D token tensors")
    if raw_delta_grad.shape != advantages_detached.shape:
        raise ValueError("segment repair raw_delta_grad and advantages_detached shapes must match")
    if not math.isfinite(tau_repair) or tau_repair <= 0:
        raise ValueError("segment repair tau_repair must be finite and positive, " f"got {tau_repair}")
    if not math.isfinite(huber_kappa) or huber_kappa <= 0:
        raise ValueError("segment repair huber_kappa must be finite and positive, " f"got {huber_kappa}")

    delta_detached = raw_delta_grad.detach()
    advantage = advantages_detached.detach().to(raw_delta_grad.device)
    trigger = (advantage < 0) & (delta_detached < -tau_repair)

    # The detached condition makes non-triggered objectives and gradients zero.
    excess = torch.where(
        trigger,
        -tau_repair - raw_delta_grad,
        torch.zeros_like(raw_delta_grad),
    )
    huber = torch.where(
        excess <= huber_kappa,
        0.5 * excess.square(),
        huber_kappa * (excess - 0.5 * huber_kappa),
    )
    trigger_float = trigger.to(dtype=raw_delta_grad.dtype)

    return (
        reduce_tokens(huber),
        reduce_tokens(trigger_float),
        reduce_tokens(excess.detach()),
    )


def local_gate_statistics(
    analysis: SegmentGateAnalysis,
    accepted_candidate_mask: torch.Tensor,
) -> dict[str, float]:
    if accepted_candidate_mask.shape != (analysis.num_candidates,):
        raise ValueError("accepted candidate mask does not match segment analysis")
    accepted_mask = accepted_candidate_mask.to(device="cpu", dtype=torch.bool)
    actual_pg_cost = float(analysis.candidate_stats[accepted_mask, 1].sum().item())
    actual_token_removed = float(analysis.candidate_stats[accepted_mask, 2].sum().item())
    actual_q3_token_removed = float(analysis.candidate_stats[accepted_mask, 3].sum().item())
    candidate_count = float(analysis.num_candidates)
    admitted_count = float(accepted_mask.sum().item())
    return {
        "eligible_segments": analysis.eligible_segments,
        "candidate_segments": candidate_count,
        "x1_triggered_segments": analysis.x1_triggered_segments,
        "x2_triggered_segments": analysis.x2_triggered_segments,
        "positive_e_sum": analysis.positive_e_sum,
        "positive_e_max": analysis.positive_e_max,
        "pg_denominator": analysis.denominator,
        "proposed_pg_cost": analysis.proposed_pg_cost,
        "actual_pg_cost": actual_pg_cost,
        "valid_tokens": analysis.valid_tokens,
        "actual_token_removed": actual_token_removed,
        "applied_tokens": analysis.applied_tokens,
        "applied_weight_sum": analysis.applied_tokens - actual_token_removed,
        "q3_tokens": analysis.q3_tokens,
        "q3_weight_sum": analysis.q3_tokens - actual_q3_token_removed,
        "admitted_segments": admitted_count,
    }


def config_from_args(args: Any) -> SegmentGateConfig:
    mode = getattr(args, "seg_mode", "calibrate")
    config_path = getattr(args, "seg_config_path", None)
    if mode == "fixed":
        if config_path is None:
            raise ValueError("fixed segment gate requires --seg-config-path")
        return load_fixed_segment_gate_policy(config_path).config
    if mode != "calibrate":
        raise ValueError(
            "absolute-risk segment gate mode must be one of " f"{sorted(SEGMENT_GATE_MODES)}, got {mode!r}"
        )
    config = SegmentGateConfig(
        mode="calibrate",
        window_size=args.seg_window_size,
        apply_scope=args.seg_apply_scope,
        ref_start_rollout=args.seg_ref_start_rollout,
        ref_rounds=args.seg_ref_rounds,
        target_fpr=args.seg_fpr,
        quantile_deep=args.seg_quantile_deep,
        quantile_repair=args.seg_quantile_repair,
        quantile_full=args.seg_quantile_full,
        weight_min=args.seg_weight_min,
        budget_max=args.seg_budget_max,
    )
    config.validate()
    if config_path is not None and Path(config_path).exists():
        # Fail before launching distributed workers when the unified path points
        # at a fixed policy (or an incompatible calibration) in calibrate mode.
        load_segment_gate_state(config_path, config)
    return config


def validate_segment_repair_training_args(args: Any) -> None:
    """Validate the public component-two controls without Megatron dependencies."""

    if not getattr(args, "seg_repair_enable", False):
        return
    if not getattr(args, "seg_enable", False):
        raise ValueError("segment repair requires --seg-enable")
    repair_coef = float(args.seg_repair_coef)
    repair_kappa = float(args.seg_repair_huber_kappa)
    if not math.isfinite(repair_coef) or repair_coef <= 0:
        raise ValueError("segment repair requires --seg-repair-coef to be finite and positive")
    if not math.isfinite(repair_kappa) or repair_kappa <= 0:
        raise ValueError("segment repair requires --seg-repair-huber-kappa to be finite and positive")


def validate_segment_gate_training_args(args: Any) -> SegmentGateConfig:
    """Validate execution-mode invariants required by the absolute-risk gate."""

    validate_segment_repair_training_args(args)

    if not args.compute_advantages_and_returns:
        raise ValueError(
            "absolute-risk segment gate requires advantage and old-logprob "
            "precomputation; remove --disable-compute-advantages-and-returns"
        )
    if args.advantage_estimator != "grpo":
        raise ValueError("absolute-risk segment gate currently requires --advantage-estimator grpo")
    if not args.use_tis:
        raise ValueError("absolute-risk segment gate requires standard TIS (--use-tis)")
    if args.custom_tis_function_path is not None:
        raise ValueError("absolute-risk segment gate does not support --custom-tis-function-path")
    if args.use_opsm:
        raise ValueError("absolute-risk segment gate does not support --use-opsm")
    if args.custom_pg_loss_reducer_function_path is not None:
        raise ValueError("absolute-risk segment gate requires the standard fixed-token PG reducer")
    custom_loss_owns_pg_reduction = (
        getattr(args, "loss_type", "policy_loss") == "custom_loss"
        and getattr(args, "custom_loss_function_path", None) is not None
    )
    if not args.calculate_per_token_loss and not custom_loss_owns_pg_reduction:
        raise ValueError(
            "absolute-risk segment gate requires --calculate-per-token-loss "
            "so the PG-mass budget matches the documented fixed-token denominator; "
            "an explicit --loss-type custom_loss with --custom-loss-function-path "
            "may own the PG reduction instead"
        )
    if args.use_opd:
        raise ValueError("absolute-risk segment gate currently does not support token-varying " "OPD advantages")
    if args.use_rollout_logprobs:
        raise ValueError("absolute-risk segment gate requires recomputed train logprobs")
    if args.update_weights_interval != 1:
        raise ValueError("absolute-risk segment gate requires --update-weights-interval 1")
    if args.num_steps_per_rollout is not None and args.num_steps_per_rollout != 1:
        raise ValueError("absolute-risk segment gate requires --num-steps-per-rollout 1")
    if args.num_steps_per_rollout is None:
        expected_global_batch_size = args.rollout_batch_size * args.n_samples_per_prompt
        if args.global_batch_size != expected_global_batch_size:
            raise ValueError(
                "absolute-risk segment gate requires exactly one optimizer step "
                "per rollout: set --global-batch-size to rollout_batch_size * "
                f"n_samples_per_prompt = {expected_global_batch_size}, got "
                f"{args.global_batch_size}"
            )
    if getattr(args, "context_parallel_size", 1) != 1:
        raise ValueError("absolute-risk segment gate currently requires context_parallel_size=1")
    if getattr(args, "tensor_model_parallel_size", 1) != 1:
        raise ValueError("absolute-risk segment gate currently requires tensor_model_parallel_size=1")
    return config_from_args(args)
