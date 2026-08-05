"""Megatron orchestration for the absolute-risk segment gate."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from megatron.core import mpu

from slime.utils.distributed_utils import get_gloo_group
from slime.utils.segment_gate import (
    FixedSegmentGatePolicy,
    SegmentGateAnalysis,
    SegmentGateConfig,
    analyze_segment_gate,
    build_reference_payload,
    calibrate_segment_gate,
    config_from_args,
    load_fixed_segment_gate_policy,
    load_partial_state,
    load_segment_gate_state,
    local_gate_statistics,
    materialize_segment_weights,
    merge_reference_payloads,
    merge_reference_shards,
    new_partial_state,
    parse_fixed_segment_gate_policy,
    partial_state_path,
    reconcile_partial_state,
    remove_reference_shards,
    resolve_segment_repair_tau,
    save_partial_state,
    save_reference_round_shard,
    save_segment_gate_state,
    segment_gate_is_active,
    select_budgeted_segments,
    snapshot_fixed_segment_gate_policy,
    validate_final_state_resume,
    validate_partial_shards,
)
from slime.utils.types import RolloutBatch

logger = logging.getLogger(__name__)


class MegatronSegmentGate:
    """Own reference calibration and per-rollout global budget decisions."""

    def __init__(self, args: Any, start_rollout_id: int):
        self.args = args
        self.mode = args.seg_mode
        self.config: SegmentGateConfig = config_from_args(args)
        if mpu.get_context_parallel_world_size() != 1:
            raise ValueError("absolute-risk segment gate currently requires cp_size==1")
        if mpu.get_tensor_model_parallel_world_size() != 1:
            raise ValueError("absolute-risk segment gate currently requires tp_size==1")
        self.config_path = Path(args.seg_config_path) if args.seg_config_path is not None else None
        self.partial_path = (
            partial_state_path(self.config_path) if self.mode == "calibrate" and self.config_path is not None else None
        )
        self._is_last_stage = mpu.is_pipeline_last_stage()
        self._is_reference_worker = self._is_last_stage
        self._is_coordinator = (
            self._is_reference_worker and mpu.get_data_parallel_rank(with_context_parallel=False) == 0
        )
        self._coordinator_rank = self._find_coordinator_rank()
        self._partial: dict[str, Any] | None = None
        self._memory_reference_rounds: list[dict[str, torch.Tensor | int]] = []
        self.state: dict[str, Any] | None = None
        self.policy_fingerprint: str | None = None
        self.collected_rollout_ids: list[int] = []
        self._bootstrap(start_rollout_id)

    def _find_coordinator_rank(self) -> int:
        world_size = dist.get_world_size()
        candidate = dist.get_rank() if self._is_coordinator else world_size
        rank_tensor = torch.tensor([candidate], dtype=torch.long)
        dist.all_reduce(rank_tensor, op=dist.ReduceOp.MIN, group=get_gloo_group())
        coordinator_rank = int(rank_tensor.item())
        if coordinator_rank >= world_size:
            raise RuntimeError("failed to select an absolute-risk segment-gate coordinator rank")
        return coordinator_rank

    def _bootstrap(self, start_rollout_id: int) -> None:
        bootstrap: dict[str, Any] | None = None
        if self._is_coordinator:
            try:
                bootstrap = self._bootstrap_on_coordinator(start_rollout_id)
            except Exception as exc:
                bootstrap = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "state": None,
                    "collected_rollout_ids": [],
                }

        objects = [bootstrap]
        dist.broadcast_object_list(
            objects,
            src=self._coordinator_rank,
            group=get_gloo_group(),
        )
        bootstrap = objects[0]
        if bootstrap.get("error") is not None:
            raise RuntimeError("absolute-risk segment-gate coordinator bootstrap failed: " f"{bootstrap['error']}")
        self.state = bootstrap["state"]
        self.collected_rollout_ids = list(bootstrap["collected_rollout_ids"])

        if self.mode == "fixed":
            fixed_policy = parse_fixed_segment_gate_policy(bootstrap["effective_policy"])
            if fixed_policy.fingerprint != bootstrap["policy_fingerprint"]:
                raise RuntimeError("fixed segment-gate policy changed while workers were starting")
            self.config = fixed_policy.config
            self.policy_fingerprint = fixed_policy.fingerprint

        if self.state is not None:
            if self.mode == "fixed":
                logger.info(
                    "Loaded fixed absolute-risk segment-gate policy; "
                    "activation_rollout=%s scope=%s weight_min=%s budget_max=%s "
                    "thresholds=%s fingerprint=%s config=%s",
                    self.config.activation_rollout,
                    self.config.apply_scope,
                    self.config.weight_min,
                    self.config.budget_max,
                    self.state["thresholds"],
                    self.policy_fingerprint,
                    self.config_path,
                )
            else:
                logger.info(
                    "Loaded absolute-risk segment-gate calibration; " "activation_rollout=%s state=%s",
                    self.state["reference_window"]["activation_rollout"],
                    self.config_path,
                )

    def _bootstrap_on_coordinator(self, start_rollout_id: int) -> dict[str, Any]:
        assert self._is_coordinator
        if self.mode == "fixed":
            assert self.config_path is not None
            policy = load_fixed_segment_gate_policy(self.config_path)
            self._snapshot_fixed_policy(policy)
            return {
                "error": None,
                "state": policy.state,
                "collected_rollout_ids": [],
                "effective_policy": policy.effective_policy,
                "policy_fingerprint": policy.fingerprint,
            }

        if self.config_path is None:
            if start_rollout_id > self.config.ref_start_rollout:
                raise ValueError(
                    "absolute-risk segment gate has no config path, but training starts "
                    f"after the reference-window start ({start_rollout_id} > "
                    f"{self.config.ref_start_rollout}); pass --seg-config-path to resume"
                )
            self._partial = {"collected_rollout_ids": []}
        elif self.config_path.exists():
            validate_final_state_resume(start_rollout_id, self.config)
            assert self.partial_path is not None
            self.state = load_segment_gate_state(self.config_path, self.config)
            self.collected_rollout_ids = list(self.state["reference_window"]["rollout_ids"])
            if self.partial_path.exists():
                logger.warning(
                    "Ignoring stale absolute-risk segment-gate partial manifest " "because final state exists: %s",
                    self.partial_path,
                )
        elif self.partial_path is not None and self.partial_path.exists():
            self._partial = load_partial_state(self.partial_path, self.config)
            validate_partial_shards(self.config_path, self._partial)
            removed_entries = reconcile_partial_state(
                self._partial,
                start_rollout_id,
                self.config,
            )
            if removed_entries:
                save_partial_state(self.partial_path, self._partial)
                remove_reference_shards(self.config_path, removed_entries)
                logger.warning(
                    "Truncated absolute-risk segment-gate partial state to %s "
                    "reference rollouts after checkpoint rollback",
                    len(self._partial["collected_rollout_ids"]),
                )
            self.collected_rollout_ids = list(self._partial["collected_rollout_ids"])
            if len(self.collected_rollout_ids) == self.config.ref_rounds:
                if start_rollout_id != self.config.activation_rollout:
                    raise ValueError(
                        "complete absolute-risk segment-gate partial state can only "
                        f"finalize at activation rollout {self.config.activation_rollout}; "
                        f"got {start_rollout_id}"
                    )
                self._finalize_reference()
        else:
            if start_rollout_id > self.config.ref_start_rollout:
                raise ValueError(
                    "absolute-risk segment gate has no final/partial state, but "
                    f"training starts after the reference-window start "
                    f"({start_rollout_id} > {self.config.ref_start_rollout})"
                )
            self._partial = new_partial_state(self.config)

        return {
            "error": None,
            "state": self.state,
            "collected_rollout_ids": self.collected_rollout_ids,
        }

    def _snapshot_fixed_policy(self, policy: FixedSegmentGatePolicy) -> None:
        save_dir = getattr(self.args, "save", None)
        if save_dir is None:
            return
        snapshot_path, existing = snapshot_fixed_segment_gate_policy(save_dir, policy)
        mismatched_by_dir: dict[Path, list[str]] = {}
        if existing:
            mismatched_by_dir[Path(save_dir)] = [path.name for path in existing]

        load_dir = getattr(self.args, "load", None)
        if load_dir is not None and Path(load_dir) != Path(save_dir):
            load_snapshots = sorted(Path(load_dir).glob("segment_gate_effective_policy.*.json"))
            mismatched_load = [path.name for path in load_snapshots if policy.fingerprint not in path.name]
            if mismatched_load:
                mismatched_by_dir[Path(load_dir)] = mismatched_load

        if mismatched_by_dir:
            logger.warning(
                "Fixed segment-gate policy differs from policy snapshots associated "
                "with the load/save checkpoint directories; continuing for intentional "
                "debugging. existing=%s new=%s",
                mismatched_by_dir,
                snapshot_path.name,
            )

    def _finalize_reference(self) -> None:
        assert self._is_coordinator
        assert self._partial is not None
        if self.config_path is None:
            merged_reference = merge_reference_payloads(self._memory_reference_rounds)
        else:
            merged_reference = merge_reference_shards(
                self.config_path,
                self._partial,
            )

        self.state = calibrate_segment_gate(
            merged_reference=merged_reference,
            collected_rollout_ids=self._partial["collected_rollout_ids"],
            config=self.config,
        )
        if self.config_path is not None:
            assert self.partial_path is not None
            save_segment_gate_state(self.config_path, self.state)
            remove_reference_shards(self.config_path, list(self._partial["rounds"]))
            if self.partial_path.exists():
                self.partial_path.unlink()
        self._memory_reference_rounds.clear()
        logger.info(
            "Calibrated absolute-risk segment gate: tau_deep=%.6f " "tau_repair=%.6f pf=%.6f union_fpr=%.6f state=%s",
            self.state["thresholds"]["tau_deep"],
            self.state["thresholds"]["tau_repair"],
            self.state["thresholds"]["pf"],
            self.state["thresholds"]["union_fpr"],
            self.config_path if self.config_path is not None else "<memory-only>",
        )

    @staticmethod
    def _raw_delta_list(rollout_data: RolloutBatch) -> list[torch.Tensor]:
        if "log_probs" not in rollout_data or "rollout_log_probs" not in rollout_data:
            raise ValueError(
                "absolute-risk segment gate requires both pre-update train log_probs " "and rollout_log_probs"
            )
        return [
            (train_logp - rollout_logp).detach()
            for train_logp, rollout_logp in zip(
                rollout_data["log_probs"],
                rollout_data["rollout_log_probs"],
                strict=True,
            )
        ]

    def _attach_unit_weights(self, rollout_data: RolloutBatch) -> None:
        if not self._is_last_stage:
            return
        rollout_data["segment_pg_weights"] = [
            torch.ones_like(logp, dtype=torch.float32) for logp in rollout_data["log_probs"]
        ]
        if self.args.seg_repair_enable:
            # An explicit all-None list distinguishes the inactive reference
            # window from a missing manager-produced batch field.
            rollout_data["segment_repair_tau"] = [None for _ in rollout_data["log_probs"]]

    def _attach_repair_threshold(self, rollout_data: RolloutBatch) -> None:
        if not self.args.seg_repair_enable:
            return
        assert self.state is not None
        tau_repair = resolve_segment_repair_tau([self.state.get("thresholds", {}).get("tau_repair")])
        num_samples = len(rollout_data["response_lengths"])
        rollout_data["segment_repair_tau"] = [tau_repair] * num_samples

    def _attach_scalar_metrics(
        self,
        rollout_data: RolloutBatch,
        metrics: dict[str, float],
    ) -> None:
        if not self._is_reference_worker:
            return
        num_samples = len(rollout_data["response_lengths"])
        for key, value in metrics.items():
            rollout_data[key] = [float(value)] * num_samples

    def _collect_reference_round(
        self,
        rollout_id: int,
        rollout_data: RolloutBatch,
    ) -> None:
        expected_rollout_id = self.config.ref_start_rollout + len(self.collected_rollout_ids)
        if rollout_id < expected_rollout_id:
            return
        if rollout_id > expected_rollout_id:
            raise ValueError(
                "absolute-risk segment-gate reference window has a gap: "
                f"expected rollout {expected_rollout_id}, got {rollout_id}"
            )

        coordinator_error = None
        if self._is_reference_worker:
            local_payload = build_reference_payload(
                raw_delta_list=self._raw_delta_list(rollout_data),
                advantages_list=rollout_data["advantages"],
                loss_masks=rollout_data["loss_masks"],
                window_size=self.config.window_size,
            )
            dp_world_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
            gathered_payloads = [None] * dp_world_size if self._is_coordinator else None
            dist.gather_object(
                local_payload,
                gathered_payloads,
                dst=mpu.get_data_parallel_src_rank(with_context_parallel=False),
                group=mpu.get_data_parallel_group_gloo(with_context_parallel=False),
            )
            if self._is_coordinator:
                try:
                    assert self._partial is not None
                    merged_payload = merge_reference_payloads(gathered_payloads)
                    if self.config_path is None:
                        self._memory_reference_rounds.append(merged_payload)
                        round_entry = None
                    else:
                        round_entry = save_reference_round_shard(
                            self.config_path,
                            rollout_id,
                            merged_payload,
                        )

                    self._partial["collected_rollout_ids"].append(rollout_id)
                    if round_entry is not None:
                        self._partial["rounds"].append(round_entry)
                    self.collected_rollout_ids = list(self._partial["collected_rollout_ids"])
                    if self.partial_path is not None:
                        save_partial_state(self.partial_path, self._partial)
                    if len(self.collected_rollout_ids) == self.config.ref_rounds:
                        self._finalize_reference()
                except Exception as exc:
                    coordinator_error = f"{type(exc).__name__}: {exc}"

        progress: dict[str, Any] | None = None
        if self._is_coordinator:
            progress = {
                "error": coordinator_error,
                "state": self.state,
                "collected_rollout_ids": self.collected_rollout_ids,
            }
        objects = [progress]
        dist.broadcast_object_list(
            objects,
            src=self._coordinator_rank,
            group=get_gloo_group(),
        )
        progress = objects[0]
        if progress.get("error") is not None:
            raise RuntimeError("absolute-risk segment-gate reference calibration failed: " f"{progress['error']}")
        self.state = progress["state"]
        self.collected_rollout_ids = list(progress["collected_rollout_ids"])

    def _global_budget_decision(
        self,
        analysis: SegmentGateAnalysis,
    ) -> dict[str, Any]:
        local_totals = torch.tensor(
            [analysis.denominator, analysis.proposed_pg_cost],
            dtype=torch.float64,
        )
        dist.all_reduce(
            local_totals,
            group=mpu.get_data_parallel_group_gloo(with_context_parallel=False),
        )
        global_denominator, global_proposed_cost = local_totals.tolist()
        proposed_budget = global_proposed_cost / global_denominator if global_denominator > 0 else 0.0
        budget_saturated = proposed_budget > self.config.budget_max

        if not budget_saturated:
            accepted_candidate_mask = torch.ones(
                analysis.num_candidates,
                dtype=torch.bool,
            )
        else:
            dp_world_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
            local_candidates = {
                "keys": analysis.candidate_keys,
                "e": analysis.candidate_stats[:, 0],
                "pg_cost": analysis.candidate_stats[:, 1],
            }
            gathered_candidates: list[dict[str, torch.Tensor] | None] = [None] * dp_world_size
            dist.all_gather_object(
                gathered_candidates,
                local_candidates,
                group=mpu.get_data_parallel_group_gloo(with_context_parallel=False),
            )
            global_keys = torch.cat(
                [candidate["keys"] for candidate in gathered_candidates],
                dim=0,
            )
            global_e = torch.cat(
                [candidate["e"] for candidate in gathered_candidates],
                dim=0,
            )
            global_pg_cost = torch.cat(
                [candidate["pg_cost"] for candidate in gathered_candidates],
                dim=0,
            )
            accepted_global_mask = select_budgeted_segments(
                candidate_keys=global_keys,
                candidate_e=global_e,
                candidate_pg_cost=global_pg_cost,
                denominator=global_denominator,
                budget_max=self.config.budget_max,
            )
            local_dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
            accepted_candidate_mask = accepted_global_mask[global_keys[:, 0] == local_dp_rank]
            if accepted_candidate_mask.numel() != analysis.num_candidates:
                raise RuntimeError("global segment-gate budget decision returned an invalid local mask")

        return {
            "accepted_candidate_mask": accepted_candidate_mask,
            "budget_saturated": budget_saturated,
        }

    def _global_metrics(
        self,
        analysis: SegmentGateAnalysis,
        accepted_candidate_mask: torch.Tensor,
        *,
        budget_saturated: bool,
    ) -> dict[str, float]:
        local = local_gate_statistics(analysis, accepted_candidate_mask)
        sum_keys = [
            "eligible_segments",
            "candidate_segments",
            "x1_triggered_segments",
            "x2_triggered_segments",
            "positive_e_sum",
            "pg_denominator",
            "proposed_pg_cost",
            "actual_pg_cost",
            "valid_tokens",
            "actual_token_removed",
            "applied_tokens",
            "applied_weight_sum",
            "q3_tokens",
            "q3_weight_sum",
            "admitted_segments",
        ]
        values = torch.tensor([local[key] for key in sum_keys], dtype=torch.float64)
        dist.all_reduce(
            values,
            group=mpu.get_data_parallel_group_gloo(with_context_parallel=False),
        )
        global_values = dict(zip(sum_keys, values.tolist(), strict=True))
        max_e = torch.tensor([local["positive_e_max"]], dtype=torch.float64)
        dist.all_reduce(
            max_e,
            op=dist.ReduceOp.MAX,
            group=mpu.get_data_parallel_group_gloo(with_context_parallel=False),
        )

        eligible = max(global_values["eligible_segments"], 1.0)
        candidates = global_values["candidate_segments"]
        pg_denominator = global_values["pg_denominator"]
        valid_tokens = max(global_values["valid_tokens"], 1.0)
        applied_tokens = global_values["applied_tokens"]
        q3_tokens = global_values["q3_tokens"]
        return {
            "seg_trigger_frac": candidates / eligible,
            "seg_x1_trigger_frac": global_values["x1_triggered_segments"] / eligible,
            "seg_x2_trigger_frac": global_values["x2_triggered_segments"] / eligible,
            "seg_exceed_mean": global_values["positive_e_sum"] / max(candidates, 1.0),
            "seg_exceed_max": float(max_e.item()),
            "seg_pg_mass_removed": (global_values["actual_pg_cost"] / pg_denominator if pg_denominator > 0 else 0.0),
            "seg_token_weight_removed": global_values["actual_token_removed"] / valid_tokens,
            "seg_budget_saturated": float(budget_saturated),
            "seg_candidate_segments": candidates,
            "seg_admitted_segments": global_values["admitted_segments"],
            "seg_applied_weight_mean": (
                global_values["applied_weight_sum"] / applied_tokens if applied_tokens > 0 else 1.0
            ),
            "seg_q3_weight_mean": (global_values["q3_weight_sum"] / q3_tokens if q3_tokens > 0 else 1.0),
        }

    def _apply_active_gate(
        self,
        rollout_data: RolloutBatch,
    ) -> None:
        assert self.state is not None
        if not self._is_last_stage:
            return

        self._attach_repair_threshold(rollout_data)
        raw_delta_list = self._raw_delta_list(rollout_data)
        dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
        analysis = analyze_segment_gate(
            raw_delta_list=raw_delta_list,
            advantages_list=rollout_data["advantages"],
            loss_masks=rollout_data["loss_masks"],
            state=self.state,
            config=self.config,
            tis_clip_low=self.args.tis_clip_low,
            tis_clip_high=self.args.tis_clip,
            dp_rank=dp_rank,
        )
        decision = self._global_budget_decision(analysis)
        accepted_candidate_mask = decision["accepted_candidate_mask"]
        rollout_data["segment_pg_weights"] = materialize_segment_weights(
            raw_delta_list=raw_delta_list,
            loss_masks=rollout_data["loss_masks"],
            analysis=analysis,
            accepted_candidate_mask=accepted_candidate_mask,
        )
        metrics = self._global_metrics(
            analysis,
            accepted_candidate_mask,
            budget_saturated=decision["budget_saturated"],
        )
        metrics.update(
            {
                "seg_gate_active": 1.0,
                "seg_policy_fixed": float(self.mode == "fixed"),
                "seg_ref_progress": 1.0,
                "seg_ref_ready": 1.0,
            }
        )
        self._attach_scalar_metrics(rollout_data, metrics)

    def prepare_rollout(
        self,
        *,
        rollout_id: int,
        rollout_data: RolloutBatch,
        num_steps_per_rollout: int,
    ) -> None:
        if num_steps_per_rollout != 1:
            raise ValueError(
                "absolute-risk segment gate requires exactly one optimizer step "
                f"per rollout; got {num_steps_per_rollout}"
            )

        if self.mode == "fixed":
            if not segment_gate_is_active(self.config, rollout_id):
                # The downstream loss expects a weight tensor even when the
                # gate is inactive. All-ones is the exact no-op representation.
                self._attach_unit_weights(rollout_data)
                self._attach_scalar_metrics(
                    rollout_data,
                    {
                        "seg_ref_progress": 1.0,
                        "seg_ref_ready": 1.0,
                        "seg_gate_active": 0.0,
                        "seg_policy_fixed": 1.0,
                    },
                )
                return
            self._apply_active_gate(rollout_data)
            return

        if rollout_id < self.config.ref_start_rollout:
            self._attach_unit_weights(rollout_data)
            self._attach_scalar_metrics(
                rollout_data,
                {
                    "seg_ref_progress": 0.0,
                    "seg_ref_ready": 0.0,
                    "seg_gate_active": 0.0,
                    "seg_policy_fixed": 0.0,
                },
            )
            return

        if rollout_id < self.config.activation_rollout:
            if self.state is None:
                self._collect_reference_round(rollout_id, rollout_data)
            self._attach_unit_weights(rollout_data)
            self._attach_scalar_metrics(
                rollout_data,
                {
                    "seg_ref_progress": len(self.collected_rollout_ids) / self.config.ref_rounds,
                    "seg_ref_ready": float(self.state is not None),
                    "seg_gate_active": 0.0,
                    "seg_policy_fixed": 0.0,
                },
            )
            return

        if self.state is None:
            raise ValueError(
                "absolute-risk segment-gate reference calibration is incomplete " f"at activation rollout {rollout_id}"
            )
        self._apply_active_gate(rollout_data)
