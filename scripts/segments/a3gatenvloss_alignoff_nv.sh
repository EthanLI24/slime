#!/bin/bash
set -euo pipefail

# A3-gate comparison runner for policy-stability/infix-a3gate.
# Model/data/runtime settings follow a0_nv_alignoff.sh; only the static
# a0-nv gate is replaced by the reference-calibrated A3 gate. Native GRPO,
# weighted-response PG reduction, and alignment-off remain unchanged.
SLIME_ROOT="${SLIME_ROOT:-/root/slime}"
POLICY_STABILITY_ROOT="${POLICY_STABILITY_ROOT:-/mnt/scfd/ethanli/slime-policy-stability}"
SGLANG_ROOT="${SGLANG_ROOT:-/sgl-workspace/sglang}"
MEGATRON_ROOT="${MEGATRON_ROOT:-/root/Megatron-LM}"
MINITE_ROOT="${MINITE_ROOT:-/root/miniTransformer}"

ARGUMENTS_FILE="${SLIME_ROOT}/slime/utils/arguments.py"
OVERLAY_FILE="${POLICY_STABILITY_ROOT}/policy_extension/infix_gp95_loss.py"
if [[ ! -f "${ARGUMENTS_FILE}" ]] || ! grep -q -- "--seg-mode" "${ARGUMENTS_FILE}"; then
  echo "FATAL: this experiment requires feature/nvfp4-segment-gate-v4." >&2
  echo "       SLIME_ROOT=${SLIME_ROOT}" >&2
  exit 1
fi
for required_flag in \
  --custom-loss-function-path \
  --rollout-data-postprocess-path \
    --train-env-vars \
    --seg-enable \
    --seg-mode \
    --seg-config-path \
    --seg-apply-scope \
    --seg-budget-max; do
  if ! grep -q -- "${required_flag}" "${ARGUMENTS_FILE}"; then
    echo "FATAL: Slime is missing required interface ${required_flag}." >&2
    exit 1
  fi
done
if [[ ! -f "${OVERLAY_FILE}" ]]; then
  echo "FATAL: policy-stability overlay not found: ${OVERLAY_FILE}" >&2
  echo "       Set POLICY_STABILITY_ROOT to the mounted repository path." >&2
  exit 1
fi
for source_file in "${SLIME_ROOT}/slime/backends/megatron_utils/model.py" "${SLIME_ROOT}/slime/backends/megatron_utils/loss.py"; do
  if [[ ! -f "${source_file}" ]] || ! grep -q -- "segment_pg_weights" "${source_file}"; then
    echo "FATAL: Slime A3 segment_pg_weights interface missing: ${source_file}" >&2
    exit 1
  fi
done
for callback in a3gate_custom_loss a3gate_rollout_postprocess; do
  if ! grep -q -- "def ${callback}(" "${OVERLAY_FILE}"; then
    echo "FATAL: policy-stability/infix-a3gate callback missing: ${callback}" >&2
    exit 1
  fi
done

# Ray ports, temp dir, GPU set, and SGLang base port.
ray stop --force

set -euo pipefail

# ##############################################################################
# ###                     实验控制区 / EXPERIMENT CONTROL PANEL              ###
# ###   这里是唯一需要改的地方；下面的 *_ARGS 全部由这些开关推导出来。         ###
# ###   每一项都支持环境变量覆盖，例如: GP95_ALIGN_COEF=0.03 ./a0-nv.sh    ###
# ##############################################################################

# --- 1. 精度 --------------------------------------------------------------
#   nvfp4 : TE + --fp4-format e2m1 + --fp4-recipe nvfp4, SGLang 用 modelopt_fp4
#   bf16  : 纯 BF16 baseline, SGLang 不做量化
PRECISION="${PRECISION:-nvfp4}"

# --- 2. TE GroupedLinear 替换 ---------------------------------------------
#   0 = 不替换(用原生 TE GroupedLinear)   1 = 替换为自定义实现
SHOULD_REPLACE_TE_GROUPLINEAR="${SHOULD_REPLACE_TE_GROUPLINEAR:-0}"

# --- 3. QAT 参数组 ---------------------------------------------------------
#   传给 QAT_PARAMS 环境变量的量化参数位宽/组号，替换 TE GroupedLinear 时生效
QAT_PARAMS="${QAT_PARAMS:-8}"

# --- 4. TIS (truncated importance sampling) -------------------------------
#   on / off ；on 时用下面两个 clip 值
TIS="${TIS:-on}"
TIS_CLIP_HIGH="${TIS_CLIP_HIGH:-2.0}"
TIS_CLIP_LOW="${TIS_CLIP_LOW:-0}"

# --- 5. A3 gate + a0-nv PG loss + alignment off ---------------------------
#   保持 a0-nv 的 weighted-response PG loss 和 alignment-off；只替换 gate。
GP95_RECENTER_ENABLE="${GP95_RECENTER_ENABLE:-0}"
GP95_ADV_ENABLE="${GP95_ADV_ENABLE:-0}"
GP95_ADV_QUANTILE="${GP95_ADV_QUANTILE:-0.70}"
GP95_ADV_ALPHA="${GP95_ADV_ALPHA:-0.25}"
GP95_ADV_MIN_SCALE="${GP95_ADV_MIN_SCALE:-0.70}"
GP95_ADV_MAX_SCALE="${GP95_ADV_MAX_SCALE:-1.0}"
GP95_SEQNORM="${GP95_SEQNORM:-0}"
GP95_PGMASK_ENABLE="${GP95_PGMASK_ENABLE:-0}"

GP95_SEG_ENABLE="${GP95_SEG_ENABLE:-0}" # static GP95 gate off
GP95_SEG_GATE_SIZE="${GP95_SEG_GATE_SIZE:-128}"
GP95_SEG_NEG_DELTA="${GP95_SEG_NEG_DELTA:--0.5}"
GP95_SEG_NEG_WEIGHT="${GP95_SEG_NEG_WEIGHT:-0.3}"
GP95_SEG_SEVERE_DELTA="${GP95_SEG_SEVERE_DELTA:--1.5}"
GP95_SEG_SEVERE_WEIGHT="${GP95_SEG_SEVERE_WEIGHT:-0.1}"
GP95_SEG_BAD_DELTA="${GP95_SEG_BAD_DELTA:--6.0}"
GP95_SEG_BAD_FRAC="${GP95_SEG_BAD_FRAC:-0.02}"
GP95_SEG_NEG_ADV_MAX="${GP95_SEG_NEG_ADV_MAX:-0.0}"

A3GATE_PG_REDUCTION="${A3GATE_PG_REDUCTION:-weighted_response}"
SEG_MODE="${SEG_MODE:-calibrate}"
SEG_CONFIG_PATH="${SEG_CONFIG_PATH:-}"
SEG_WINDOW_SIZE="${SEG_WINDOW_SIZE:-128}"
SEG_APPLY_SCOPE="${SEG_APPLY_SCOPE:-q3}"
SEG_REF_START_ROLLOUT="${SEG_REF_START_ROLLOUT:-70}"
SEG_REF_ROUNDS="${SEG_REF_ROUNDS:-30}"
SEG_FPR="${SEG_FPR:-0.05}"
SEG_QUANTILE_DEEP="${SEG_QUANTILE_DEEP:-0.99}"
SEG_QUANTILE_REPAIR="${SEG_QUANTILE_REPAIR:-0.95}"
SEG_QUANTILE_FULL="${SEG_QUANTILE_FULL:-0.999}"
SEG_WEIGHT_MIN="${SEG_WEIGHT_MIN:-0.1}"
SEG_BUDGET_MAX="${SEG_BUDGET_MAX:-0.25}"

GP95_ALIGN_ENABLE="${GP95_ALIGN_ENABLE:-0}" # alignment off
GP95_ALIGN_COEF="${GP95_ALIGN_COEF:-0.03}"
GP95_ALIGN_TARGET="${GP95_ALIGN_TARGET:--0.03}"
GP95_ALIGN_SIZE="${GP95_ALIGN_SIZE:-128}"
GP95_ALIGN_HUBER_BETA="${GP95_ALIGN_HUBER_BETA:-0.022360679775}"

# --- 6. R3 (rollout routing replay) ---------------------------------------
#   Dense Qwen3-4B 没有 MoE routing replay，本实验固定关闭。
R3="${R3:-off}"

# --- 6b. NVFP4 细粒度开关 (仅 PRECISION=nvfp4 时生效) ---------------------
SGLANG_NVFP4_PERTOKEN_SCALE="${SGLANG_NVFP4_PERTOKEN_SCALE:-1}"  # 0=per-tensor 1=per-token

NVTE_NVFP4_DISABLE_RHT="${NVTE_NVFP4_DISABLE_RHT:-0}"                  # 1=关掉 RHT
NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING="${NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING:-0}"
NVTE_NVFP4_DISABLE_2D_QUANTIZATION="${NVTE_NVFP4_DISABLE_2D_QUANTIZATION:-1}"
# DISABLE_BACKWARD_QUANT="${DISABLE_BACKWARD_QUANT:-0}"

EXP_BASE="${EXP_BASE:-S7030_tis_ptk_a3gate_a0nvloss_aloff}"

# ##############################################################################
# ###                          控制区结束 (以下无需改动)                      ###
# ##############################################################################

# ---- 校验 + 推导 -------------------------------------------------------------
case "${PRECISION}" in
  nvfp4|bf16) ;;
  *) echo "FATAL: PRECISION must be 'nvfp4' or 'bf16', got '${PRECISION}'" >&2; exit 1 ;;
esac
for _v in TIS R3; do
  case "${!_v}" in on|off) ;; *) echo "FATAL: ${_v} must be 'on' or 'off', got '${!_v}'" >&2; exit 1 ;; esac
done
if [[ "${TIS}" != "on" ]]; then
  echo "FATAL: the official policy-stability comparison requires TIS=on." >&2
  exit 1
fi
if [[ "${R3}" != "off" ]]; then
  echo "FATAL: dense Qwen3-4B requires R3=off." >&2
  exit 1
fi
if [[ "${SHOULD_REPLACE_TE_GROUPLINEAR}" != "0" ]]; then
  echo "FATAL: a0 alignment requires SHOULD_REPLACE_TE_GROUPLINEAR=0." >&2
  exit 1
fi
if [[ "${A3GATE_PG_REDUCTION}" != "weighted_response" ]]; then
  echo "FATAL: this gate-only ablation requires A3GATE_PG_REDUCTION=weighted_response." >&2
  exit 1
fi
if [[ "${SEG_APPLY_SCOPE}" != "q3" ]]; then
  echo "FATAL: infix-a3gate requires SEG_APPLY_SCOPE=q3." >&2
  exit 1
fi
case "${SEG_MODE}" in
  calibrate|fixed) ;;
  *) echo "FATAL: SEG_MODE must be calibrate or fixed, got '${SEG_MODE}'." >&2; exit 1 ;;
esac
if [[ "${GP95_RECENTER_ENABLE}" != "0" || "${GP95_ADV_ENABLE}" != "0" || \
      "${GP95_SEQNORM}" != "0" || "${GP95_PGMASK_ENABLE}" != "0" || \
      "${GP95_SEG_ENABLE}" != "0" || "${GP95_ALIGN_ENABLE}" != "0" ]]; then
  echo "FATAL: this arm requires recenter/ADV/SeqNorm/PGMask/static-GP95-segment/alignment all disabled." >&2
  exit 1
fi

# 精度 -> HF checkpoint / Megatron 精度参数 / SGLang 量化参数
if [[ "${PRECISION}" == "nvfp4" ]]; then
  HF_CHECKPOINT="${HF_CHECKPOINT:-/mnt/scfd/mingfa/models/hf/Qwen3-4B-Base-MLP-NVFP4}"
  PRECISE_ARGS=(
    --transformer-impl transformer_engine
    --bf16
    --fp4-format e2m1
    --fp4-recipe nvfp4
  )
  SGLANG_QUANT_ARGS=( --sglang-quantization modelopt_fp4 )
else
  HF_CHECKPOINT="${HF_CHECKPOINT:-/mnt/scfd/mingfa/models/hf/Qwen3-4B-Base}"
  PRECISE_ARGS=(
     --transformer-impl transformer_engine
     --bf16
  )
  SGLANG_QUANT_ARGS=()
fi

# TIS
if [[ "${TIS}" == "on" ]]; then
  TIS_ARGS=( --use-tis --tis-clip "${TIS_CLIP_HIGH}" --tis-clip-low "${TIS_CLIP_LOW}" )
else
  TIS_ARGS=()
fi

# R3
if [[ "${R3}" == "on" ]]; then
  R3_ARGS=( --use-rollout-routing-replay )
else
  R3_ARGS=()
fi

ROOT="/mnt/scfd/ethanli/nvfp4_rl/4b_quick_exps"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-${ROOT}/results/${EXP_BASE}/${RUN_ID}}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/${EXP_BASE}}"
TB_DIR="${TB_DIR:-${RUN_DIR}/tb_profile}"
mkdir -p "${LOG_DIR}" "${RUN_DIR}" "${TB_DIR}"
LOG_FILE="${LOG_DIR}/run_${RUN_ID}.log"
JOB_HOME="${JOB_HOME:-${ROOT}/cache/${EXP_BASE}}"
mkdir -p "${JOB_HOME}"/{home,hf,torch,xdg,ray}
# Compilation caches MUST live on local disk. On NFS, concurrent inductor
# compile workers corrupt Triton artifacts -> ptxas emits no cubin ->
# KeyError "Unknown key: 'cubin'" -> job dies.
LOCAL_CACHE="${LOCAL_CACHE:-/data/ethanli/nvfp4_rl/${EXP_BASE}}"
mkdir -p "${LOCAL_CACHE}"/{triton,inductor,tmp}
export HOME="/mnt/scfd/ethanli/cache/4b/home"
export HF_HOME="/mnt/scfd/ethanli/cache/4b/hf"
export TRANSFORMERS_CACHE="/mnt/scfd/ethanli/cache/4b/hf/transformers"
export HF_DATASETS_CACHE="/mnt/scfd/ethanli/cache/4b/hf/datasets"
export TORCH_HOME="/mnt/scfd/ethanli/cache/4b/torch"
export XDG_CACHE_HOME="/mnt/scfd/ethanli/cache/4b/xdg"
export TRITON_CACHE_DIR="${LOCAL_CACHE}/triton"
export TORCHINDUCTOR_CACHE_DIR="${LOCAL_CACHE}/inductor"
export TMPDIR="${LOCAL_CACHE}/tmp"
  exec > >(tee -a "${LOG_FILE}") 2>&1
echo "=== Log started at $(date) ==="
echo "=== Log file: ${LOG_FILE} ==="
echo "=== RUN_DIR: ${RUN_DIR} ==="
echo "=== JOB_HOME: ${JOB_HOME} ==="

cat <<EOF
================= EXPERIMENT CONFIG =================
  EXP_BASE                        : ${EXP_BASE}
  PRECISION                       : ${PRECISION}
  HF_CHECKPOINT                   : ${HF_CHECKPOINT}
  SHOULD_REPLACE_TE_GROUPLINEAR   : ${SHOULD_REPLACE_TE_GROUPLINEAR}
  QAT_PARAMS                      : ${QAT_PARAMS}
  TIS                             : ${TIS} (high=${TIS_CLIP_HIGH} low=${TIS_CLIP_LOW})
  Advantage                       : native GRPO (P70/recenter disabled)
  A3 segment gate                 : mode=${SEG_MODE}, W=${SEG_WINDOW_SIZE}, scope=${SEG_APPLY_SCOPE}, S=${SEG_REF_START_ROLLOUT}+${SEG_REF_ROUNDS}
  A3 calibration                  : fpr=${SEG_FPR}, quantiles=${SEG_QUANTILE_DEEP}/${SEG_QUANTILE_REPAIR}/${SEG_QUANTILE_FULL}
  A3 weight / budget              : min=${SEG_WEIGHT_MIN}, max=${SEG_BUDGET_MAX}
  Alignment                       : ${GP95_ALIGN_ENABLE} (size=${GP95_ALIGN_SIZE}, target=${GP95_ALIGN_TARGET}, beta=${GP95_ALIGN_HUBER_BETA}, coef=${GP95_ALIGN_COEF})
  PG reduction                    : weighted per-response mean (sample-normalized)
  R3                              : ${R3}
  SGLANG_NVFP4_PERTOKEN_SCALE     : ${SGLANG_NVFP4_PERTOKEN_SCALE}
  NVTE_DISABLE_RHT / SR / 2D      : ${NVTE_NVFP4_DISABLE_RHT} / ${NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING} / ${NVTE_NVFP4_DISABLE_2D_QUANTIZATION}
=====================================================
EOF

NNODES=1
ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
    --nnodes) NNODES="$2"; shift 2 ;;
    --rdzv_endpoint) RDZV_ENDPOINT="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

export PYTHONUNBUFFERED=1

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

source "${SLIME_ROOT}/scripts/models/qwen3-4B.sh"

#NODE_IP=$(ifconfig eth0 | grep -oP 'inet \K[0-9.]+')
NODE_IP=$(hostname -I | awk '{print $1}')
echo "NODE_IP detected: ${NODE_IP}"

export LD_LIBRARY_PATH=/usr/local/cuda/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}

ACTOR_NUM_NODES=$NNODES

TP="${TP:-1}"
PP="${PP:-1}"
CP="${CP:-1}"
if (( ${ROLLOUT_BATCH_SIZE:-16} * ${N_SAMPLES_PER_PROMPT:-16} != ${GLOBAL_BATCH_SIZE:-256} )); then
  echo "FATAL: rollout-batch-size * n-samples-per-prompt must equal global-batch-size." >&2
  exit 1
fi
if [[ "${TP}" != "1" || "${CP}" != "1" ]]; then
  echo "FATAL: A3 gate currently requires TP=1 and CP=1, got TP=${TP} CP=${CP}." >&2
  exit 1
fi

EXP_NAME="${EXP_BASE}_N${NNODES}_g8_tp${TP}_pp${PP}_cp${CP}"
WANDB_DIR="${WANDB_DIR:-${ROOT}/exps/wandb/${EXP_NAME}}"
mkdir -p "${WANDB_DIR}"

DEFAULT_CKPT_PATH="${ROOT}/exps/${EXP_NAME}"
LOAD_PATH="${LOAD_PATH:-${DEFAULT_CKPT_PATH}}"
SAVE_PATH="${SAVE_PATH:-${DEFAULT_CKPT_PATH}}"
echo "Checkpoint load path: ${LOAD_PATH}"
echo "Checkpoint save path: ${SAVE_PATH}"
SEG_CONFIG_PATH="${SEG_CONFIG_PATH:-${SAVE_PATH}/segment_gate.json}"
echo "A3 segment policy path: ${SEG_CONFIG_PATH}"
if [[ "${SEG_MODE}" == "fixed" && ! -f "${SEG_CONFIG_PATH}" ]]; then
  echo "FATAL: fixed mode requires an existing SEG_CONFIG_PATH: ${SEG_CONFIG_PATH}" >&2
  exit 1
fi

CKPT_ARGS=(
  --hf-checkpoint "${HF_CHECKPOINT}"
  --ref-load /mnt/scfd/mingfa/models/torch_dist/Qwen3-4B-Base_torch_dist
  --load "${LOAD_PATH}"
  --save "${SAVE_PATH}"
  --save-interval "${SAVE_INTERVAL:-300}"
)

ROLLOUT_ARGS=(
  --prompt-data /mnt/scfd/mingfa/data/rl/json/dapo-math-17k.jsonl
  --input-key prompt
  --label-key label
  --apply-chat-template
  --rollout-shuffle
  --rollout-seed "${ROLLOUT_SEED:-42}"
  --rm-type math
#    --reward-key score
  --num-rollout "${NUM_ROLLOUT:-500}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-16}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-16}"
  --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-16384}"
  --rollout-temperature "${ROLLOUT_TEMPERATURE:-1.0}"
   --global-batch-size "${GLOBAL_BATCH_SIZE:-256}"
  --balance-data

   ${R3_ARGS[@]+"${R3_ARGS[@]}"}
)

# PROFILE_TB_DIR="${PROFILE_TB_DIR:-${RUN_DIR}/tensorboard}"
# PROFILE_RANKS="${PROFILE_RANKS:-0}"
# mkdir -p "${PROFILE_TB_DIR}"
# read -r -a PROFILE_RANKS_ARRAY <<< "${PROFILE_RANKS}"
# PROFILE_ARGS=(
#    --profile
#    --use-pytorch-profiler
#    --profile-step-start "${PROFILE_STEP_START:-1}"
#    --profile-step-end "${PROFILE_STEP_END:-3}"
#    --profile-ranks "${PROFILE_RANKS_ARRAY[@]}"
#    --tensorboard-dir "${PROFILE_TB_DIR}"
# )

EVAL_ARGS=(
  --eval-interval "${EVAL_INTERVAL:-10}"
  --eval-prompt-data aime24_canonical_v1 /mnt/scfd/ethanli/nvfp4_rl/eval_doc/slime_online_eval/data/aime-2024/aime-2024-canonical-v1.jsonl
  --eval-temperature 0.7
  --eval-top-p 1.0
  --eval-max-response-len 16384
  --log-passrate
  --eval-input-key prompt
  --eval-label-key label
  --n-samples-per-eval-prompt 4
   # --skip-eval-before-train
)

PERF_ARGS=(
  --tensor-model-parallel-size "${TP}"
  --sequence-parallel
  --pipeline-model-parallel-size "${PP}"
  --context-parallel-size "${CP}"

  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1

  --use-dynamic-batch-size
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-16384}"
)

GRPO_ARGS=(
  --advantage-estimator grpo

  --use-kl-loss
  --kl-loss-coef 0.00
  --kl-loss-type low_var_kl
  --entropy-coef 0.00

  --eps-clip 0.2
  --eps-clip-high 0.28

  ${TIS_ARGS[@]+"${TIS_ARGS[@]}"}
)

# Deliberately no --calculate-per-token-loss: a3gate_custom_loss computes a
# weighted token mean per response and Slime must normalize it by samples.
UPDATE_ARGS=(
  --num-steps-per-rollout 1
  --update-weights-interval 1
)

SEG_ARGS=(
  --seg-enable
  --seg-mode "${SEG_MODE}"
  --seg-config-path "${SEG_CONFIG_PATH}"
  --seg-apply-scope "${SEG_APPLY_SCOPE}"
)
if [[ "${SEG_MODE}" == "calibrate" ]]; then
  SEG_ARGS+=(
    --seg-window-size "${SEG_WINDOW_SIZE}"
    --seg-ref-start-rollout "${SEG_REF_START_ROLLOUT}"
    --seg-ref-rounds "${SEG_REF_ROUNDS}"
    --seg-fpr "${SEG_FPR}"
    --seg-quantile-deep "${SEG_QUANTILE_DEEP}"
    --seg-quantile-repair "${SEG_QUANTILE_REPAIR}"
    --seg-quantile-full "${SEG_QUANTILE_FULL}"
    --seg-weight-min "${SEG_WEIGHT_MIN}"
    --seg-budget-max "${SEG_BUDGET_MAX}"
  )
fi

LOSS_ARGS=(
  --loss-type custom_loss
  --custom-loss-function-path infix_gp95_loss.a3gate_custom_loss
  --rollout-data-postprocess-path infix_gp95_loss.a3gate_rollout_postprocess
)

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98

  --use-distributed-optimizer
  --optimizer-cpu-offload
  --overlap-cpu-optimizer-d2h-h2d
  --use-precision-aware-optimizer
   # --no-load-optim
)

WANDB_ARGS=(
  --use-wandb
  --wandb-project nvfp4_rl_dense4b_exps
  --wandb-group "${EXP_BASE}"
  --wandb-mode online
  --wandb-dir "${WANDB_DIR}"
)
export WANDB_BASE_URL=https://api.wandb.ai
export WANDB_ENTITY=ethanli-ustc
export WANDB_RUN_ID="${WANDB_RUN_ID:-4bA3gateA0nvlossAlignoff}"
# export WANDB_RESUME=must
WANDB_API_KEY=$(awk '/machine api.wandb.ai/{f=1} f&&/password/{print $2;exit}' /mnt/scfd/ethanli/.netrc)

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine 1
  --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC:-0.7}"

  --sglang-moe-runner-backend flashinfer_trtllm
  ${SGLANG_QUANT_ARGS[@]+"${SGLANG_QUANT_ARGS[@]}"}

  --sglang-cuda-graph-bs 1 2 4 8 $(seq 16 8 96)
  --enable-piecewise-cuda-graph
  --use-slime-router
  --log-probs-chunk-size 2048
   # --sglang-context-length "${SGLANG_CONTEXT_LENGTH:-16384}"
)

MISC_ARGS=(
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)

POLICY_PYTHONPATH="${POLICY_STABILITY_ROOT}/policy_extension:${MINITE_ROOT}:${MEGATRON_ROOT}:${SLIME_ROOT}:${SGLANG_ROOT}/python"

# Keep the JSON input form close to a0.sh so the complete job configuration is
# visible before submission. GP95 values remain explicit in both JSON objects,
# while --train-env-vars is the authoritative input for Megatron actors.
TRAIN_ENV_VARS="{
  \"PYTHONPATH\": \"${POLICY_PYTHONPATH}:${PYTHONPATH:-}\",
  \"SHOULD_REPLACE_TE_GROUPLINEAR\": \"${SHOULD_REPLACE_TE_GROUPLINEAR}\",
  \"QAT_PARAMS\": \"${QAT_PARAMS}\",
  \"A3GATE_PG_REDUCTION\": \"${A3GATE_PG_REDUCTION}\",
  \"SGLANG_NVFP4_PERTOKEN_SCALE\": \"${SGLANG_NVFP4_PERTOKEN_SCALE}\",
  \"NVTE_NVFP4_DISABLE_RHT\": \"${NVTE_NVFP4_DISABLE_RHT}\",
  \"NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING\": \"${NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING}\",
  \"NVTE_NVFP4_DISABLE_2D_QUANTIZATION\": \"${NVTE_NVFP4_DISABLE_2D_QUANTIZATION}\",
  \"GP95_RECENTER_ENABLE\": \"${GP95_RECENTER_ENABLE}\",
  \"GP95_ADV_ENABLE\": \"${GP95_ADV_ENABLE}\",
  \"GP95_ADV_QUANTILE\": \"${GP95_ADV_QUANTILE}\",
  \"GP95_ADV_ALPHA\": \"${GP95_ADV_ALPHA}\",
  \"GP95_ADV_MIN_SCALE\": \"${GP95_ADV_MIN_SCALE}\",
  \"GP95_ADV_MAX_SCALE\": \"${GP95_ADV_MAX_SCALE}\",
  \"GP95_SEQNORM\": \"${GP95_SEQNORM}\",
  \"GP95_PGMASK_ENABLE\": \"${GP95_PGMASK_ENABLE}\",
  \"GP95_SEG_ENABLE\": \"${GP95_SEG_ENABLE}\",
  \"GP95_SEG_GATE_SIZE\": \"${GP95_SEG_GATE_SIZE}\",
  \"GP95_SEG_NEG_DELTA\": \"${GP95_SEG_NEG_DELTA}\",
  \"GP95_SEG_NEG_WEIGHT\": \"${GP95_SEG_NEG_WEIGHT}\",
  \"GP95_SEG_SEVERE_DELTA\": \"${GP95_SEG_SEVERE_DELTA}\",
  \"GP95_SEG_SEVERE_WEIGHT\": \"${GP95_SEG_SEVERE_WEIGHT}\",
  \"GP95_SEG_BAD_DELTA\": \"${GP95_SEG_BAD_DELTA}\",
  \"GP95_SEG_BAD_FRAC\": \"${GP95_SEG_BAD_FRAC}\",
  \"GP95_SEG_NEG_ADV_MAX\": \"${GP95_SEG_NEG_ADV_MAX}\",
  \"GP95_ALIGN_ENABLE\": \"${GP95_ALIGN_ENABLE}\",
  \"GP95_ALIGN_COEF\": \"${GP95_ALIGN_COEF}\",
  \"GP95_ALIGN_TARGET\": \"${GP95_ALIGN_TARGET}\",
  \"GP95_ALIGN_SIZE\": \"${GP95_ALIGN_SIZE}\",
  \"GP95_ALIGN_HUBER_BETA\": \"${GP95_ALIGN_HUBER_BETA}\"
}"

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${POLICY_PYTHONPATH}:${PYTHONPATH:-}\",
    \"SGLANG_NVFP4_PERTOKEN_SCALE\": \"${SGLANG_NVFP4_PERTOKEN_SCALE}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"NVTE_NVFP4_DISABLE_RHT\": \"${NVTE_NVFP4_DISABLE_RHT}\",
    \"NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING\": \"${NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING}\",
    \"NVTE_NVFP4_DISABLE_2D_QUANTIZATION\": \"${NVTE_NVFP4_DISABLE_2D_QUANTIZATION}\",
    \"HOME\": \"${HOME}\",
    \"HF_HOME\": \"${HF_HOME}\",
    \"TRANSFORMERS_CACHE\": \"${TRANSFORMERS_CACHE}\",
    \"HF_DATASETS_CACHE\": \"${HF_DATASETS_CACHE}\",
    \"TORCH_HOME\": \"${TORCH_HOME}\",
    \"TRITON_CACHE_DIR\": \"${TRITON_CACHE_DIR}\",
    \"TORCHINDUCTOR_CACHE_DIR\": \"${TORCHINDUCTOR_CACHE_DIR}\",
    \"XDG_CACHE_HOME\": \"${XDG_CACHE_HOME}\",
    \"TMPDIR\": \"${TMPDIR}\",
    \"http_proxy\": \"\",
    \"https_proxy\": \"\",
    \"HTTP_PROXY\": \"\",
    \"HTTPS_PROXY\": \"\",
    \"WANDB_API_KEY\": \"${WANDB_API_KEY}\",
    \"QAT_PARAMS\": \"${QAT_PARAMS}\",
    \"A3GATE_PG_REDUCTION\": \"${A3GATE_PG_REDUCTION}\",
    \"SHOULD_REPLACE_TE_GROUPLINEAR\": \"${SHOULD_REPLACE_TE_GROUPLINEAR}\",
    \"GP95_RECENTER_ENABLE\": \"${GP95_RECENTER_ENABLE}\",
    \"GP95_ADV_ENABLE\": \"${GP95_ADV_ENABLE}\",
    \"GP95_ADV_QUANTILE\": \"${GP95_ADV_QUANTILE}\",
    \"GP95_ADV_ALPHA\": \"${GP95_ADV_ALPHA}\",
    \"GP95_ADV_MIN_SCALE\": \"${GP95_ADV_MIN_SCALE}\",
    \"GP95_ADV_MAX_SCALE\": \"${GP95_ADV_MAX_SCALE}\",
    \"GP95_SEQNORM\": \"${GP95_SEQNORM}\",
    \"GP95_PGMASK_ENABLE\": \"${GP95_PGMASK_ENABLE}\",
    \"GP95_SEG_ENABLE\": \"${GP95_SEG_ENABLE}\",
    \"GP95_SEG_GATE_SIZE\": \"${GP95_SEG_GATE_SIZE}\",
    \"GP95_SEG_NEG_DELTA\": \"${GP95_SEG_NEG_DELTA}\",
    \"GP95_SEG_NEG_WEIGHT\": \"${GP95_SEG_NEG_WEIGHT}\",
    \"GP95_SEG_SEVERE_DELTA\": \"${GP95_SEG_SEVERE_DELTA}\",
    \"GP95_SEG_SEVERE_WEIGHT\": \"${GP95_SEG_SEVERE_WEIGHT}\",
    \"GP95_SEG_BAD_DELTA\": \"${GP95_SEG_BAD_DELTA}\",
    \"GP95_SEG_BAD_FRAC\": \"${GP95_SEG_BAD_FRAC}\",
    \"GP95_SEG_NEG_ADV_MAX\": \"${GP95_SEG_NEG_ADV_MAX}\",
    \"GP95_ALIGN_ENABLE\": \"${GP95_ALIGN_ENABLE}\",
    \"GP95_ALIGN_COEF\": \"${GP95_ALIGN_COEF}\",
    \"GP95_ALIGN_TARGET\": \"${GP95_ALIGN_TARGET}\",
    \"GP95_ALIGN_SIZE\": \"${GP95_ALIGN_SIZE}\",
    \"GP95_ALIGN_HUBER_BETA\": \"${GP95_ALIGN_HUBER_BETA}\"
  }
}"

cat <<EOF
================= A3-GATE / A0-NV-LOSS COMPARISON =============
  EXP_BASE / RUN_ID              : ${EXP_BASE} / ${RUN_ID}
  Slime / overlay                : ${SLIME_ROOT} / ${OVERLAY_FILE}
  Model / precision              : Qwen3-4B dense / ${PRECISION}
  GroupedLinear replacement / R3 : ${SHOULD_REPLACE_TE_GROUPLINEAR} / ${R3}
  Batch invariant                : ${ROLLOUT_BATCH_SIZE:-16} x ${N_SAMPLES_PER_PROMPT:-16} = ${GLOBAL_BATCH_SIZE:-256}
  Advantage                      : native GRPO (P70/recenter disabled)
  A3 segment gate                : ${SEG_MODE} (W=${SEG_WINDOW_SIZE}, scope=${SEG_APPLY_SCOPE}, config=${SEG_CONFIG_PATH})
  A3 S / quantiles / budget      : ${SEG_REF_START_ROLLOUT}+${SEG_REF_ROUNDS} / ${SEG_QUANTILE_DEEP},${SEG_QUANTILE_REPAIR},${SEG_QUANTILE_FULL} / ${SEG_BUDGET_MAX}
  Alignment                      : ${GP95_ALIGN_ENABLE} (size=${GP95_ALIGN_SIZE}, coef=${GP95_ALIGN_COEF})
  TIS                            : ${TIS} [${TIS_CLIP_LOW}, ${TIS_CLIP_HIGH}]
  PG reduction                   : weighted per-response mean (sample-normalized)
  Checkpoint load / save         : ${LOAD_PATH} / ${SAVE_PATH}
===============================================================
EOF

RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8672}"
RAY_GCS_PORT="${RAY_GCS_PORT:-6672}"
RAY_TEMP_DIR="${RAY_TEMP_DIR:-/tmp/a0-nv}"
RAY_AGENT_PORT="${RAY_AGENT_PORT:-56612}"
RAY_RUNTIME_ENV_AGENT_PORT="${RAY_RUNTIME_ENV_AGENT_PORT:-46723}"
RAY_DASHBOARD_AGENT_GRPC_PORT="${RAY_DASHBOARD_AGENT_GRPC_PORT:-46724}"
export RAY_USAGE_STATS_ENABLED=0

ray start --head \
  --node-ip-address "${NODE_IP}" \
  --port "${RAY_GCS_PORT}" \
  --num-gpus 8 \
  --disable-usage-stats \
  --dashboard-host=0.0.0.0 \
    --dashboard-port="${RAY_DASHBOARD_PORT}" \
    --dashboard-agent-listen-port="${RAY_AGENT_PORT}" \
    --dashboard-agent-grpc-port="${RAY_DASHBOARD_AGENT_GRPC_PORT}" \
    --temp-dir="${RAY_TEMP_DIR}"

ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 "${SLIME_ROOT}/train.py" \
   --actor-num-nodes "${ACTOR_NUM_NODES}" \
   --actor-num-gpus-per-node 8 \
   --colocate \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${EVAL_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${UPDATE_ARGS[@]}" \
   "${SEG_ARGS[@]}" \
   "${LOSS_ARGS[@]}" \
   --train-env-vars "${TRAIN_ENV_VARS}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "${DEBUG_ARGS[@]}" \
   "${PRECISE_ARGS[@]}" \
   ${ARGS[@]+"${ARGS[@]}"}
