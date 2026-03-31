#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
IMAGINAIRE_ROOT="${IMAGINAIRE_ROOT:-/root/workspace/imaginaire4}"
SIMPLERENV_ROOT="${SIMPLERENV_ROOT:-${SCRIPT_DIR}}"

usage() {
    cat <<'EOF'
Usage:
  ./run_eval.sh (server|client) --model (bridge|libero) [--env (ms2|ms3)]

Examples:
  ./run_eval.sh server --model bridge
  ./run_eval.sh client --model bridge                   # MS2 / SimplerEnv (default)
  ./run_eval.sh client --model bridge --env ms3         # ManiSkill3
  LIBERO_MODEL_NAME=... LIBERO_ITER=iter_000008000 ./run_eval.sh server --model libero

Options:
  --model   Model preset: bridge, libero
  --env     Client environment backend: ms2 (SimplerEnv, default), ms3 (ManiSkill3)

Model preset resolution order:
  1. Explicit env vars: CHECKPOINT_DIR / EXPERIMENT_NAME / MODEL_NAME / ITER / BUCKET_PREFIX
  2. Selected preset env vars:
     bridge: BRIDGE_BUCKET_PREFIX / BRIDGE_MODEL_NAME / BRIDGE_ITER
     libero: LIBERO_BUCKET_PREFIX / LIBERO_MODEL_NAME / LIBERO_ITER
  3. Built-in bridge defaults

Common env vars:
  IMAGINAIRE_ROOT, SIMPLERENV_ROOT, PORT, HOST, SERVER_IP, SERVER_PORT,
  LOCAL_CACHE_DIR, IMAGINAIRE_CACHE_DIR, VAE_LOCAL_PATH, GUIDANCE, SHIFT,
  SEED, MAX_WAIT_SEC, POLL_INTERVAL, NUM_STEPS, NUM_EPISODES, TASKS, OUTPUT_DIR
EOF
}

MODE="${1:-}"
if [ -z "${MODE}" ]; then
    usage
    exit 1
fi
shift

case "${MODE}" in
    server|client)
        ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        echo "ERROR: first argument must be 'server' or 'client'" >&2
        usage
        exit 1
        ;;
esac

MODEL_PRESET=""
ENV_BACKEND="${ENV_BACKEND:-ms2}"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --model)
            MODEL_PRESET="${2:-}"
            shift 2
            ;;
        --env)
            ENV_BACKEND="${2:-}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if [ -z "${MODEL_PRESET}" ]; then
    echo "ERROR: --model is required" >&2
    usage
    exit 1
fi

case "${MODEL_PRESET}" in
    bridge|libero)
        ;;
    *)
        echo "ERROR: --model must be 'bridge' or 'libero'" >&2
        usage
        exit 1
        ;;
esac

case "${ENV_BACKEND}" in
    ms2|ms3)
        ;;
    *)
        echo "ERROR: --env must be 'ms2' or 'ms3'" >&2
        usage
        exit 1
        ;;
esac

apply_model_preset() {
    case "${MODEL_PRESET}" in
        bridge)
            : "${BUCKET_PREFIX:=${BRIDGE_BUCKET_PREFIX:-s3://nv-00-10206-checkpoint-experiments/cosmos_uva_simpler/bridge_orig_lerobot}}"
            : "${MODEL_NAME:=${BRIDGE_MODEL_NAME:-2026-03-10_02-25-01_bridge_orig_lerobot_clean_8b_from_exp001_003_chunk16_oob0_policy}}"
            : "${ITER:=${BRIDGE_ITER:-iter_000008000}}"
            ;;
        libero)
            : "${BUCKET_PREFIX:=${LIBERO_BUCKET_PREFIX:-s3://nv-00-10206-checkpoint-experiments/cosmos3_uva_libero/uva_libero}}"
            : "${MODEL_NAME:=${LIBERO_MODEL_NAME:-libero_exp_policy_ablation_baseline_policy}}"
            : "${ITER:=${LIBERO_ITER:-iter_000020000}}"
            ;;
    esac
}

resolve_model_config() {
    MODEL_NAME="${MODEL_NAME:-}"
    ITER="${ITER:-}"
    CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
    EXPERIMENT_NAME="${EXPERIMENT_NAME:-}"
    BUCKET_PREFIX="${BUCKET_PREFIX:-}"

    if [ -z "${CHECKPOINT_DIR}" ] || [ -z "${EXPERIMENT_NAME}" ]; then
        apply_model_preset
    fi

    if [ -z "${EXPERIMENT_NAME}" ] && [ -n "${MODEL_NAME}" ]; then
        EXPERIMENT_NAME=$(echo "${MODEL_NAME}" | sed 's/^[0-9]\{4\}-[0-9]\{2\}-[0-9]\{2\}_[0-9]\{2\}-[0-9]\{2\}-[0-9]\{2\}_//')
    fi
    EXPERIMENT_NAME="${EXPERIMENT_NAME:?ERROR: EXPERIMENT_NAME is required (or set MODEL_NAME)}"

    if [ -z "${CHECKPOINT_DIR}" ] && [ -n "${MODEL_NAME}" ] && [ -n "${ITER}" ]; then
        BUCKET_PREFIX="${BUCKET_PREFIX:?ERROR: BUCKET_PREFIX is required when deriving CHECKPOINT_DIR}"
        CHECKPOINT_DIR="${BUCKET_PREFIX}/${MODEL_NAME}/checkpoints/${ITER}/"
    fi
    CHECKPOINT_DIR="${CHECKPOINT_DIR:?ERROR: CHECKPOINT_DIR is required (set directly or via MODEL_NAME + ITER)}"
}

resolve_hydra_config() {
    _RESOLVE_SCRIPT="${SIMPLERENV_ROOT}/resolve_experiment_config.py"
    if [ -f "${_RESOLVE_SCRIPT}" ]; then
        echo "Resolving config for '${EXPERIMENT_NAME}' via Hydra..."
        if _RESOLVED=$(cd "${IMAGINAIRE_ROOT}" && \
            PYTHONPATH="${IMAGINAIRE_ROOT}" python "${_RESOLVE_SCRIPT}" --shell "${EXPERIMENT_NAME}" 2>/dev/null) \
            && [ -n "${_RESOLVED}" ]; then
            while IFS= read -r line; do
                _KEY=$(echo "${line}" | cut -d= -f1)
                _VAL=$(echo "${line}" | cut -d'"' -f2)
                if [ -z "$(eval echo "\${${_KEY}:-}")" ]; then
                    eval "export ${_KEY}=\"${_VAL}\""
                    echo "  ${_KEY}=${_VAL} (from Hydra)"
                fi
            done <<< "${_RESOLVED}"
        else
            echo "  Hydra ConfigStore lookup missed; using defaults"
        fi
    fi
}

resolve_runtime_defaults() {
    LOCAL_CACHE_DIR="${LOCAL_CACHE_DIR:-${HOME}/models/}"
    IMAGINAIRE_CACHE_DIR="${IMAGINAIRE_CACHE_DIR:-${LOCAL_CACHE_DIR}}"
    VAE_LOCAL_PATH="${VAE_LOCAL_PATH:-${LOCAL_CACHE_DIR%/}/tokenizers/Wan2.2_VAE.pth}"
    HOST="${HOST:-0.0.0.0}"
    _DEFAULT_PORT="${PORT:-8000}"

    if [ -n "${SLURM_JOB_ID:-}" ]; then
        _PORT_OFFSET=$(( SLURM_JOB_ID % 200 ))
    else
        _PORT_OFFSET=0
    fi
    PORT=$(( _DEFAULT_PORT + _PORT_OFFSET ))

    SERVER_IP="${SERVER_IP:-127.0.0.1}"
    SERVER_PORT="${SERVER_PORT:-${PORT}}"
    GUIDANCE="${GUIDANCE:-5.0}"
    SHIFT="${SHIFT:-5.0}"
    SEED="${SEED:-42}"
    USE_BATCHED_CFG="${USE_BATCHED_CFG:-1}"
    SAVE_SERVER_DUMP="${SAVE_SERVER_DUMP:-1}"
    MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-1}"
    MAX_BATCH_WAIT_MS="${MAX_BATCH_WAIT_MS:-100}"
    SERVER_DUMP_DIR="${SERVER_DUMP_DIR:-}"
    DUMP_EVERY="${DUMP_EVERY:-1}"
    MAX_WAIT_SEC="${MAX_WAIT_SEC:-7200}"
    POLL_INTERVAL="${POLL_INTERVAL:-5}"
    TORCH_DIST_PORT="${TORCH_DIST_PORT:-$((42000 + PORT))}"
    ACTION_TYPE="${ACTION_TYPE:-absolute}"
    ACTION_NORMALIZATION="${ACTION_NORMALIZATION:-quantile}"
    ACTION_NORMALIZATION_ONLY_XYZ="${ACTION_NORMALIZATION_ONLY_XYZ:-False}"
    NUM_STEPS="${NUM_STEPS:-16}"
    IMAGE_SIZE="${IMAGE_SIZE:-256}"
    DOMAIN_NAME="${DOMAIN_NAME:-bridge_orig_lerobot}"
    NUM_EPISODES="${NUM_EPISODES:-24}"
    ACTION_START="${ACTION_START:-0}"
    ACTION_END="${ACTION_END:-}"
    DEBUG="${DEBUG:-}"
    TASKS="${TASKS:-}"
    SAVE_SERVER_DUMP_VIDEO="${SAVE_SERVER_DUMP_VIDEO:-1}"
    SAVE_EPISODE_VIDEO="${SAVE_EPISODE_VIDEO:-1}"
    SAVE_ROLLOUT_GIF="${SAVE_ROLLOUT_GIF:-1}"

    mkdir -p "${LOCAL_CACHE_DIR}"
    mkdir -p "${IMAGINAIRE_CACHE_DIR}"
}

ensure_vae_cached() {
    if [ ! -f "${VAE_LOCAL_PATH}" ]; then
        _VAE_CACHE_DIR="$(dirname "${VAE_LOCAL_PATH}")"
        echo "============================================================"
        echo "VAE not found at ${VAE_LOCAL_PATH}"
        echo "   Downloading from S3 to ${_VAE_CACHE_DIR} ..."
        echo "============================================================"
        _RESOLVED_VAE=$(cd "${IMAGINAIRE_ROOT}" && \
            PYTHONPATH="${IMAGINAIRE_ROOT}" python \
            "${IMAGINAIRE_ROOT}/projects/cosmos3/uva/evaluation/ensure_vae_cached.py" \
            "${_VAE_CACHE_DIR}" | tail -n1)
        if [ -z "${_RESOLVED_VAE}" ] || [ ! -f "${_RESOLVED_VAE}" ]; then
            echo "ERROR: Failed to download VAE. Aborting."
            exit 1
        fi
        VAE_LOCAL_PATH="${_RESOLVED_VAE}"
        echo "VAE ready: ${VAE_LOCAL_PATH}"
    fi
}

wait_for_service() {
    HEALTH_URL="http://${SERVER_IP}:${SERVER_PORT}/info"

    echo "============================================================"
    echo "Waiting for UVA service at ${HEALTH_URL}"
    echo "  expected run_name contains: ${EXPERIMENT_NAME}"
    echo "  max_wait: ${MAX_WAIT_SEC}s"
    echo "============================================================"

    elapsed=0
    while [ "${elapsed}" -lt "${MAX_WAIT_SEC}" ]; do
        _INFO_JSON=$(curl -sf --max-time 3 "${HEALTH_URL}" 2>/dev/null) || _INFO_JSON=""
        if [ -n "${_INFO_JSON}" ]; then
            _SERVER_RUN_NAME=$(echo "${_INFO_JSON}" | python3 -c "import sys,json; print(json.load(sys.stdin).get('run_name',''))" 2>/dev/null || echo "")
            if echo "${_SERVER_RUN_NAME}" | grep -qF "${EXPERIMENT_NAME}"; then
                echo "Server is ready: run_name=${_SERVER_RUN_NAME} (waited ~${elapsed}s)"
                return 0
            fi
            echo "ERROR: Wrong server on port ${SERVER_PORT}: run_name=${_SERVER_RUN_NAME} (want ${EXPERIMENT_NAME})"
            exit 1
        fi
        sleep "${POLL_INTERVAL}"
        elapsed=$((elapsed + POLL_INTERVAL))
        printf "\r\033[K   ... waited %ds / %ds" "${elapsed}" "${MAX_WAIT_SEC}"
    done
    echo ""
    echo "ERROR: Server not reachable within ${MAX_WAIT_SEC}s"
    exit 1
}

run_service() {
    export TORCH_DIST_PORT
    export IMAGINAIRE_CACHE_DIR
    export PYTHONPATH="${IMAGINAIRE_ROOT}"

    SERVER_CMD=(
        python
        "${IMAGINAIRE_ROOT}/projects/cosmos3/uva/evaluation/http_inference_server_action.py"
        --experiment_name "${EXPERIMENT_NAME}"
        --checkpoint_dir "${CHECKPOINT_DIR}"
        --local_cache_dir "${LOCAL_CACHE_DIR}"
        --host "${HOST}"
        --port "${PORT}"
        --guidance "${GUIDANCE}"
        --seed "${SEED}"
        --shift "${SHIFT}"
        --vae_local_path "${VAE_LOCAL_PATH}"
        --max_batch_size "${MAX_BATCH_SIZE}"
        --max_batch_wait_ms "${MAX_BATCH_WAIT_MS}"
    )

    if [ "${SAVE_SERVER_DUMP}" = "1" ]; then
        : "${SERVER_DUMP_DIR:=${HOME}/output/uva_policy_rollouts}"
        SERVER_CMD+=(--dump_dir "${SERVER_DUMP_DIR}" --dump_every "${DUMP_EVERY}")
    fi

    if [ "${USE_BATCHED_CFG}" = "1" ]; then
        SERVER_CMD+=(--use_batched_cfg)
    fi

    echo "============================================================"
    echo "Starting UVA model service"
    echo "  model preset:       ${MODEL_PRESET}"
    echo "  experiment:         ${EXPERIMENT_NAME}"
    echo "  checkpoint:         ${CHECKPOINT_DIR}"
    echo "  host:port:          ${HOST}:${PORT}"
    echo "  guidance:           ${GUIDANCE}"
    echo "  shift:              ${SHIFT}"
    echo "  local_cache_dir:    ${LOCAL_CACHE_DIR}"
    echo "  imaginaire_cache:   ${IMAGINAIRE_CACHE_DIR}"
    echo "  vae_local_path:     ${VAE_LOCAL_PATH}"
    echo "  torch_dist_port:    ${TORCH_DIST_PORT}"
    echo "============================================================"

    cd "${IMAGINAIRE_ROOT}"
    exec "${SERVER_CMD[@]}"
}

run_client() {
    SIMPLERENV_VENV="${SIMPLERENV_VENV:-$SIMPLERENV_ROOT/.venv}"
    echo $SIMPLERENV_VENV
    if [ -n "${SIMPLERENV_VENV}" ] && [ -f "${SIMPLERENV_VENV}/bin/activate" ]; then
        source "${SIMPLERENV_VENV}/bin/activate"
        echo "Activated SimplerEnv venv: $(python --version) @ ${SIMPLERENV_VENV}"
    fi

    CLIENT_PY="${SIMPLERENV_ROOT}/client.py"

    if [ -z "${OUTPUT_DIR:-}" ]; then
        if [ -n "${MODEL_NAME:-}" ] && [ -n "${ITER:-}" ]; then
            OUTPUT_DIR="${HOME}/output/${MODEL_NAME}_${ITER}"
        else
            OUTPUT_DIR="./results"
        fi
    fi
    mkdir -p "${OUTPUT_DIR}"

    if [ -z "${ACTION_STATS:-}" ]; then
        _META="${SIMPLERENV_ROOT}/meta"
        if [ "${ACTION_TYPE}" = "relative" ]; then
            if [ "${ACTION_NORMALIZATION_ONLY_XYZ}" = "True" ]; then
                ACTION_STATS="${_META}/action_stats_step_relative_rot6d_only_xyz.json"
            else
                ACTION_STATS="${_META}/action_stats_step_relative_rpy.json"
            fi
        elif [ "${ACTION_TYPE}" = "raw" ]; then
            ACTION_STATS="${_META}/action_stats_raw_action.json"
        else
            if [ "${ACTION_NORMALIZATION_ONLY_XYZ}" = "True" ]; then
                ACTION_STATS="${_META}/action_stats_absolute_rot6d_only_xyz.json"
            else
                ACTION_STATS="${_META}/action_stats_absolute_rot6d.json"
            fi
        fi
    fi

    if [ -n "${TASKS}" ]; then
        _TASKS_NORMALIZED="${TASKS//,/ }"
        read -r -a ALL_TASKS <<< "${_TASKS_NORMALIZED}"
    else
        ALL_TASKS=(
            widowx_spoon_on_towel
            widowx_carrot_on_plate
            widowx_stack_cube
            widowx_put_eggplant_in_basket
        )
    fi

    echo "============================================================"
    echo "Starting SimplerEnv client"
    echo "  model preset:       ${MODEL_PRESET}"
    echo "  server:             ${SERVER_IP}:${SERVER_PORT}"
    echo "  output_dir:         ${OUTPUT_DIR}"
    echo "  action_type:        ${ACTION_TYPE}"
    echo "  action_stats:       ${ACTION_STATS}"
    echo "  action_norm:        ${ACTION_NORMALIZATION}"
    echo "  only_xyz:           ${ACTION_NORMALIZATION_ONLY_XYZ}"
    echo "  num_steps:          ${NUM_STEPS}"
    echo "  num_episodes:       ${NUM_EPISODES}"
    echo "  simplerenv_root:    ${SIMPLERENV_ROOT}"
    echo "  tasks:              ${ALL_TASKS[*]}"
    echo "============================================================"

    cd "${SIMPLERENV_ROOT}"

    for task in "${ALL_TASKS[@]}"; do
        echo "============================================================"
        echo "Starting task: ${task}"
        echo "============================================================"

        CLIENT_CMD=(
            python
            "${CLIENT_PY}"
            --task "${task}"
            --server_ip "${SERVER_IP}"
            --server_port "${SERVER_PORT}"
            --domain_name "${DOMAIN_NAME}"
            --image_size "${IMAGE_SIZE}"
            --num_steps "${NUM_STEPS}"
            --num_episodes "${NUM_EPISODES}"
            --output_dir "${OUTPUT_DIR}"
            --action_type "${ACTION_TYPE}"
            --action_start "${ACTION_START}"
        )

        if [ -n "${ACTION_END}" ]; then
            CLIENT_CMD+=(--action_end "${ACTION_END}")
        fi
        if [ -n "${DEBUG}" ]; then
            CLIENT_CMD+=(--debug)
        fi
        if [ "${SAVE_SERVER_DUMP_VIDEO}" = "1" ]; then
            CLIENT_CMD+=(--save_rollout_video)
        fi
        if [ "${SAVE_SERVER_DUMP}" != "1" ]; then
            CLIENT_CMD+=(--no_server_dump)
        fi
        if [ "${SAVE_EPISODE_VIDEO}" != "1" ]; then
            CLIENT_CMD+=(--no_episode_video)
        fi
        if [ "${SAVE_ROLLOUT_GIF}" != "1" ]; then
            CLIENT_CMD+=(--no_rollout_gif)
        fi
        if [ -n "${ACTION_STATS}" ] && [ "${ACTION_NORMALIZATION}" != "none" ]; then
            CLIENT_CMD+=(--action_stats "${ACTION_STATS}" --action_normalization "${ACTION_NORMALIZATION}")
        fi
        if [ -n "${EXPERIMENT_NAME:-}" ]; then
            CLIENT_CMD+=(--expected_run_name "${EXPERIMENT_NAME}")
        fi

        "${CLIENT_CMD[@]}"

        echo ""
        echo "Finished task: ${task}"
        echo ""
    done

    echo "============================================================"
    echo "All ${#ALL_TASKS[@]} tasks completed!"
    echo "============================================================"
}

# ---- ManiSkill3 task name mapping ----
_MS3_BRIDGE_TASKS=(
    PutSpoonOnTableClothInScene-v1
    PutCarrotOnPlateInScene-v1
    StackGreenCubeOnYellowCubeBakedTexInScene-v1
    PutEggplantInBasketScene-v1
)

run_client_ms3() {
    # MS3_VENV="${MS3_VENV:-${SIMPLERENV_ROOT}/.venv}"
    # if [ -n "${MS3_VENV}" ] && [ -f "${MS3_VENV}/bin/activate" ]; then
    #     source "${MS3_VENV}/bin/activate"
    #     echo "Activated MS3 venv: $(python --version) @ ${MS3_VENV}"
    # fi

    CLIENT_PY="${SIMPLERENV_ROOT}/client_ms3.py"

    if [ -z "${OUTPUT_DIR:-}" ]; then
        if [ -n "${MODEL_NAME:-}" ] && [ -n "${ITER:-}" ]; then
            OUTPUT_DIR="${HOME}/output/${MODEL_NAME}_${ITER}_ms3"
        else
            OUTPUT_DIR="./results_ms3"
        fi
    fi
    mkdir -p "${OUTPUT_DIR}"

    if [ -z "${ACTION_STATS:-}" ]; then
        _META="${SIMPLERENV_ROOT}/meta"
        if [ "${ACTION_TYPE}" = "relative" ]; then
            if [ "${ACTION_NORMALIZATION_ONLY_XYZ}" = "True" ]; then
                ACTION_STATS="${_META}/action_stats_step_relative_rot6d_only_xyz.json"
            else
                ACTION_STATS="${_META}/action_stats_step_relative_rpy.json"
            fi
        elif [ "${ACTION_TYPE}" = "raw" ]; then
            ACTION_STATS="${_META}/action_stats_raw_action.json"
        else
            if [ "${ACTION_NORMALIZATION_ONLY_XYZ}" = "True" ]; then
                ACTION_STATS="${_META}/action_stats_absolute_rot6d_only_xyz.json"
            else
                ACTION_STATS="${_META}/action_stats_absolute_rot6d.json"
            fi
        fi
    fi

    # Resolve task list: TASKS env var (comma/space separated MS3 env IDs),
    # or the "bridge" suite shorthand, or per-preset defaults.
    if [ -n "${TASKS}" ]; then
        _TASKS_NORMALIZED="${TASKS//,/ }"
        read -r -a ALL_TASKS <<< "${_TASKS_NORMALIZED}"
    else
        case "${MODEL_PRESET}" in
            bridge) ALL_TASKS=("${_MS3_BRIDGE_TASKS[@]}") ;;
            *)      ALL_TASKS=("bridge") ;;
        esac
    fi

    echo "============================================================"
    echo "Starting ManiSkill3 client"
    echo "  model preset:       ${MODEL_PRESET}"
    echo "  env backend:        ms3"
    echo "  server:             ${SERVER_IP}:${SERVER_PORT}"
    echo "  output_dir:         ${OUTPUT_DIR}"
    echo "  action_type:        ${ACTION_TYPE}"
    echo "  action_stats:       ${ACTION_STATS:-<none>}"
    echo "  action_norm:        ${ACTION_NORMALIZATION}"
    echo "  num_steps:          ${NUM_STEPS}"
    echo "  num_episodes:       ${NUM_EPISODES}"
    echo "  tasks:              ${ALL_TASKS[*]}"
    echo "============================================================"

    CLIENT_CMD=(
        python
        "${CLIENT_PY}"
        --task "${ALL_TASKS[@]}"
        --server_ip "${SERVER_IP}"
        --server_port "${SERVER_PORT}"
        --domain_name "${DOMAIN_NAME}"
        --image_size "${IMAGE_SIZE}"
        --num_steps "${NUM_STEPS}"
        --num_episodes "${NUM_EPISODES}"
        --output_dir "${OUTPUT_DIR}"
        --action_type "${ACTION_TYPE}"
        --action_start "${ACTION_START}"
    )

    if [ -n "${ACTION_END}" ]; then
        CLIENT_CMD+=(--action_end "${ACTION_END}")
    fi
    if [ -n "${DEBUG}" ]; then
        CLIENT_CMD+=(--debug)
    fi
    if [ "${SAVE_SERVER_DUMP_VIDEO}" = "1" ]; then
        CLIENT_CMD+=(--save_rollout_video)
    fi
    if [ "${SAVE_SERVER_DUMP}" != "1" ]; then
        CLIENT_CMD+=(--no_server_dump)
    fi
    if [ "${SAVE_EPISODE_VIDEO}" != "1" ]; then
        CLIENT_CMD+=(--no_episode_video)
    fi
    if [ "${SAVE_ROLLOUT_GIF}" != "1" ]; then
        CLIENT_CMD+=(--no_rollout_gif)
    fi
    if [ -n "${ACTION_STATS}" ] && [ "${ACTION_NORMALIZATION}" != "none" ]; then
        CLIENT_CMD+=(--action_stats "${ACTION_STATS}" --action_normalization "${ACTION_NORMALIZATION}")
    fi
    if [ -n "${EXPERIMENT_NAME:-}" ]; then
        CLIENT_CMD+=(--expected_run_name "${EXPERIMENT_NAME}")
    fi

    "${CLIENT_CMD[@]}"
}

resolve_model_config
resolve_hydra_config
resolve_runtime_defaults

case "${MODE}" in
    server)
        ensure_vae_cached
        run_service
        ;;
    client)
        wait_for_service
        case "${ENV_BACKEND}" in
            ms3) run_client_ms3 ;;
            *)   run_client ;;
        esac
        ;;
esac
