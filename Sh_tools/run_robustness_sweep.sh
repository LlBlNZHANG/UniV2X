#!/bin/bash
# 8-group pose/localization error robustness evaluation sweep
#
# Setup: 2x2x2 factorial design
#   Translation: 0.2m, 0.5m (σ gaussian)
#   Rotation:    1.0°, 2.5° (σ gaussian)
#   Scope:       frame (i.i.d. per frame)
#
# Each group: eval both UniV2X baseline and SQSA method on same 21-token val set
# Results saved to dated subdirectory with timestamped logs

set -e

T=$(date +%Y%m%d_%H%M%S)
RESULT_DIR="test/robustness_eval_$T"
mkdir -p "$RESULT_DIR"

echo "╔════════════════════════════════════════════════════════════╗"
echo "║     Pose/Localization Error Robustness Evaluation         ║"
echo "║          8-group sweep (2x2x2 factorial)                  ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo "Result directory: $RESULT_DIR"
echo "Start time:      $(date)"
echo ""

# Define the 8 combinations
# Format: (T_STD, R_STD_DEG, label)
configs=(
    "0.2:1.0:t02_r10"
    "0.2:2.5:t02_r25"
    "0.5:1.0:t05_r10"
    "0.5:2.5:t05_r25"
)

# You can also add scope variants:
# "0.2:1.0:sequence:t02_r10_seq"
# etc. if needed, but default is frame

# --- EDIT THESE TO MATCH YOUR SETUP ---
# Config files: one for UniV2X baseline, one for SQSA method
CONFIG_BASELINE="projects/configs_e2e_univ2x/univ2x_coop_e2e.py"
CONFIG_SQSA="projects/configs_e2e_univ2x/univ2x_ablation_wo_complement_cont_from600.py"

# Checkpoints (get these from your trained models)
CKPT_BASELINE="<path-to-baseline-checkpoint.pth>"
CKPT_SQSA="<path-to-sqsa-checkpoint.pth>"

# GPU setup
GPUS=1
LAUNCHER="pytorch"  # or "slurm" if using cluster

# -----------------------------------------------

echo "Checking prerequisites..."
if [ ! -f "$CONFIG_BASELINE" ]; then
    echo "ERROR: baseline config not found: $CONFIG_BASELINE"
    exit 1
fi
if [ ! -f "$CONFIG_SQSA" ]; then
    echo "ERROR: SQSA config not found: $CONFIG_SQSA"
    exit 1
fi
if [ ! -f "$CKPT_BASELINE" ]; then
    echo "ERROR: baseline checkpoint not found: $CKPT_BASELINE"
    exit 1
fi
if [ ! -f "$CKPT_SQSA" ]; then
    echo "ERROR: SQSA checkpoint not found: $CKPT_SQSA"
    exit 1
fi

echo "✓ All prerequisites OK"
echo ""

# Run each config group
for config_str in "${configs[@]}"; do
    IFS=':' read -r T_STD R_STD LABEL <<< "$config_str"

    echo "╭─ Group: $LABEL (t=${T_STD}m r=${R_STD}°) ─────────────────────╮"

    # Log file for this group
    LOG_BASE="$RESULT_DIR/${LABEL}"
    mkdir -p "$(dirname "$LOG_BASE")"

    # ===== Run Baseline =====
    echo "├─ [1/2] Evaluating UniV2X baseline..."
    export POSE_NOISE_T="$T_STD"
    export POSE_NOISE_R="$R_STD"
    export POSE_NOISE_MODE="gaussian"
    export POSE_NOISE_SCOPE="frame"
    export POSE_NOISE_SEED="2026"

    PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
        "$CONFIG_BASELINE" \
        "$CKPT_BASELINE" \
        --launcher "$LAUNCHER" \
        --eval bbox \
        --show-dir "${LOG_BASE}_baseline" \
        2>&1 | tee "${LOG_BASE}_baseline.log" | tail -50

    # Extract key metrics
    echo "├─ Baseline metrics:"
    grep "mAP\|AMOTA\|Recall\|IDS" "${LOG_BASE}_baseline.log" | tail -10

    # ===== Run SQSA =====
    echo "├─ [2/2] Evaluating SQSA method..."
    # Same noise params, will use same seed/key to get identical perturbations

    PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
        "$CONFIG_SQSA" \
        "$CKPT_SQSA" \
        --launcher "$LAUNCHER" \
        --eval bbox \
        --show-dir "${LOG_BASE}_sqsa" \
        2>&1 | tee "${LOG_BASE}_sqsa.log" | tail -50

    # Extract key metrics
    echo "├─ SQSA metrics:"
    grep "mAP\|AMOTA\|Recall\|IDS" "${LOG_BASE}_sqsa.log" | tail -10

    # Unset noise vars for next iteration (optional, they'll be overwritten)
    unset POSE_NOISE_T POSE_NOISE_R POSE_NOISE_MODE POSE_NOISE_SCOPE

    echo "╰─ Group complete ──────────────────────────────────────────╯"
    echo ""
done

echo "╔════════════════════════════════════════════════════════════╗"
echo "║                Robustness eval complete!                  ║"
echo "║           Results in: $RESULT_DIR                         ║"
echo "║           Start: $(date)                    ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo "Next: Analyze metrics with:"
echo "  python analysis_tools/extract_robustness_metrics.py $RESULT_DIR"
