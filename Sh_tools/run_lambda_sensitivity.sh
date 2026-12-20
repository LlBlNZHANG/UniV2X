#!/bin/bash
# ==========================================================================
# λmatch 敏感性分析 - 一键训练+评估脚本
# 4个变体 (λ=0.0, 0.01, 0.1, 0.2) × 3个阶段 = 12次训练
# 每个变体训练完后立即评估，结果汇总到 test/lambda_sensitivity/results.txt
# ==========================================================================

set -e

cd "$(dirname "$0")"

GPUS=1
GPUS_PER_NODE=$((${GPUS}<8?${GPUS}:8))
CKPT_SQSA="/root/ckpts/SQSA.pth"
CFG_BASE="projects/configs_e2e_univ2x"
EVAL_CFG="projects/configs_e2e_univ2x/univ2x_A_cont_from600.py"

T=$(date +%Y%m%d_%H%M%S)
RESULT_DIR="test/lambda_sensitivity_$T"
mkdir -p "$RESULT_DIR"

SUMMARY="$RESULT_DIR/results.txt"
{
    echo "# lambda_match 敏感性分析"
    echo "# date: $(date)"
    echo "#"
    printf "%-10s  %-8s  %-8s  %-8s  %-6s  %-6s  %-6s\n" "lambda" "mAP" "AMOTA" "Recall" "FP" "IDS" "FRAG"
    echo "------------------------------------------------------------------------"
    printf "%-10s  %-8s  %-8s  %-8s  %-6s  %-6s  %-6s\n" "0.05(paper)" "0.0560" "0.158" "0.242" "636" "39" "60"
} > "$SUMMARY"

# 训练函数
train_stage() {
    local CFG=$1
    local LOG=$2
    local MASTER_PORT=$((RANDOM + 20000))
    echo "  [TRAIN] $CFG"
    PYTHONPATH=".:$PYTHONPATH" python -m torch.distributed.launch \
        --nproc_per_node=$GPUS_PER_NODE \
        --master_port=$MASTER_PORT \
        tools/train.py "$CFG" \
        --launcher pytorch \
        > "$LOG" 2>&1
}

# 评估函数
eval_model() {
    local CFG=$1
    local CKPT=$2
    local LOG=$3
    local MASTER_PORT=$((RANDOM + 20000))
    echo "  [EVAL] $CKPT"
    PYTHONPATH=".:$PYTHONPATH" python -m torch.distributed.launch \
        --nproc_per_node=$GPUS_PER_NODE \
        --master_port=$MASTER_PORT \
        tools/test.py "$CFG" "$CKPT" \
        --launcher pytorch \
        --eval bbox \
        > "$LOG" 2>&1
}

# 提取指标函数
extract_metrics() {
    local LOG=$1
    local MAP=$(grep "^mAP:"   "$LOG" | head -1 | awk '{print $2}')
    local AMOTA=$(grep "^AMOTA"  "$LOG" | head -1 | awk '{print $2}')
    local RECALL=$(grep "^RECALL" "$LOG" | head -1 | awk '{print $2}')
    local FP=$(grep "^FP"      "$LOG" | head -1 | awk '{print $2}')
    local IDS=$(grep "^IDS"    "$LOG" | head -1 | awk '{print $2}')
    local FRAG=$(grep "^FRAG"  "$LOG" | head -1 | awk '{print $2}')
    echo "$MAP $AMOTA $RECALL $FP $IDS $FRAG"
}

echo "============================================================"
echo "  lambda_match 敏感性分析开始"
echo "  Results: $RESULT_DIR"
echo "  Start: $(date)"
echo "============================================================"

# ── λ = 0.0 ─────────────────────────────────────────────────────
LNAME="lambda_0"
echo ""
echo "===== λmatch=0.0 ====="

train_stage "$CFG_BASE/univ2x_lambda_0_Stage_3-1.py" \
    "$RESULT_DIR/${LNAME}_s3_1_train.log"
echo "  Stage 3-1 done"

train_stage "$CFG_BASE/univ2x_lambda_0_Stage_3-2.py" \
    "$RESULT_DIR/${LNAME}_s3_2_train.log"
echo "  Stage 3-2 done"

train_stage "$CFG_BASE/univ2x_lambda_0_Stage_3-3.py" \
    "$RESULT_DIR/${LNAME}_s3_3_train.log"
echo "  Stage 3-3 done"

CKPT="projects/work_dirs_e2e_univ2x/univ2x_lambda_0_stage3_3/latest.pth"
EVAL_LOG="$RESULT_DIR/${LNAME}_eval.log"
eval_model "$EVAL_CFG" "$CKPT" "$EVAL_LOG"
METRICS=$(extract_metrics "$EVAL_LOG")
printf "%-10s  %-8s  %-8s  %-8s  %-6s  %-6s  %-6s\n" \
    "0.0" $METRICS >> "$SUMMARY"
echo "  → $METRICS"

# ── λ = 0.01 ────────────────────────────────────────────────────
LNAME="lambda_001"
echo ""
echo "===== λmatch=0.01 ====="

train_stage "$CFG_BASE/univ2x_lambda_001_Stage_3-1.py" \
    "$RESULT_DIR/${LNAME}_s3_1_train.log"
echo "  Stage 3-1 done"

train_stage "$CFG_BASE/univ2x_lambda_001_Stage_3-2.py" \
    "$RESULT_DIR/${LNAME}_s3_2_train.log"
echo "  Stage 3-2 done"

train_stage "$CFG_BASE/univ2x_lambda_001_Stage_3-3.py" \
    "$RESULT_DIR/${LNAME}_s3_3_train.log"
echo "  Stage 3-3 done"

CKPT="projects/work_dirs_e2e_univ2x/univ2x_lambda_001_stage3_3/latest.pth"
EVAL_LOG="$RESULT_DIR/${LNAME}_eval.log"
eval_model "$EVAL_CFG" "$CKPT" "$EVAL_LOG"
METRICS=$(extract_metrics "$EVAL_LOG")
printf "%-10s  %-8s  %-8s  %-8s  %-6s  %-6s  %-6s\n" \
    "0.01" $METRICS >> "$SUMMARY"
echo "  → $METRICS"

# ── λ = 0.1 ─────────────────────────────────────────────────────
LNAME="lambda_01"
echo ""
echo "===== λmatch=0.1 ====="

train_stage "$CFG_BASE/univ2x_lambda_01_Stage_3-1.py" \
    "$RESULT_DIR/${LNAME}_s3_1_train.log"
echo "  Stage 3-1 done"

train_stage "$CFG_BASE/univ2x_lambda_01_Stage_3-2.py" \
    "$RESULT_DIR/${LNAME}_s3_2_train.log"
echo "  Stage 3-2 done"

train_stage "$CFG_BASE/univ2x_lambda_01_Stage_3-3.py" \
    "$RESULT_DIR/${LNAME}_s3_3_train.log"
echo "  Stage 3-3 done"

CKPT="projects/work_dirs_e2e_univ2x/univ2x_lambda_01_stage3_3/latest.pth"
EVAL_LOG="$RESULT_DIR/${LNAME}_eval.log"
eval_model "$EVAL_CFG" "$CKPT" "$EVAL_LOG"
METRICS=$(extract_metrics "$EVAL_LOG")
printf "%-10s  %-8s  %-8s  %-8s  %-6s  %-6s  %-6s\n" \
    "0.1" $METRICS >> "$SUMMARY"
echo "  → $METRICS"

# ── λ = 0.2 ─────────────────────────────────────────────────────
LNAME="lambda_02"
echo ""
echo "===== λmatch=0.2 ====="

train_stage "$CFG_BASE/univ2x_lambda_02_Stage_3-1.py" \
    "$RESULT_DIR/${LNAME}_s3_1_train.log"
echo "  Stage 3-1 done"

train_stage "$CFG_BASE/univ2x_lambda_02_Stage_3-2.py" \
    "$RESULT_DIR/${LNAME}_s3_2_train.log"
echo "  Stage 3-2 done"

train_stage "$CFG_BASE/univ2x_lambda_02_Stage_3-3.py" \
    "$RESULT_DIR/${LNAME}_s3_3_train.log"
echo "  Stage 3-3 done"

CKPT="projects/work_dirs_e2e_univ2x/univ2x_lambda_02_stage3_3/latest.pth"
EVAL_LOG="$RESULT_DIR/${LNAME}_eval.log"
eval_model "$EVAL_CFG" "$CKPT" "$EVAL_LOG"
METRICS=$(extract_metrics "$EVAL_LOG")
printf "%-10s  %-8s  %-8s  %-8s  %-6s  %-6s  %-6s\n" \
    "0.2" $METRICS >> "$SUMMARY"
echo "  → $METRICS"

echo ""
echo "============================================================"
echo "  全部完成！汇总结果:"
echo "============================================================"
cat "$SUMMARY"
echo ""
echo "汇总文件: $SUMMARY"
echo "结束时间: $(date)"
