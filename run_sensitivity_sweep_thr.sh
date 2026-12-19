#!/bin/bash
# ==========================================================================
# SQSA 高置信补充阈值 θm 敏感性分析
#
# 原理: θm 通过环境变量 FUSION_COMPLEMENT_THR 在推理时控制
#       (见 univ2x_track.py:192), 不需要重新训练, 只需对同一个
#       checkpoint 改变环境变量重新 eval 即可.
#
# 用法: bash run_sensitivity_sweep_thr.sh
# 结果: test/sensitivity_thr/results.txt  (汇总表)
#       test/sensitivity_thr/thr0.X/*.log (各次详细日志)
# ==========================================================================

set -e

# ------------------- 配置区 (按需修改) -------------------
CFG="projects/configs_e2e_univ2x/univ2x_A_cont_from600.py"
CKPT="/root/ckpts/SQSA.pth"
GPUS=1
THR_VALUES="0.001 0.003 0.005 0.008 0.01"   # θm 扫描值; 0.3论文设定值已有结果; col_max实际分布<0.01
# --------------------------------------------------------

cd "$(dirname "$0")"

T=$(date +%Y%m%d_%H%M%S)
RESULT_DIR="test/sensitivity_thr_$T"
mkdir -p "$RESULT_DIR"

echo "============================================================"
echo "  SQSA θm (complement_thr) 敏感性分析"
echo "============================================================"
echo "Config:    $CFG"
echo "Checkpoint: $CKPT"
echo "θm values:  $THR_VALUES"
echo "Results:    $RESULT_DIR"
echo "Start:      $(date)"
echo ""

# 前置检查
if [ ! -f "$CFG" ]; then
    echo "ERROR: config not found: $CFG"; exit 1
fi
if [ ! -f "$CKPT" ]; then
    echo "ERROR: checkpoint not found: $CKPT"; exit 1
fi
echo "✓ Prerequisites OK"
echo ""

# 汇总结果文件
SUMMARY="$RESULT_DIR/results.txt"
{
    echo "# SQSA θm 敏感性分析"
    echo "# config: $CFG"
    echo "# ckpt:   $CKPT"
    echo "# date:   $(date)"
    echo "#"
    printf "%-6s  %-8s  %-8s  %-8s  %-6s  %-6s  %-6s\n" "θm" "mAP" "AMOTA" "Recall" "FP" "IDS" "FRAG"
    echo "------------------------------------------------------------------------"
} > "$SUMMARY"

# GPUS_PER_NODE 兼容 (同 univ2x_dist_eval.sh)
GPUS_PER_NODE=$((${GPUS}<8?${GPUS}:8))

for THR in $THR_VALUES; do
    SUBDIR="$RESULT_DIR/thr${THR}"
    mkdir -p "$SUBDIR"
    LOG="$SUBDIR/eval.log"

    echo "── θm = $THR ──────────────────────────────────────────"
    echo "  log: $LOG"

    # 关键: 通过 env 前缀直接注入环境变量到子进程（比 export 更可靠）
    MASTER_PORT=$((RANDOM + 20000))
    FUSION_COMPLEMENT_THR="$THR" PYTHONPATH=".:$PYTHONPATH" python -m torch.distributed.launch \
        --nproc_per_node="$GPUS_PER_NODE" \
        --master_port="$MASTER_PORT" \
        tools/test.py \
        "$CFG" \
        "$CKPT" \
        --launcher pytorch \
        --eval bbox \
        --show-dir "$SUBDIR" \
        > "$LOG" 2>&1

    # 从日志提取关键指标
    # 格式确认（来自 eval_A_continue_unfreeze_bboxhead_800.log）:
    #   mAP: 0.0560          <- grep "^mAP:"
    #   AMOTA\t0.158         <- grep "^AMOTA"
    #   RECALL\t0.242        <- grep "^RECALL"
    #   FP\t636              <- grep "^FP"
    #   IDS\t39              <- grep "^IDS"
    #   FRAG\t60             <- grep "^FRAG"
    # 注意: mAP 在日志中多次出现，head -1 取第一次（总体检测 mAP）
    MAP=$(grep "^mAP:"   "$LOG" | head -1 | awk '{print $2}')
    AMOTA=$(grep "^AMOTA"  "$LOG" | head -1 | awk '{print $2}')
    RECALL=$(grep "^RECALL" "$LOG" | head -1 | awk '{print $2}')
    FP=$(grep "^FP"      "$LOG" | head -1 | awk '{print $2}')
    IDS=$(grep "^IDS"    "$LOG" | head -1 | awk '{print $2}')
    FRAG=$(grep "^FRAG"  "$LOG" | head -1 | awk '{print $2}')

    # 部分日志用小写, 兜底
    [ -z "$AMOTA"  ] && AMOTA=$(grep  -i "^amota"  "$LOG" | head -1 | awk '{print $2}')
    [ -z "$RECALL" ] && RECALL=$(grep -i "^recall" "$LOG" | head -1 | awk '{print $2}')
    [ -z "$FP"     ] && FP=$(grep     -i "^fp"     "$LOG" | head -1 | awk '{print $2}')
    [ -z "$IDS"    ] && IDS=$(grep    -i "^ids"    "$LOG" | head -1 | awk '{print $2}')
    [ -z "$FRAG"   ] && FRAG=$(grep   -i "^frag"   "$LOG" | head -1 | awk '{print $2}')

    printf "  -> %-6s  %-8s  %-8s  %-8s  %-6s  %-6s  %-6s\n" "$THR" "$MAP" "$AMOTA" "$RECALL" "$FP" "$IDS" "$FRAG"
    printf "%-6s  %-8s  %-8s  %-8s  %-6s  %-6s  %-6s\n"      "$THR" "$MAP" "$AMOTA" "$RECALL" "$FP" "$IDS" "$FRAG" >> "$SUMMARY"

    unset FUSION_COMPLEMENT_THR
    echo "── done ───────────────────────────────────────────────"
    echo ""
done

echo "============================================================"
echo "  完成! 汇总结果:"
echo "============================================================"
cat "$SUMMARY"
echo ""
echo "汇总文件: $SUMMARY"
echo "结束时间: $(date)"
