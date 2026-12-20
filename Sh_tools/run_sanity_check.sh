#!/bin/bash
# Clean sanity check: eval on 21-token val set (full, unperturbed)
# This ensures the code changes don't break anything

set -e

CFG=projects/configs_e2e_univ2x/univ2x_ablation_wo_complement_cont_from600.py
CKPT=projects/work_dirs_e2e_univ2x/univ2x_ablation_wo_complement_cont_from600/wo_complement_s3_iter_800.pth

if [ ! -f "$CKPT" ]; then
    echo "ERROR: checkpoint not found: $CKPT"
    exit 1
fi

echo "=== Clean Sanity Check (no noise injection) ==="
echo "Config  : $CFG"
echo "Ckpt    : $CKPT"
echo "Noise   : DISABLED"
echo ""

# 1 GPU eval (quicker for sanity check)
python tools/test.py \
    "$CFG" \
    "$CKPT" \
    --launcher pytorch \
    --eval bbox 2>&1 | tee /tmp/sanity_check.log

echo ""
echo "=== Sanity check complete ==="
grep -A 2 "mAP" /tmp/sanity_check.log | tail -10
