#!/bin/bash
# run_hung_mf.sh — Hungarian-MF training / evaluation helper
#
# Usage:  bash run_hung_mf.sh <stage>
#   stage: 1 | 2 | 3-1 | 3-2 | 3-3 | eval
#
# This script only PRINTS the command to run. It does NOT start training.
# Execute the printed command manually when the GPU is free.

set -e
REPO=/root/autodl-tmp/UniV2X-zq/baseline-impl
STAGE=${1:-""}
PORT=$((RANDOM % 10000 + 20000))

if [ -z "$STAGE" ]; then
    echo "Usage: bash run_hung_mf.sh <stage>"
    echo "  stage: 1 | 2 | 3-1 | 3-2 | 3-3 | eval"
    exit 1
fi

case "$STAGE" in
  1)
    CFG="projects/configs_e2e_univ2x/univ2x_hung_mf_Stage_1.py"
    WORKDIR="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage1"
    INIT="ckpts/uniV2X.pth  (load_from, written in config)"
    STOP="Stop manually at ~iter 610 (epoch 1) — same as baseline Stage 1"
    ;;
  2)
    CFG="projects/configs_e2e_univ2x/univ2x_hung_mf_Stage_2.py"
    WORKDIR="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage2"
    INIT="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage1/latest.pth  (load_from)"
    STOP="Stop manually at ~iter 300 (epoch 1) — same as baseline Stage 2"
    ;;
  3-1)
    CFG="projects/configs_e2e_univ2x/univ2x_hung_mf_Stage_3-1.py"
    WORKDIR="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage3_1"
    INIT="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage2/latest.pth  (load_from)"
    STOP="Stop manually at ~iter 310 (epoch 1) — same as baseline Stage 3-1"
    ;;
  3-2)
    CFG="projects/configs_e2e_univ2x/univ2x_hung_mf_Stage_3-2.py"
    WORKDIR="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage3_2"
    INIT="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage3_1/latest.pth  (resume_from)"
    STOP="Stop manually at ~iter 300 within epoch 2 — same as baseline Stage 3-2"
    ;;
  3-3)
    CFG="projects/configs_e2e_univ2x/univ2x_hung_mf_Stage_3-3.py"
    WORKDIR="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage3_3"
    INIT="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage3_2/latest.pth  (resume_from)"
    STOP="Stop manually at ~iter 200 within epoch 3 — same as baseline Stage 3-3"
    ;;
  eval)
    CFG="projects/configs_e2e_univ2x/univ2x_hung_mf_eval.py"
    WORKDIR="(written to test/ by eval script)"
    INIT="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage3_3/latest.pth  (load_from in eval config)"
    STOP="N/A — evaluation run"
    ;;
  *)
    echo "Unknown stage: $STAGE"
    exit 1
    ;;
esac

echo "============================================================"
echo "  Hungarian-MF  Stage: $STAGE"
echo "============================================================"
echo "Config:   $CFG"
echo "Work dir: $WORKDIR"
echo "Init:     $INIT"
echo "Stop:     $STOP"
echo ""

if [ "$STAGE" = "eval" ]; then
    CKPT="projects/work_dirs_e2e_univ2x/univ2x_hung_mf_stage3_3/latest.pth"
    echo "Command to run:"
    echo "  cd $REPO"
    echo "  PYTHONPATH=.:$PYTHONPATH \\"
    echo "  python -m torch.distributed.launch \\"
    echo "    --nproc_per_node=1 \\"
    echo "    --master_port=$PORT \\"
    echo "    tools/test.py \\"
    echo "    $CFG \\"
    echo "    $CKPT \\"
    echo "    --launcher pytorch --eval bbox"
else
    echo "Command to run:"
    echo "  cd $REPO"
    echo "  PYTHONPATH=.:$PYTHONPATH \\"
    echo "  python -m torch.distributed.launch \\"
    echo "    --nproc_per_node=1 \\"
    echo "    --master_port=$PORT \\"
    echo "    tools/train.py \\"
    echo "    $CFG \\"
    echo "    --launcher pytorch"
    echo ""
    echo "  Then kill the process when you see the target iter above."
fi
echo "============================================================"
