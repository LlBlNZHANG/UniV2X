_base_ = ['./univ2x_attn_mf_Stage_3-3.py']

# Attention-MF evaluation config.
# Replace load_from with the final checkpoint path after training completes.
# Eval uses the same config chain as training (Stage 3-3 base).

load_from = 'projects/work_dirs_e2e_univ2x/univ2x_attn_mf_stage3_3/latest.pth'
resume_from = None
auto_resume = False
