_base_ = ['./univ2x_baseline_Stage_2.py']

# Attention-MF Stage 2: same LR/freeze/data as baseline Stage 2 (freeze bbox).
# Loads from Attention-MF Stage 1 latest checkpoint.
# Stop target: ~300 iters (epoch 1), same as baseline Stage 2.

model_ego_agent = dict(
    use_learnable_fusion=True,
    fusion_assoc_type='attention_mf',
    ablation_use_gate=True,
    ablation_use_complement=True,
    match_loss_weight=0.05,
)

load_from = 'projects/work_dirs_e2e_univ2x/univ2x_attn_mf_stage1/latest.pth'
resume_from = None
auto_resume = False

work_dir = 'projects/work_dirs_e2e_univ2x/univ2x_attn_mf_stage2'

checkpoint_config = dict(
    by_epoch=False,
    interval=300,
    max_keep_ckpts=10,
    filename_tmpl='attn_mf_s2_iter_{}.pth'
)
