_base_ = ['./univ2x_baseline_Stage_3-1.py']

# Attention-MF Stage 3-1: same LR/freeze/data as baseline Stage 3-1 (unfreeze bbox).
# Loads from Attention-MF Stage 2 latest checkpoint.
# Stop target: ~310 iters (epoch 1), same as baseline Stage 3-1.

model_ego_agent = dict(
    use_learnable_fusion=True,
    fusion_assoc_type='attention_mf',
    ablation_use_gate=True,
    ablation_use_complement=True,
    match_loss_weight=0.05,
)

load_from = 'projects/work_dirs_e2e_univ2x/univ2x_attn_mf_stage2/latest.pth'
resume_from = None
auto_resume = False

work_dir = 'projects/work_dirs_e2e_univ2x/univ2x_attn_mf_stage3_1'

checkpoint_config = dict(
    by_epoch=False,
    interval=100,
    max_keep_ckpts=20,
    filename_tmpl='attn_mf_s3_1_iter_{}.pth'
)
