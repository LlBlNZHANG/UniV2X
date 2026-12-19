_base_ = ['./univ2x_baseline_Stage_3-2.py']

# Attention-MF Stage 3-2: resumes from Stage 3-1.
# Stop target: ~300 iters into epoch 2, same as baseline Stage 3-2.

model_ego_agent = dict(
    use_learnable_fusion=True,
    fusion_assoc_type='attention_mf',
    ablation_use_gate=True,
    ablation_use_complement=True,
    match_loss_weight=0.05,
)

load_from = None
resume_from = 'projects/work_dirs_e2e_univ2x/univ2x_attn_mf_stage3_1/latest.pth'
auto_resume = False

work_dir = 'projects/work_dirs_e2e_univ2x/univ2x_attn_mf_stage3_2'

checkpoint_config = dict(
    by_epoch=False,
    interval=100,
    max_keep_ckpts=15,
    filename_tmpl='attn_mf_s3_2_iter_{}.pth'
)
