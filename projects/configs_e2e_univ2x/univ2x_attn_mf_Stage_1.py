_base_ = ['./univ2x_baseline_Stage_1.py']

# Attention-MF Stage 1: same LR/freeze/data as baseline Stage 1,
# but with use_learnable_fusion=True and fusion_assoc_type='attention_mf'.
# INIT_CKPT: ckpts/uniV2X.pth  (same as baseline Stage 1)
# Stop target: ~610 iters (epoch 1), same as baseline Stage 1.

model_ego_agent = dict(
    use_learnable_fusion=True,
    fusion_assoc_type='attention_mf',
    ablation_use_gate=True,
    ablation_use_complement=True,
    match_loss_weight=0.05,
)

load_from = 'ckpts/uniV2X.pth'
resume_from = None
auto_resume = False

work_dir = 'projects/work_dirs_e2e_univ2x/univ2x_attn_mf_stage1'

checkpoint_config = dict(
    by_epoch=False,
    interval=300,
    filename_tmpl='attn_mf_s1_iter_{}.pth'
)
