_base_ = ['./univ2x_multiframe_matchloss_from_ours.py']

# Override: use original hard-matching AgentQueryFusion (no Sinkhorn/Gate/match_loss)
model_ego_agent = dict(use_learnable_fusion=False)

load_from = 'projects/work_dirs_e2e_univ2x/univ2x_baseline_stage2/latest.pth'
resume_from = None
auto_resume = False

work_dir = 'projects/work_dirs_e2e_univ2x/univ2x_baseline_stage3_1'

data = dict(workers_per_gpu=4)

total_epochs = 1
runner = dict(type='EpochBasedRunner', max_epochs=1)

checkpoint_config = dict(
    by_epoch=False,
    interval=100,
    max_keep_ckpts=20,
    filename_tmpl='baseline_s3_1_iter_{}.pth'
)

log_config = dict(
    interval=10,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),
    ]
)

optimizer = dict(
    type='AdamW',
    lr=5e-5,
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0.0),
            'img_neck': dict(lr_mult=0.0),
            'bev_encoder': dict(lr_mult=0.0),
            'map_head': dict(lr_mult=0.0),
            'motion_head': dict(lr_mult=0.0),
            'planning_head': dict(lr_mult=0.0),
            'cross_agent_query_interaction': dict(lr_mult=0.05),
            'pts_bbox_head': dict(lr_mult=0.02),  # unfreeze, same as SQSA Stage 3-1
        }
    )
)
