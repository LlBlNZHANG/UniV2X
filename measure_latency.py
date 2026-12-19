"""严谨测量融合模块推理延迟：预建数据 + 仅计时forward + 正确同步"""
import sys
sys.path.insert(0, '.')
import projects.mmdet3d_plugin

import torch
import time
import statistics
from mmcv import Config
from mmdet3d.models import build_model
from projects.mmdet3d_plugin.univ2x.dense_heads.track_head_plugin import Instances

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

N_VEH, N_INF, EMBED = 100, 50, 256

def make_inst(n):
    inst = Instances((1, 1))
    inst.query      = torch.randn(n, EMBED * 2, device=device)
    inst.ref_pts    = torch.sigmoid(torch.randn(n, 3, device=device))
    inst.scores     = torch.rand(n, device=device) * 0.8
    inst.pred_boxes = torch.randn(n, 9, device=device)
    inst.obj_idxes  = torch.ones(n, dtype=torch.long, device=device)
    return inst

ego2other = torch.eye(4, device=device).unsqueeze(0)
pc_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

for label, cfg_file in [
    ('UniV2X', 'projects/configs_e2e_univ2x/univ2x_baseline_Stage_3-3.py'),
    ('SQSA',   'projects/configs_e2e_univ2x/univ2x_SQSA_Stage_3-3(300).py'),
]:
    cfg = Config.fromfile(cfg_file)
    mc = cfg.model_ego_agent
    mc['train_cfg'] = None
    mc['test_cfg'] = None
    model = build_model(mc).to(device).eval()
    fm = model.cross_agent_query_interaction

    # 预建输入（不在计时内创建）
    inf_inst = make_inst(N_INF)
    veh_inst = make_inst(N_VEH)

    # warmup 20次
    with torch.no_grad():
        for _ in range(20):
            if label == 'SQSA':
                fm(inf_inst, veh_inst, ego2other, pc_range, gamma=1.0, complement_thr=0.3)
            else:
                fm(inf_inst, veh_inst, ego2other, pc_range)
    sync()

    # 计时200次，每次单独同步
    times = []
    with torch.no_grad():
        for _ in range(200):
            sync()
            t0 = time.perf_counter()
            if label == 'SQSA':
                fm(inf_inst, veh_inst, ego2other, pc_range, gamma=1.0, complement_thr=0.3)
            else:
                fm(inf_inst, veh_inst, ego2other, pc_range)
            sync()
            times.append((time.perf_counter() - t0) * 1000)

    # 去掉前20个（额外warmup），取后180个统计
    times = times[20:]
    print(f'{label}: mean={statistics.mean(times):.3f}ms  median={statistics.median(times):.3f}ms  '
          f'p95={sorted(times)[int(len(times)*0.95)]:.3f}ms  std={statistics.stdev(times):.3f}ms  '
          f'(N={len(times)}, queries: veh={N_VEH} inf={N_INF})')
