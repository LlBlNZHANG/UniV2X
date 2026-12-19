"""
benchmark_univ2x.py  –  Inference latency, fusion-module timing, parameter count
                         and peak memory for UniV2X baseline vs SQSA.

Usage:
  python benchmark_univ2x.py CONFIG CHECKPOINT
      --mode total|fusion
      [--frames 0]          # 0 = full val set
      [--warmup 20]
      [--workers N]         # falls back to cfg.data.workers_per_gpu
      [--baseline-api-compat]
      [--out OUTPUT.json]
      [--smoke]             # 3-frame quick check
      [--save-predictions]
      [--log-interval 50]
      [--work-dir .]
      [--repo-root .]
"""

import argparse, functools, inspect, json, os, sys, time, traceback
import os.path as osp
import numpy as np
import torch
import torch.multiprocessing as mp

mp.set_start_method('fork', force=True)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def summarize(times_ms):
    a = np.array(times_ms, dtype=np.float64)
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), std=float(a.std()),
                n=int(len(a)), min=float(a.min()), max=float(a.max()))


def resolve_workers(args, cfg):
    if args.workers is not None:
        return args.workers
    w = getattr(cfg.data, 'workers_per_gpu', None)
    if w is None:
        raise RuntimeError(
            'cfg.data.workers_per_gpu not found and --workers not specified.')
    return w


def install_baseline_compat(cls):
    """Wrap AgentQueryFusion so it silently ignores unknown kwargs added for SQSA."""
    changes = []
    for name, ignored in [('__init__', ('match_loss_weight',)),
                           ('forward',  ('gamma', 'complement_thr'))]:
        original = getattr(cls, name)
        params = inspect.signature(original).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            continue
        drop = tuple(k for k in ignored if k not in params)
        if not drop:
            continue

        def wrap(func, keys):
            @functools.wraps(func)
            def compatible(self, *args, **kwargs):
                for key in keys:
                    kwargs.pop(key, None)
                return func(self, *args, **kwargs)
            return compatible

        setattr(cls, name, wrap(original, drop))
        changes.append(name + ': ignore ' + ', '.join(drop))
    return changes


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def write_report(path, payload):
    os.makedirs(osp.dirname(osp.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'[benchmark] report saved → {path}')


# ─────────────────────────────────────────────────────────────────────────────
# FusionTimer  –  measures cross_agent_query_interaction.forward()
# ─────────────────────────────────────────────────────────────────────────────

class FusionTimer:
    """Attach CUDA-synchronised hooks to the fusion module."""

    def __init__(self, fusion_module):
        self.module = fusion_module
        self._calls = []          # per-call ms, reset each frame
        self._h_pre = None
        self._h_post = None
        self._t0 = None
        self._meta = []           # list of dicts with N_veh, N_inf per call

    def attach(self):
        def pre_hook(module, args):
            torch.cuda.synchronize()
            self._t0 = time.perf_counter()
            # args[0]=inf, args[1]=veh  (positional in forward signature)
            try:
                n_inf = args[0].ref_pts.shape[0] if hasattr(args[0], 'ref_pts') else -1
                n_veh = args[1].ref_pts.shape[0] if hasattr(args[1], 'ref_pts') else -1
            except Exception:
                n_inf = n_veh = -1
            self._pending_meta = dict(n_veh=n_veh, n_inf=n_inf)

        def post_hook(module, args, output):
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - self._t0) * 1000.0
            self._calls.append(elapsed)
            self._meta.append({**self._pending_meta, 'ms': elapsed})

        self._h_pre  = self.module.register_forward_pre_hook(pre_hook)
        self._h_post = self.module.register_forward_hook(post_hook)

    def detach(self):
        if self._h_pre:  self._h_pre.remove();  self._h_pre  = None
        if self._h_post: self._h_post.remove(); self._h_post = None

    def reset_frame(self):
        self._calls.clear()
        self._meta.clear()

    def frame_total_ms(self):
        return sum(self._calls)

    def frame_meta(self):
        return list(self._meta)


# ─────────────────────────────────────────────────────────────────────────────
# Model construction  (mirrors tools/test.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_multi_agent(cfg, checkpoint_path, device):
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model
    from projects.mmdet3d_plugin.univ2x.detectors.multi_agent import MultiAgent

    # other agents
    other_agent_names = [k for k in cfg.keys() if 'model_other_agent' in k]
    model_other_agents = {}
    for name in other_agent_names:
        sub_cfg = cfg.get(name)
        sub_cfg.train_cfg = None
        m = build_model(sub_cfg, test_cfg=cfg.get('test_cfg'))
        load_from = sub_cfg.get('load_from', None)
        if load_from:
            load_checkpoint(m, load_from, map_location='cpu',
                            revise_keys=[(r'^model_ego_agent\.', '')])
        model_other_agents[name] = m

    # ego agent
    cfg.model_ego_agent.train_cfg = None
    ego = build_model(cfg.model_ego_agent, test_cfg=cfg.get('test_cfg'))
    load_from = cfg.model_ego_agent.get('load_from', None)
    if load_from:
        load_checkpoint(ego, load_from, map_location='cpu',
                        revise_keys=[(r'^model_ego_agent\.', '')])

    model = MultiAgent(ego, model_other_agents)

    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        from mmcv.runner import wrap_fp16_model
        wrap_fp16_model(model)

    # strict=True: fail loudly if checkpoint doesn't match
    ckpt = load_checkpoint(model, checkpoint_path, map_location='cpu')

    # class / palette metadata
    if 'CLASSES' in ckpt.get('meta', {}):
        model.model_ego_agent.CLASSES = ckpt['meta']['CLASSES']

    # Wrap in MMDataParallel exactly as tools/test.py does for single-GPU.
    # This handles DataContainer scattering so the model receives plain tensors.
    from mmcv.parallel import MMDataParallel
    model = MMDataParallel(model, device_ids=[0])
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Main run
# ─────────────────────────────────────────────────────────────────────────────

def run(args):
    repo = osp.abspath(args.repo_root)
    if repo not in sys.path:
        sys.path.insert(0, repo)

    from mmcv import Config
    from mmdet.datasets import replace_ImageToTensor
    from mmdet3d.datasets import build_dataset
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    cfg = Config.fromfile(args.config)

    # plugin import (same as tools/test.py)
    if getattr(cfg, 'plugin', False):
        import importlib
        plugin_dir = getattr(cfg, 'plugin_dir', osp.dirname(args.config))
        parts = osp.dirname(plugin_dir).split('/')
        path = parts[0]
        for p in parts[1:]:
            path = path + '.' + p
        importlib.import_module(path)

    if args.work_dir:
        cfg.work_dir = osp.abspath(args.work_dir)

    # baseline-api-compat: wrap AgentQueryFusion BEFORE model is built
    compat_changes = []
    if args.baseline_api_compat:
        from projects.mmdet3d_plugin.univ2x.fusion_modules.agent_fusion import AgentQueryFusion
        compat_changes = install_baseline_compat(AgentQueryFusion)
        print(f'[benchmark] baseline-api-compat applied: {compat_changes}')

    # dataset
    cfg.model_ego_agent.pretrained = None
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    else:
        samples_per_gpu = 1

    dataset = build_dataset(cfg.data.test)
    workers = resolve_workers(args, cfg)
    data_loader = build_dataloader(
        dataset, samples_per_gpu=1,
        workers_per_gpu=workers,
        dist=False, shuffle=False,
        nonshuffler_sampler=cfg.data.nonshuffler_sampler,
    )

    n_total = len(data_loader)
    smoke = args.smoke
    max_frames = 3 if smoke else (args.frames if args.frames > 0 else n_total)
    warmup = 0 if smoke else args.warmup
    measure_frames = max(0, max_frames - warmup)

    print(f'[benchmark] dataset frames={n_total}, warmup={warmup}, '
          f'measure={measure_frames}, mode={args.mode}, smoke={smoke}')

    device = torch.device('cuda:0')
    model = build_multi_agent(cfg, args.checkpoint, device)
    inner = model.module   # MultiAgent inside MMDataParallel

    # ── parameter counts ──────────────────────────────────────────────────
    param_report = {}
    param_report['ego_agent'] = count_params(inner.model_ego_agent)
    for name in inner.other_agent_names:
        param_report[name] = count_params(getattr(inner, name))
    param_report['total'] = count_params(inner)
    fusion_mod = getattr(inner.model_ego_agent, 'cross_agent_query_interaction', None)
    if fusion_mod is not None:
        param_report['cross_agent_query_interaction'] = count_params(fusion_mod)
    print(f'[benchmark] params: {param_report}')

    # ── CUDA env checks ───────────────────────────────────────────────────
    blocking = os.environ.get('CUDA_LAUNCH_BLOCKING', '0')
    if blocking == '1':
        print('[benchmark] WARNING: CUDA_LAUNCH_BLOCKING=1 is set – timings will be inflated')

    cudnn_info = dict(
        benchmark=torch.backends.cudnn.benchmark,
        deterministic=torch.backends.cudnn.deterministic,
        enabled=torch.backends.cudnn.enabled,
    )
    tf32 = torch.backends.cuda.matmul.allow_tf32
    print(f'[benchmark] cuDNN={cudnn_info}  TF32={tf32}')

    # ── fusion timer hook ─────────────────────────────────────────────────
    fusion_timer = None
    if args.mode == 'fusion':
        if fusion_mod is None:
            raise RuntimeError('cross_agent_query_interaction not found on ego model')
        fusion_timer = FusionTimer(fusion_mod)
        fusion_timer.attach()

    # ── timing buffers ────────────────────────────────────────────────────
    times_ms = []
    fusion_ms_all = []
    fusion_meta_all = []
    saved_preds = []
    status = 'running'
    peak_allocated = peak_reserved = 0

    progress_path = args.out + '.progress.json' if args.out else None

    try:
        for i, data in enumerate(data_loader):
            if i >= max_frames:
                break

            is_warmup = i < warmup
            is_first_measure = i == warmup

            if is_first_measure:
                torch.cuda.reset_peak_memory_stats(device)

            if fusion_timer is not None:
                fusion_timer.reset_frame()

            # ── timing ────────────────────────────────────────────────────
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                result = model(return_loss=False, rescale=True,
                               w_label=False, **data)
            torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if not is_warmup:
                if args.mode == 'total':
                    times_ms.append(elapsed_ms)
                elif args.mode == 'fusion':
                    fms = fusion_timer.frame_total_ms()
                    fusion_ms_all.append(fms)
                    fusion_meta_all.extend(fusion_timer.frame_meta())

                if args.save_predictions and len(saved_preds) < 5:
                    saved_preds.append(result)

            if (i + 1) % args.log_interval == 0 or i == max_frames - 1:
                buf = times_ms if args.mode == 'total' else fusion_ms_all
                n_meas = len(buf)
                mean_so_far = float(np.mean(buf)) if buf else float('nan')
                print(f'[benchmark] frame {i+1}/{max_frames}  '
                      f'measured={n_meas}  mean={mean_so_far:.1f}ms')
                if progress_path:
                    write_report(progress_path, dict(
                        status='running', frame=i + 1,
                        n_measured=n_meas, mean_ms=mean_so_far))

        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved  = torch.cuda.max_memory_reserved(device)
        status = 'completed'

    except Exception:
        status = 'failed'
        tb = traceback.format_exc()
        print(f'[benchmark] ERROR:\n{tb}')
    finally:
        if fusion_timer is not None:
            fusion_timer.detach()

    # ── build report ──────────────────────────────────────────────────────
    hw = dict(
        gpu=torch.cuda.get_device_name(0),
        gpu_total_mb=torch.cuda.get_device_properties(0).total_memory // 1024 // 1024,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        cudnn=cudnn_info,
        tf32=tf32,
        workers=workers,
        cuda_launch_blocking=blocking,
    )

    buf = times_ms if args.mode == 'total' else fusion_ms_all
    report = dict(
        status=status,
        mode=args.mode,
        scope=('complete MultiAgent forward' if args.mode == 'total'
               else 'cross_agent_query_interaction.forward()'),
        config=osp.abspath(args.config),
        checkpoint=osp.abspath(args.checkpoint),
        warmup_frames=warmup,
        n_measured=len(buf),
        timing_ms=summarize(buf) if buf else {},
        params=param_report,
        peak_memory=dict(
            allocated_mb=peak_allocated // 1024 // 1024,
            reserved_mb=peak_reserved  // 1024 // 1024,
            note='PyTorch CUDA allocator peak after warmup, whole-process scope',
        ),
        hardware=hw,
        baseline_compat_changes=compat_changes,
        smoke=smoke,
    )

    if args.mode == 'fusion' and fusion_meta_all:
        # summarise N_veh / N_inf
        veh_counts = [m['n_veh'] for m in fusion_meta_all if m['n_veh'] >= 0]
        inf_counts  = [m['n_inf']  for m in fusion_meta_all if m['n_inf']  >= 0]
        report['fusion_input_stats'] = dict(
            n_veh_mean=float(np.mean(veh_counts)) if veh_counts else -1,
            n_inf_mean=float(np.mean(inf_counts))  if inf_counts  else -1,
        )

    if args.out:
        write_report(args.out, report)
    else:
        print(json.dumps(report, indent=2))

    if buf:
        s = report['timing_ms']
        print(f'\n[benchmark] RESULT  mode={args.mode}  '
              f'mean={s["mean"]:.1f}ms  median={s["median"]:.1f}ms  '
              f'p95={s["p95"]:.1f}ms  n={s["n"]}')
    return report


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='UniV2X / SQSA benchmark')
    p.add_argument('config',     help='MMDet config file')
    p.add_argument('checkpoint', help='checkpoint .pth')
    p.add_argument('--repo-root',  default='.', dest='repo_root')
    p.add_argument('--out',        default=None)
    p.add_argument('--mode',       default='total', choices=['total', 'fusion'])
    p.add_argument('--frames',     type=int, default=0,
                   help='0 = full val set; N includes warmup frames')
    p.add_argument('--warmup',     type=int, default=20)
    p.add_argument('--workers',    type=int, default=None)
    p.add_argument('--baseline-api-compat', action='store_true',
                   dest='baseline_api_compat')
    p.add_argument('--smoke',      action='store_true',
                   help='3-frame quick sanity check (warmup=0)')
    p.add_argument('--save-predictions', action='store_true',
                   dest='save_predictions')
    p.add_argument('--log-interval', type=int, default=50, dest='log_interval')
    p.add_argument('--work-dir',   default=None, dest='work_dir')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run(args)
