"""Single-GPU, sequential UniV2X benchmark (Python 3.8 / MMCV 1.x).

Use separate processes for --mode total and --mode fusion: fusion hooks insert
CUDA synchronizations and must not be used to claim end-to-end latency.
The original model equations, precision, image sizes, and query counts are kept.
"""
import argparse
import csv
import functools
import gc
import hashlib
import importlib
import inspect
import itertools
import json
import math
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path


def summarize(values):
    values = [float(v) for v in values]
    if not values:
        return None
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('Timing samples must be finite and nonnegative')
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    lower, upper = math.floor(position), math.ceil(position)
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return dict(count=len(values), mean_ms=statistics.mean(values),
                median_ms=statistics.median(values), p95_ms=p95,
                std_ms=statistics.pstdev(values), min_ms=min(values), max_ms=max(values))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', help='The exact configuration used for accuracy evaluation')
    parser.add_argument('checkpoint', help='Full MultiAgent checkpoint, loaded strictly')
    parser.add_argument('--repo-root', default='.', help='Complete repository containing projects/')
    parser.add_argument('--work-dir', help='Root for relative dataset paths; defaults to repo-root')
    parser.add_argument('--out', required=True, help='Output JSON; per-frame CSV is saved alongside it')
    parser.add_argument('--mode', choices=['total', 'fusion'], default='total')
    parser.add_argument('--frames', type=int, default=0, help='Total input frames INCLUDING warmup; 0=all')
    parser.add_argument('--warmup', type=int, default=20, help='Exclude this many initial frames; keep temporal state')
    parser.add_argument('--workers', type=int, default=None,
                        help='Defaults to data.workers_per_gpu in the SERVER configuration')
    parser.add_argument('--device', type=int, default=0, help='Index within CUDA_VISIBLE_DEVICES')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log-interval', type=int, default=10)
    parser.add_argument('--cfg-options', nargs='+', default=[])
    parser.add_argument('--baseline-api-compat', action='store_true',
                        help='Explicitly discard SQSA-only keywords at the original baseline API')
    parser.add_argument('--with-labels', action='store_true',
                        help='Keep model-internal GT evaluation work (for output parity checks only)')
    parser.add_argument('--save-predictions', action='store_true', help='Save small prediction snapshots outside timing')
    parser.add_argument('--smoke', action='store_true', help='Mark report as functional validation, NOT a paper benchmark')
    args = parser.parse_args(argv)
    if args.frames < 0 or args.warmup < 0 or (args.workers is not None and args.workers < 0) or args.log_interval < 1:
        parser.error('frames, warmup, workers must be nonnegative; log-interval must be positive')
    if args.frames and args.frames <= args.warmup:
        parser.error('frames includes warmup and must be larger than warmup')
    return args


def resolve_workers(requested, data_cfg):
    workers = requested if requested is not None else data_cfg.get('workers_per_gpu')
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError('Set data.workers_per_gpu in the server config or pass --workers explicitly')
    return workers


def install_baseline_compat(cls):
    """Only fix unsupported argument forwarding. Do not change baseline math."""
    changes = []
    for name, ignored in [('__init__', ('match_loss_weight',)),
                          ('forward', ('gamma', 'complement_thr'))]:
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


class FusionTimer:
    """Wall-clock timing around the full query-fusion forward only."""
    def __init__(self, module, synchronize, clock=time.perf_counter):
        self.module, self.synchronize, self.clock = module, synchronize, clock
        self.calls, self.current, self.handles, self.originals = [], None, [], {}

    def start_frame(self):
        self.calls = []

    def before(self, module, args):
        self.current = dict(input_inf_queries=len(args[0]), input_veh_queries=len(args[1]))
        self.synchronize()
        self.started = self.clock()

    def after(self, module, args, output):
        self.synchronize()
        elapsed = (self.clock() - self.started) * 1000.0
        self.current.update(latency_ms=elapsed, output_veh_queries=len(output))
        self.calls.append(self.current)
        self.current = None

    def __enter__(self):
        self.handles = [self.module.register_forward_pre_hook(self.before),
                        self.module.register_forward_hook(self.after)]
        for name in ('_compute_score_matrix', '_query_matching'):
            if not hasattr(self.module, name):
                continue
            original = getattr(self.module, name)
            self.originals[name] = original

            def observe(func, method_name):
                @functools.wraps(func)
                def observed(*args, **kwargs):
                    if self.current is not None:
                        if method_name == '_compute_score_matrix':
                            self.current.update(matrix_veh_queries=int(args[0].shape[0]),
                                                matrix_inf_queries=int(args[1].shape[0]))
                        else:
                            self.current.update(matrix_veh_queries=int(args[1].shape[0]),
                                                matrix_inf_queries=int(args[0].shape[0]),
                                                active_veh_queries=int(args[2].numel()))
                    return func(*args, **kwargs)
                return observed
            setattr(self.module, name, observe(original, name))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        for name, original in self.originals.items():
            setattr(self.module, name, original)


def prediction_snapshot(result, torch, save_values=False):
    first = result[0] if isinstance(result, list) else result
    snapshot = {'token': str(first.get('token', ''))}
    trajectory = first.get('planning', {}).get('result_planning', {}).get('sdc_traj')
    if trajectory is not None:
        snapshot['planning_shape'] = list(trajectory.shape)
        snapshot['planning_finite'] = bool(torch.isfinite(trajectory).all().item())
        if not snapshot['planning_finite']:
            raise RuntimeError('Planning prediction contains NaN or Inf')
        if save_values:
            snapshot['sdc_traj'] = trajectory.detach().float().cpu().tolist()
    if save_values:
        for key in ('boxes_3d', 'scores_3d', 'labels_3d', 'track_scores', 'track_ids'):
            value = first.get(key)
            if hasattr(value, 'tensor'):
                value = value.tensor
            if torch.is_tensor(value):
                snapshot[key] = value.detach().cpu().tolist()
    return snapshot


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    frames = report.get('frames', [])
    if frames:
        with path.with_suffix('.csv').open('w', newline='', encoding='utf-8-sig') as handle:
            fields = ['index', 'warmup', 'latency_ms', 'token', 'fusion_calls']
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in frames:
                writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if k == 'fusion_calls' else row.get(k, '')
                                 for k in fields})


def run(args, report):
    repo = Path(args.repo_root).resolve()
    work_dir = Path(args.work_dir).resolve() if args.work_dir else repo
    config_path, checkpoint_path = Path(args.config).resolve(), Path(args.checkpoint).resolve()
    if not (repo / 'projects' / 'mmdet3d_plugin' / 'datasets' / 'builder.py').is_file():
        raise FileNotFoundError('repo-root must contain the complete projects/mmdet3d_plugin/datasets package')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('Run with one process / one GPU; do not use distributed launch')
    sys.path.insert(0, str(repo))
    os.chdir(str(work_dir))
    report.update(repo_root=str(repo), work_dir=str(work_dir), config=str(config_path),
                  checkpoint=str(checkpoint_path), stage='imports')
    import torch
    import mmcv
    from mmcv import Config, DictAction
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model

    if not torch.cuda.is_available():
        raise RuntimeError('This benchmark requires a CUDA GPU; CPU results must not replace CUDA measurements')
    torch.cuda.set_device(args.device)
    cfg = Config.fromfile(str(config_path))
    if args.cfg_options:
        override_parser = argparse.ArgumentParser()
        override_parser.add_argument('--cfg-options', nargs='+', action=DictAction)
        overrides = override_parser.parse_args(['--cfg-options'] + args.cfg_options).cfg_options
        cfg.merge_from_dict(overrides)
    if cfg.get('custom_imports'):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg.custom_imports)
    importlib.import_module('projects.mmdet3d_plugin')
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from mmdet.apis import set_random_seed
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader
    from projects.mmdet3d_plugin.univ2x.detectors.multi_agent import MultiAgent
    from projects.mmdet3d_plugin.univ2x.fusion_modules.agent_fusion import AgentQueryFusion

    report['baseline_api_compat'] = install_baseline_compat(AgentQueryFusion) if args.baseline_api_compat else []
    set_random_seed(args.seed)
    torch.backends.cudnn.benchmark = cfg.get('cudnn_benchmark', False)
    test_cfg = cfg.data.test.copy()
    if not isinstance(test_cfg, dict):
        raise ValueError('Use one temporal validation dataset, not a list of mixed datasets')
    test_cfg['test_mode'] = True
    if test_cfg.pop('samples_per_gpu', 1) != 1:
        raise ValueError('Temporal latency testing requires samples_per_gpu=1')
    report['stage'] = 'dataset'
    print('Building dataset...', flush=True)
    dataset = build_dataset(test_cfg)
    limit = min(args.frames, len(dataset)) if args.frames else len(dataset)
    if limit <= args.warmup:
        raise ValueError('No measured frames remain after warmup')
    workers = resolve_workers(args.workers, cfg.data)
    report['workers_per_gpu'] = workers
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=workers,
                              dist=False, shuffle=False, seed=args.seed,
                              nonshuffler_sampler=cfg.data.get('nonshuffler_sampler'))
    report.update(dataset_length=len(dataset), frame_limit=limit, stage='model')
    print('Building full MultiAgent model...', flush=True)

    def build_agent(agent_cfg):
        agent_cfg = agent_cfg.copy()
        agent_cfg['train_cfg'] = None
        # Full MultiAgent checkpoint below supplies ALL parameters (strict=True).
        agent_cfg['load_from'] = None
        agent_cfg['pretrained'] = None
        return build_model(agent_cfg, test_cfg=cfg.get('test_cfg'))

    others = {key: build_agent(cfg[key]) for key in cfg if 'model_other_agent' in key}
    model = MultiAgent(build_agent(cfg.model_ego_agent), others)
    if cfg.get('fp16') is not None:
        wrap_fp16_model(model)
    report['stage'] = 'checkpoint'
    print('Loading checkpoint strictly...', flush=True)
    checkpoint = load_checkpoint(model, str(checkpoint_path), map_location='cpu', strict=True)
    model.model_ego_agent.CLASSES = checkpoint.get('meta', {}).get('CLASSES', dataset.CLASSES)
    del checkpoint
    gc.collect()
    fusion = getattr(model.model_ego_agent, 'cross_agent_query_interaction', None)
    if fusion is None:
        raise RuntimeError('No ego cross_agent_query_interaction module found')
    report.update(total_parameters=sum(p.numel() for p in model.parameters()),
                  ego_parameters=sum(p.numel() for p in model.model_ego_agent.parameters()),
                  other_agent_parameters={name: sum(p.numel() for p in getattr(model, name).parameters())
                                          for name in model.other_agent_names},
                  fusion_parameters=sum(p.numel() for p in fusion.parameters()),
                  fusion_class=type(fusion).__name__, sinkhorn_iterations=getattr(fusion, 'num_iters', None),
                  precision='config fp16' if cfg.get('fp16') is not None else 'config default',
                  torch_version=torch.__version__, cuda_version=torch.version.cuda, mmcv_version=mmcv.__version__,
                  cudnn_version=torch.backends.cudnn.version(),
                  cudnn_benchmark=torch.backends.cudnn.benchmark,
                  allow_tf32_matmul=getattr(torch.backends.cuda.matmul, 'allow_tf32', None),
                  allow_tf32_cudnn=getattr(torch.backends.cudnn, 'allow_tf32', None),
                  gpu=torch.cuda.get_device_name(args.device),
                  gpu_memory_bytes=torch.cuda.get_device_properties(args.device).total_memory,
                  cpu=platform.processor(), platform=platform.platform(), python=sys.version,
                  config_sha256=hashlib.sha256(json.dumps(
                      dict(cfg._cfg_dict), sort_keys=True, default=repr).encode('utf-8')).hexdigest(),
                  stage='cuda_model')
    report['source_sha256'] = {}
    for relative in ['projects/mmdet3d_plugin/univ2x/detectors/multi_agent.py',
                     'projects/mmdet3d_plugin/univ2x/detectors/univ2x_track.py',
                     'projects/mmdet3d_plugin/univ2x/fusion_modules/agent_fusion.py',
                     'projects/mmdet3d_plugin/univ2x/fusion_modules/learnable_agent_fusion.py']:
        path = repo / relative
        if path.is_file():
            report['source_sha256'][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    model.eval()
    model = MMDataParallel(model.cuda(args.device), device_ids=[args.device])
    synchronize = lambda: torch.cuda.synchronize(args.device)
    timer = FusionTimer(fusion, synchronize) if args.mode == 'fusion' else None
    if timer:
        timer.__enter__()
    measured = []
    call_count = 0
    report['stage'] = 'forward'
    loop_started = time.perf_counter()
    try:
        for index, data in enumerate(itertools.islice(loader, limit)):
            if timer:
                timer.start_frame()
            synchronize()
            if index == args.warmup:
                torch.cuda.reset_peak_memory_stats(args.device)
            started = time.perf_counter()
            with torch.no_grad():
                result = model(return_loss=False, rescale=True, w_label=args.with_labels, **data)
            synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            calls = list(timer.calls) if timer else []
            if timer:
                elapsed_ms = sum(call['latency_ms'] for call in calls)
            # Snapshot CPU copies and checks occur outside the timed region.
            snapshot = prediction_snapshot(result, torch, args.save_predictions)
            row = dict(index=index, warmup=index < args.warmup, latency_ms=elapsed_ms,
                       token=snapshot['token'], fusion_calls=calls, prediction=snapshot)
            report['frames'].append(row)
            if index >= args.warmup:
                measured.append(elapsed_ms)
                call_count += len(calls)
            del result, data
            if index == 0 or (index + 1) % args.log_interval == 0 or index + 1 == limit:
                report.update(status='running', completed_frames=index + 1,
                              loop_wall_seconds=time.perf_counter() - loop_started,
                              measured_frames_so_far=len(measured))
                write_report(Path(args.out), report)
                print('Frame {}/{}: {:.3f} ms ({}, {})'.format(index + 1, limit, elapsed_ms,
                      args.mode, 'warmup' if index < args.warmup else 'measured'), flush=True)
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(args.device)
        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(args.device)
    finally:
        if timer:
            timer.__exit__(None, None, None)
    if len(report['frames']) != limit:
        raise RuntimeError('Dataloader ended before all requested frames were processed')
    if timer and call_count == 0:
        raise RuntimeError('No fusion calls observed in measured frames; check cooperation configuration')
    report.update(status='completed', stage='finished', statistics=summarize(measured),
                  measured_fusion_calls=call_count if timer else None)
    print(json.dumps(report['statistics'], indent=2), flush=True)


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.out).resolve()
    args.out = str(output)
    args.config = str(Path(args.config).resolve())
    args.checkpoint = str(Path(args.checkpoint).resolve())
    report = dict(status='started', mode=args.mode, smoke_test=args.smoke,
                  cuda_launch_blocking=os.environ.get('CUDA_LAUNCH_BLOCKING', 'unset'),
                  args=vars(args).copy(), frames=[], statistics=None,
                  scope=('full MultiAgent call, infrastructure then ego, including wrapper input transfer; '
                         'excludes dataloader fetch, final accuracy metrics, result export, and network transport'
                         if args.mode == 'total' else
                         'ego cross_agent_query_interaction forward; per-frame sum; '
                         'does not include other fusion modules or end-to-end latency'),
                  memory_scope='whole benchmark process PyTorch CUDA allocator peak after warmup; not module-only memory')
    write_report(output, report)
    try:
        run(args, report)
        code = 0
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc())
        traceback.print_exc()
        code = 1
    write_report(output, report)
    print('Report:', str(output), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
