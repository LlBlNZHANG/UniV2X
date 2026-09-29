import os
import zlib

import numpy as np


class PoseNoiseInjector:
    """Inject synthetic localization / pose error into the veh-inf relative transform.

    Inference-time robustness evaluation only. The perturbation is applied to the
    *believed* relative pose right before cross-agent query alignment, so both
    AgentQueryFusion (UniV2X) and LearnableAgentQueryFusion (SQSA) see exactly the
    same misalignment for a given (sample, noise level) pair -- the noise is drawn
    from an RNG seeded by the sample key, never from the global stream.

    Configured through env vars, following the FUSION_GAMMA convention:
        POSE_NOISE_T      translation std / half-width, meters      (default 0.0)
        POSE_NOISE_R      heading std / half-width, degrees         (default 0.0)
        POSE_NOISE_MODE   'gaussian' | 'uniform'                    (default gaussian)
        POSE_NOISE_SCOPE  'frame' (i.i.d. per frame) | 'sequence'   (default frame)
                          'sequence' holds one constant bias per scene
        POSE_NOISE_SEED   base seed                                 (default 2026)
    """

    def __init__(self, trans_std=0.0, yaw_std_deg=0.0, mode='gaussian',
                 scope='frame', seed=2026):
        self.trans_std = float(trans_std)
        self.yaw_std_deg = float(yaw_std_deg)
        self.mode = mode
        self.scope = scope
        self.seed = int(seed)

        if self.mode not in ('gaussian', 'uniform'):
            raise ValueError(f'unknown POSE_NOISE_MODE: {self.mode}')
        if self.scope not in ('frame', 'sequence'):
            raise ValueError(f'unknown POSE_NOISE_SCOPE: {self.scope}')

    @classmethod
    def from_env(cls):
        return cls(
            trans_std=os.environ.get('POSE_NOISE_T', 0.0),
            yaw_std_deg=os.environ.get('POSE_NOISE_R', 0.0),
            mode=os.environ.get('POSE_NOISE_MODE', 'gaussian'),
            scope=os.environ.get('POSE_NOISE_SCOPE', 'frame'),
            seed=os.environ.get('POSE_NOISE_SEED', 2026),
        )

    @property
    def enabled(self):
        return self.trans_std > 0.0 or self.yaw_std_deg > 0.0

    def describe(self):
        if not self.enabled:
            return 'pose noise: DISABLED (clean)'
        return (f'pose noise: t_std={self.trans_std}m r_std={self.yaw_std_deg}deg '
                f'mode={self.mode} scope={self.scope} seed={self.seed}')

    def _sample_delta(self, key):
        # crc32 rather than hash(): hash() is salted per process, which would break
        # reproducibility across the two method arms.
        digest = zlib.crc32(f'{self.seed}|{key}'.encode('utf-8'))
        rng = np.random.default_rng(digest)
        if self.mode == 'uniform':
            dx, dy = rng.uniform(-self.trans_std, self.trans_std, size=2)
            dyaw = rng.uniform(-self.yaw_std_deg, self.yaw_std_deg)
        else:
            dx, dy = rng.normal(0.0, self.trans_std, size=2)
            dyaw = rng.normal(0.0, self.yaw_std_deg)
        return float(dx), float(dy), float(np.deg2rad(dyaw))

    def perturb(self, ego2other_rt, key):
        """Return a copy of ego2other_rt carrying a rigid pose error.

        ego2other_rt is the veh->inf homogeneous matrix stored row-vector style
        (the dataset transposes it), and the fusion modules recover the inf->veh
        transform as inv(ego2other_rt[0].T). Writing M = ego2other_rt[0].T for the
        column-vector veh->inf matrix, we want the *perceived* inf->veh transform
        to pick up a rigid error dT applied in the vehicle frame:

            T_i2v_noisy = dT @ T_i2v      with dT = [[R(dyaw), t], [0, 1]]

        so the matrix we must hand back is

            M_noisy = (dT @ M^-1)^-1 = M @ dT^-1

        which rotates every infrastructure query by dyaw about the vehicle origin
        and shifts it by (dx, dy) -- i.e. the vehicle's belief about where the
        infrastructure sits is wrong by exactly that rigid offset.
        """
        if not self.enabled:
            return ego2other_rt

        dx, dy, dyaw = self._sample_delta(key)

        M = ego2other_rt[0].detach().cpu().numpy().astype(np.float64).T

        c, s = np.cos(dyaw), np.sin(dyaw)
        R = np.array([[c, -s, 0.0],
                      [s, c, 0.0],
                      [0.0, 0.0, 1.0]])
        t = np.array([dx, dy, 0.0])

        dT_inv = np.eye(4)
        dT_inv[:3, :3] = R.T
        dT_inv[:3, 3] = -R.T @ t

        M_noisy = M @ dT_inv

        out = ego2other_rt.clone()
        out[0] = ego2other_rt.new_tensor(M_noisy.T)
        return out
