# 位姿误差鲁棒性实验：使用指南

## 代码修改概览

已完成的修改：

### 1. **PoseNoiseInjector** (`projects/mmdet3d_plugin/univ2x/fusion_modules/pose_noise.py`)
- 在**推理时**注入合成的定位/位姿误差到 veh-inf 相对变换
- 环境变量配置：
  - `POSE_NOISE_T`: 平移误差标准差（米）
  - `POSE_NOISE_R`: 航向角误差标准差（度）
  - `POSE_NOISE_MODE`: 'gaussian' | 'uniform'（默认gaussian）
  - `POSE_NOISE_SCOPE`: 'frame'（每帧i.i.d.）| 'sequence'（场景常数bias）
  - `POSE_NOISE_SEED`: 基础种子（默认2026）

### 2. **整合到 UniV2XTrack 检测器** (`projects/mmdet3d_plugin/univ2x/detectors/univ2x_track.py`)
- `__init__`: 创建 `self.pose_noise` 实例
- `_pose_noise_key()`: 生成稳定的采样key，确保两个方法（UniV2X+SQSA）拿到相同噪声
- 两个融合点（line ~522 和 ~832）：在调用 `cross_agent_query_interaction()` 前扰动 `ego2other_rt`

### 3. **设计特性**
- ✅ **确定性**：同一帧/场景总是产生相同噪声（crc32 seeding）
- ✅ **公平对比**：两个方法看到完全相同的扰动
- ✅ **严格数学**：注入的偏差是严格的刚体变换（旋转+平移）
- ✅ **零开销**：禁用时完全无操作，无性能损失

---

## 使用场景

### 场景A：Clean（无噪声）
```bash
# 无需设置任何环保变量，默认disabled
PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  <config.py> <checkpoint.pth> \
  --launcher pytorch --eval bbox
```

### 场景B：单级噪声测试
```bash
# 测试 t_std=0.3m, r_std=1.5°
export POSE_NOISE_T=0.3
export POSE_NOISE_R=1.5
export POSE_NOISE_MODE=gaussian
export POSE_NOISE_SCOPE=frame

PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  <config.py> <checkpoint.pth> \
  --launcher pytorch --eval bbox
```

### 场景C：批量8组噪声组合
见下方 `run_robustness_sweep.sh`

---

## 脚本模板

### 关键脚本已准备：
1. **run_sanity_check.sh** - 清洁检查（无噪声）
2. **run_robustness_sweep.sh** - 8组噪声扫描（待补充）

---

## 下一步（当您有配置文件后）

```bash
# 1. 验证代码能运行（clean）
bash run_sanity_check.sh

# 2. 运行完整实验（8组）
bash run_robustness_sweep.sh
```

---

## 技术细节：噪声注入数学

观察到：融合模块在 line 223/153 计算 `calib_inf2veh = inv(ego2other_rt[0].T)`

我们的方案：在调用融合前，扰动 ego2other_rt，使得融合看到带误差的变换：

$$T_{i2v}^{noisy} = \Delta T \cdot T_{i2v}$$

其中 $\Delta T = \begin{bmatrix} R(\Delta\psi) & \mathbf{t} \\ \mathbf{0} & 1 \end{bmatrix}$

这样**两个方法都看到完全相同的空间对齐误差**，可以公平对比鲁棒性。

---

## 验证清单

- [x] PoseNoiseInjector 单元测试通过（数学/确定性/独立性）
- [x] 导入无错误
- [x] 禁用时严格无操作
- [ ] 与实际配置运行（等待您的配置文件）
- [ ] 8组噪声评估完成（待启动）

---

## 环境变量快速参考

| 变量 | 默认 | 说明 |
|------|------|------|
| POSE_NOISE_T | 0.0 | 平移误差 (m) |
| POSE_NOISE_R | 0.0 | 航向角误差 (deg) |
| POSE_NOISE_MODE | gaussian | gaussian \| uniform |
| POSE_NOISE_SCOPE | frame | frame \| sequence |
| POSE_NOISE_SEED | 2026 | RNG种子 |

