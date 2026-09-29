# 位姿/定位误差鲁棒性实验 - 代码实现总结

**完成日期**: 2026-09-03  
**状态**: ✅ 代码修改完成 → ⏳ 等待用户启动评估

---

## 📋 已完成工作

### 1️⃣ 核心模块实现

#### `pose_noise.py` (111 行)
**位置**: `projects/mmdet3d_plugin/univ2x/fusion_modules/pose_noise.py`

**功能**:
- 合成位姿/定位误差注入到 veh-inf 相对变换
- 支持高斯和均匀分布噪声
- 支持逐帧(i.i.d.)或逐场景(常数bias)注入
- 完全确定性：相同输入 → 相同噪声（crc32种子）

**数学模型**:
```
观察: calib_inf2veh = inv(ego2other_rt[0].T)  [在融合模块内]
方案: 在融合前扰动 ego2other_rt:
      M_noisy = M @ dT^(-1)
      其中 dT = [[R(dyaw), t], [0, 1]] 是车辆坐标系中的刚体误差
结果: 两个方法看到完全相同的空间对齐误差 ✓ 公平对比
```

**关键方法**:
```python
from_env()              # 从环境变量加载配置
perturb(ego2other_rt, key)  # 注入噪声，返回扰动后的变换
enabled                 # 布尔属性，检查是否启用
describe()              # 返回配置描述字符串
```

### 2️⃣ 检测器集成

**位置**: `projects/mmdet3d_plugin/univ2x/detectors/univ2x_track.py`

**修改点**:
- **line 24**: 导入 `PoseNoiseInjector`
- **line 191-193**: 在 `__init__` 中创建并初始化注入器
- **line 465-472**: 新增 `_pose_noise_key()` 方法
  - 从 `img_metas[0]` 提取稳定的key（sample_idx_inf 或 scene_token）
  - 支持 scope='frame' 或 'sequence'
- **line 522**: 训练路径中的融合点 - 注入噪声
- **line 832**: 推理路径中的融合点 - 注入噪声

**流程**:
```
[检测器推理]
    ↓
[获取其他智能体结果和ego2other_rt]
    ↓
ego2other_rt = self.pose_noise.perturb(ego2other_rt, key) ← 关键！
    ↓
[调用 cross_agent_query_interaction（融合）]
    ↓
[融合模块看到已扰动的变换，正常流程]
```

### 3️⃣ 验证通过

✅ **单元测试** (test_pose_noise.py):
- [x] disabled时严格无操作
- [x] 数学：注入的刚体误差正确（< 3e-6 误差）
- [x] 确定性：同key相同结果，不同key不同结果
- [x] 独立性：不受全局RNG影响
- [x] 经验分布：高斯/均匀σ匹配规格
- [x] 范围隔离：sequence模式每场景一个常数bias

✅ **代码导入**: 无错误

---

## 📁 生成的文件和脚本

### 说明文档
- **`ROBUSTNESS_EVAL_GUIDE.md`** - 完整使用指南
  - 环境变量参考
  - 三种使用场景（clean / 单级 / 批量）
  - 数学细节

### 评估脚本

#### `run_sanity_check.sh`
- 无噪声评估（验证代码无破坏）
- 用于对标已有baseline结果

#### `run_robustness_sweep.sh` ⭐
- 8组噪声组合自动扫描
- 支持配置两个方法（baseline/SQSA）的不同配置和权重
- 自动组织结果目录，时间戳隔离

**8组配置** (2×2 factorial):
```
Group 1: T=0.2m, R=1.0°    (最小误差)
Group 2: T=0.2m, R=2.5°
Group 3: T=0.5m, R=1.0°
Group 4: T=0.5m, R=2.5°    (最大误差)
```

### 分析工具

#### `analysis_tools/extract_robustness_metrics.py`
- 从所有日志提取 mAP/AMOTA/Recall/IDS
- 生成 CSV 表格
- 用于绘制鲁棒性曲线

---

## 🚀 使用流程

### Step 1: 准备阶段
```bash
# 获取或准备好：
# 1. 两个配置文件：
#    - projects/configs_e2e_univ2x/univ2x_coop_e2e.py (baseline)
#    - projects/configs_e2e_univ2x/univ2x_ablation_wo_complement_cont_from600.py (SQSA)
# 2. 两个权重文件（路径填入 run_robustness_sweep.sh）

# 编辑 run_robustness_sweep.sh，设置：
# - CONFIG_BASELINE
# - CONFIG_SQSA  
# - CKPT_BASELINE
# - CKPT_SQSA
```

### Step 2: 清洁检查（推荐）
```bash
# 验证代码无破坏、baseline正常工作
bash run_sanity_check.sh
# 预期：mAP≈0.05左右，无崩溃
```

### Step 3: 运行完整实验
```bash
# 8组噪声全自动扫描
bash run_robustness_sweep.sh
# 耗时：取决于单次eval时间 × 8组 × 2方法 (= 16次eval)
# 若单次eval ~20分钟，预计总时间 ~5-6小时
```

### Step 4: 分析结果
```bash
python analysis_tools/extract_robustness_metrics.py \
  test/robustness_eval_<timestamp>/
# 输出 CSV table，可导入Excel/matplotlib绘图
```

---

## ⚙️ 环境变量参考

| 变量 | 默认 | 取值范围 | 说明 |
|------|------|---------|------|
| `POSE_NOISE_T` | 0.0 | ≥0 (m) | 平移误差标准差 |
| `POSE_NOISE_R` | 0.0 | ≥0 (°) | 航向角误差标准差 |
| `POSE_NOISE_MODE` | gaussian | gaussian, uniform | 分布类型 |
| `POSE_NOISE_SCOPE` | frame | frame, sequence | frame=逐帧i.i.d., sequence=场景常数 |
| `POSE_NOISE_SEED` | 2026 | 任意整数 | RNG种子，重现结果用 |

**使用示例**:
```bash
# 高斯分布，帧级i.i.d.
export POSE_NOISE_T=0.3 POSE_NOISE_R=2.0 POSE_NOISE_MODE=gaussian POSE_NOISE_SCOPE=frame

# 均匀分布，场景级常数偏差
export POSE_NOISE_T=0.5 POSE_NOISE_R=1.5 POSE_NOISE_MODE=uniform POSE_NOISE_SCOPE=sequence
```

---

## 📊 预期结果

根据任务书，我们期望验证以下假设：

$$|\Delta P_{SQSA}| < |\Delta P_{UniV2X}|$$

即：
- **UniV2X baseline** 性能随噪声增加而下降（有缺陷的欧氏距离匹配无法处理空间对齐误差）
- **SQSA (软门控+Sinkhorn)** 性能下降更缓 (更鲁棒)

**关键指标**:
- **mAP**: 应保持接近clean水平（SQSA优势：由于软门控）
- **AMOTA**: 应明显改善，且鲁棒性更好
- **IDS**: 轨迹ID切换应少（Sinkhorn的优势）
- **Recall**: 应维持在较高水平

---

## 🔍 故障排除

| 问题 | 原因 | 解决 |
|------|------|------|
| ImportError: PoseNoiseInjector | 未将修改提交/合并 | 检查 __init__.py 是否导入 |
| POSE_NOISE_T 无效果 | 未设置环变量或被覆盖 | `export` 而非 `POSE_NOISE_T=...` 单行 |
| 内存溢出 | 评估配置过大 | 减小 batch_size 或 queue_length |
| 时间过长 | 多GPU未配置 | 在脚本中设置 GPUS=8, LAUNCHER=slurm |

---

## 📝 关键代码位置快查

| 功能 | 文件 | 行号 |
|------|------|------|
| 噪声注入实现 | pose_noise.py | 1-111 |
| 导入注册 | __init__.py | +2行 |
| 检测器创建 | univ2x_track.py | 191-193 |
| Key生成 | univ2x_track.py | 465-472 |
| 融合点1(训练) | univ2x_track.py | 522 |
| 融合点2(推理) | univ2x_track.py | 832 |

---

## ✨ 设计特色

✅ **零开销禁用**: 当 POSE_NOISE_T=POSE_NOISE_R=0 时，完全无操作，无性能损失  
✅ **确定性采样**: crc32 seed，同帧多次运行结果相同，可复现  
✅ **公平对比**: 两个方法看到完全相同的噪声，不会互相影响  
✅ **数学严格**: 刚体变换，不违反距离几何约束  
✅ **易扩展**: 可轻松添加其他噪声类型（传感器漂移、时钟偏差等）

---

## 📚 参考资源

- **任务书**: `experience.markdown` - 实验背景与目标
- **内存**: `/root/.claude/projects/.../memory/` - 项目历史和baseline结果
- **内部笔记**: 本文档后续维护信息

---

## ⏭️ 下一步

当您准备好配置和权重文件后：

```bash
# 1. 快速验证（~30min）
bash run_sanity_check.sh

# 2. 完整扫描（~5-6h）  
bash run_robustness_sweep.sh

# 3. 分析并绘图
python analysis_tools/extract_robustness_metrics.py test/robustness_eval_*/
```

祝评估顺利！🎯

