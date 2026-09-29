## ✅ 运行命令速查表

### 📍 Step 1: Clean Sanity Check (无噪声验证)

```bash
cd /root/autodl-tmp/UniV2X-zq/UniV2X

PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  projects/configs_e2e_univ2x/univ2x_coop_e2e.py \
  ckpts/uniV2X.pth \
  --launcher pytorch --eval bbox
```

---

### 📍 Step 2: 8组噪声实验 (4个group × 2个method)

#### **Group 1: t=0.2m, r=1.0°**
```bash
export POSE_NOISE_T=0.2 POSE_NOISE_R=1.0 POSE_NOISE_MODE=gaussian POSE_NOISE_SCOPE=frame

# Baseline
PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  projects/configs_e2e_univ2x/univ2x_coop_e2e.py \
  ckpts/uniV2X.pth \
  --launcher pytorch --eval bbox --show-dir test/robustness_eval/g1_baseline

# SQSA
PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  projects/configs_e2e_univ2x/univ2x_ablation_wo_complement_cont_from600.py \
  ckpts/SQSA.pth \
  --launcher pytorch --eval bbox --show-dir test/robustness_eval/g1_sqsa
```

---

#### **Group 2: t=0.2m, r=2.5°**
```bash
export POSE_NOISE_T=0.2 POSE_NOISE_R=2.5 POSE_NOISE_MODE=gaussian POSE_NOISE_SCOPE=frame

# Baseline
PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  projects/configs_e2e_univ2x/univ2x_coop_e2e.py \
  ckpts/uniV2X.pth \
  --launcher pytorch --eval bbox --show-dir test/robustness_eval/g2_baseline

# SQSA
PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  projects/configs_e2e_univ2x/univ2x_ablation_wo_complement_cont_from600.py \
  ckpts/SQSA.pth \
  --launcher pytorch --eval bbox --show-dir test/robustness_eval/g2_sqsa
```

---

#### **Group 3: t=0.5m, r=1.0°**
```bash
export POSE_NOISE_T=0.5 POSE_NOISE_R=1.0 POSE_NOISE_MODE=gaussian POSE_NOISE_SCOPE=frame

# Baseline
PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  projects/configs_e2e_univ2x/univ2x_coop_e2e.py \
  ckpts/uniV2X.pth \
  --launcher pytorch --eval bbox --show-dir test/robustness_eval/g3_baseline

# SQSA
PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  projects/configs_e2e_univ2x/univ2x_ablation_wo_complement_cont_from600.py \
  ckpts/SQSA.pth \
  --launcher pytorch --eval bbox --show-dir test/robustness_eval/g3_sqsa
```

---

#### **Group 4: t=0.5m, r=2.5° (最大误差)**
```bash
export POSE_NOISE_T=0.5 POSE_NOISE_R=2.5 POSE_NOISE_MODE=gaussian POSE_NOISE_SCOPE=frame

# Baseline
PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  projects/configs_e2e_univ2x/univ2x_coop_e2e.py \
  ckpts/uniV2X.pth \
  --launcher pytorch --eval bbox --show-dir test/robustness_eval/g4_baseline

# SQSA
PYTHONPATH=".:$PYTHONPATH" python tools/test.py \
  projects/configs_e2e_univ2x/univ2x_ablation_wo_complement_cont_from600.py \
  ckpts/SQSA.pth \
  --launcher pytorch --eval bbox --show-dir test/robustness_eval/g4_sqsa
```

---

### 📊 提取结果

```bash
python analysis_tools/extract_robustness_metrics.py test/robustness_eval/
```

---

## 📝 说明

| 参数 | 说明 |
|------|------|
| `POSE_NOISE_T` | 平移误差标准差 (m) |
| `POSE_NOISE_R` | 航向角误差标准差 (°) |
| `POSE_NOISE_MODE` | gaussian (正态分布) |
| `POSE_NOISE_SCOPE` | frame (逐帧独立采样) |
| `--show-dir` | 结果保存目录 |

所有命令都已准备好，**复制粘贴即可运行** ✅
