# 任务书 01：注意力融合替代 Sinkhorn 关联基线

**实验名称：Attention-MF（多因素注意力融合）。**

**任务要求：在当前 SQSA 项目中新增一个可独立训练、评估的注意力融合分支。保持现有 SQSA 方法及已有权重的计算行为，复用其评分网络、融合网络和辅助监督，仅替换实际用于特征融合的关联矩阵。**

日期：2026-11-15。本文为待实施任务书，不代表代码已修改或实验已完成。

**执行环境：服务器。算法实现以服务器当前项目中的 SQSA 代码为准；训练协议统一继承服务器已有的 UniV2X 1700 iter 对齐训练配置。**

**当前授权阶段：允许代码实现和配置准备，训练与评估由用户手动启动。**实施者可以修改两个新基线所需的代码、配置、启动脚本和说明，执行不占用 GPU 的语法及静态检查；轻量 CPU 单元检查仅在无需加载模型权重、不启动训练/评估、不影响现有任务的情况下执行。不得自动启动训练、冒烟训练、评估、GPU 测试或后台排队任务，不停止或重启服务器正在运行的实验，也不修改正在运行实验所依赖的环境。提交训练和评估命令供用户手动执行。

**工作优先级：先完成 Attention-MF 与 Hungarian-MF 的基线对比。**当前先交付两个新基线的代码、静态验证、1700 iter 对齐配置和手动训练/评估命令。后续训练和评估由用户启动。已有 wo_sinkhorn、wo_gate、wo_complement 的配置修复与重跑延期，单独列为后续任务，不作为新基线实施的前置条件，也不自动加入本次工作范围。

本次对比使用可追溯的 UniV2X baseline、SQSA 主结果与两个新基线结果。开关未生效的三条历史消融记录保留归档，重跑验证前不作为模块贡献证据；原消融表及对应贡献解释暂不用于论文结论。

## 一、目标和实验口径

当前 SQSA 基于 UniV2X，在 V2X-Seq-SPD 上进行跨智能体 Query 关联与融合。本任务新增“带未匹配选项的行注意力”基线，检验 SQSA 的 Sinkhorn 分配方式，相比共享评分网络的行 Softmax 聚合是否有效。

注意力本身也是软聚合，因此本实验不能单独证明“软匹配优于硬匹配”；该问题由另一份 Hungarian-MF 任务书回答。

主实验采用以下明确口径：

| 项目 | SQSA 参照 | Attention-MF |
|---|---|---|
| Query 生成、坐标变换、筛选 | 现有实现 | 相同 |
| 外观、几何、置信度评分 | 现有实现 | 相同结构 |
| 实际参与融合的矩阵 | 现有 Sinkhorn 输出 | 带 null 的行 Softmax |
| 融合 MLP、门控和补全规则 | 现有实现 | 相同规则和超参数 |
| 训练辅助监督 | 现有 SQSA 辅助损失 | 复用相同辅助损失 |
| 推理阶段是否调用 Sinkhorn | 是 | 否 |

**辅助损失的 Sinkhorn 训练分支仍然保留，但其矩阵不能参与 Attention-MF 的特征融合、门控、补全或推理。**这是保留 SQSA 训练定义的受控替代方案。论文中必须披露，名称不能写成“训练和推理完全无 Sinkhorn”。

“相同网络”指结构、参数规模和对应初始化相同；各方法独立训练后权重允许不同。

## 二、输入材料和开始条件

### 2.1 实施代码与训练依据

在服务器当前项目中执行开发、测试、训练和评估。服务器代码与此前本地检查版本结构相近，实施时读取服务器当前文件，保持当前 SQSA 算法定义和已有分支行为。不得覆盖为本地副本，或要求与此前本地文件 hash 完全一致。

使用以下路径标识，实施者在服务器上定位后填入真实绝对路径；这些标识不是已经确认的服务器路径：

| 标识 | 输入材料 | 用途 |
|---|---|---|
| `SERVER_REPO` | 服务器当前 UniV2X/SQSA 项目根目录 | 代码实施位置 |
| `UNIV2X_1700_CFG` | 服务器已有的 UniV2X 1700 iter 对齐训练配置及其继承文件 | 两个新基线共同的训练协议来源 |
| `UNIV2X_1700_LOG` | 与该配置对应的已有训练日志或运行记录 | 核对实际步数、学习率、冻结策略及选模规则 |
| `INIT_CKPT` | 该 UniV2X 对齐实验开始时使用的初始权重 | 两个新基线独立训练的共同初始化来源 |
| `DATA_ROOT` | 服务器已有数据、标注、split 和路端 Query 缓存路径（若使用缓存） | 复用相同数据输入 |
| `SQSA_CKPT` | 当前 SQSA 已有权重及对应评估配置 | SQSA 行为回归和结果参照 |

**训练依据已经明确：使用服务器的 UniV2X 1700 iter 对齐配置。不得再从本地 SQSA 历史 Stage 文档推导另一套日程。**

算法结构、匹配损失及 gate/complement 定义继续依据当前 SQSA；优化器、学习率、冻结计划、训练步数、batch、数据和评估日程依据 `UNIV2X_1700_CFG`。这两个来源分别约束方法定义与训练协议。

### 2.2 服务器上的主要文件

在 `SERVER_REPO` 下定位以下文件，归档时记录其真实绝对路径；以下仅为仓库内定位后缀：

- `projects/mmdet3d_plugin/univ2x/fusion_modules/learnable_agent_fusion.py`
- `projects/mmdet3d_plugin/univ2x/detectors/univ2x_track.py`
- `tools/train.py` 及实际训练、评估启动脚本
- `UNIV2X_1700_CFG` 对应的训练配置和全部继承文件

若服务器目录或类名略有不同，按实际调用关系定位等价实现，保持功能一致。此前本地副本的文件缺失情况不作为本任务的开始条件。

### 2.3 开始条件

1. 可以解析服务器的 `UNIV2X_1700_CFG`，并保存完整展开配置和原始启动命令。
2. 确认该对齐实验的总训练预算为 **1700 个 optimizer steps**；若包含多个阶段，其累计步数为 1700。
3. 数据、初始权重及所需缓存可读取，服务器当前训练环境能够加载项目。
4. 建立 Attention 独立配置和输出目录，保留服务器原有 UniV2X/SQSA 配置与结果。
5. 记录实际服务器代码版本、初始权重来源、优化器参数组、seed 和评估规则。若已有 SQSA 结果与此训练协议存在差异，记录差异，不自动修改或重训 SQSA。

已有 wo_sinkhorn 分支只有满足本任务规定的 null、温度、辅助监督及配置生效要求，才能作为实现基础；不能仅改文件名即视为完成基线。

## 三、代码改动要求

### 3.1 分支接口及兼容性

在 LearnableAgentQueryFusion 增加显式关联模式，通过 UniV2XTrack 透传。建议新增配置字段 `fusion_assoc_type`，选项为 `sqsa`、`attention_mf`、`hungarian_mf`。

- 新字段未配置时，严格保留原有 `use_sinkhorn`/消融开关语义。
- 显式配置时，由新字段决定关联方式；旧开关若冲突应报错，不得静默选择。
- 保持 SQSA 已有 state_dict 键名和参数张量形状。不得为本基线扩大网络宽度或深度。
- 当前训练入口读取 `cfg.model_ego_agent`，新配置必须作用于该节点，不能只写 `model=dict(...)`。
- 启动日志必须打印最终关联模式、辅助损失模式、gate/complement、温度、gamma 和补全阈值。

示意配置（字段需由实现者新增后才可使用）：

```python
model_ego_agent = dict(
    use_learnable_fusion=True,
    fusion_assoc_type='attention_mf',
    fusion_aux_mode='sqsa_reference',
    ablation_use_gate=True,
    ablation_use_complement=True,
    match_loss_weight=0.05,
)
```

本次两项基线的 `match_loss_weight` 固定为 **0.05**，作为主比较协议，而非过渡值。不等待正在运行的 lambda 敏感性实验来决定此值，也不自动随其结果改变。gate/complement 等其他方法超参数仍按当前 SQSA 参照定义，启动日志须记录实际值。

只读核对既有 SQSA 主结果实际使用的 lambda：只有其确为 0.05 且辅助监督有效时，才称为同权重监督比较；若不符，先明确记录和澄清，不能把代码默认值当作已训练模型的实际设置。

若未来采用不同 lambda，保留 0.05 的完整主比较表；新 lambda 的结果另列，或对受影响方法补齐相同 lambda 的实验。仅在备注中记录权重差异，不能使混用不同 lambda 的结果成为严格同监督比较。此处“不等待 lambda 选值”不构成启动服务器实验的授权。

### 3.1.1 Stage 1 开关与参数继承（已明确）

Attention-MF 和 Hungarian-MF 从 Stage 1 起均设置 `use_learnable_fusion=True`，分别启用自己的关联模式，并在后续阶段持续保持。评分投影、geo_mlp、fusion_mlp、temperature、dustbin_score 从 Stage 1 就进入相应训练路径；原始 UniV2X 参照的 `use_learnable_fusion=False` 保持原样。

“对齐 UniV2X 训练”约束总计 1700 iter 的阶段边界、数据、batch、优化器和调度等共同协议，不要求复制其原始融合结构开关。这项结构差异属于本任务明确规定的变更，应列入配置 diff。

仅打开开关不代表参数已训练。正式执行前验证新增参数的 requires_grad、优化器参数组、实际 LR 和梯度；使用对齐配置中的融合参数组规则。若原规则使整个新融合模块在 Stage 1 的有效 LR 为零，报告具体冲突及建议映射，不静默使用其他模块的 LR 或另定学习率。

Stage 1 从共同初始权重开始；Stage 2 加载本方法自己的 Stage 1 参数，后续阶段同理，不重新初始化上述融合参数。阶段 checkpoint 加载时，原本已存在的融合参数若缺失或形状不符，应报错定位，不能当作正常新参数放过。

### 3.2 复用多因素评分

直接调用现有 `_compute_score_matrix()`，保持：

`S_ij = dot(Wq f_i, Wk f_j) / sqrt(C) + geo_mlp(dx, dy, dz, distance, inf_score_j) + log(veh_score_i) + log(inf_score_j)`。

不额外加入仅本基线可用的类别、速度、标注信息，不增加 MultiheadAttention、FFN 或 value 投影层。value 采用现有对齐后的 infrastructure query 内容特征。

### 3.3 注意力计算

设 S 为 `[Nv, Ni]`，alpha 使用现有 `dustbin_score`，tau 使用现有 `softplus(temperature) + 0.03`：

```python
# 核心算法示意，需补全空集合分支和类型处理。
tau = F.softplus(self.temperature) + 0.03
null_logits = self.dustbin_score.expand(Nv, 1)
logits = torch.cat([S, null_logits], dim=1) / tau
A_full = F.softmax(logits.float(), dim=1)
M_fuse = A_full[:, :Ni]
```

要求：

1. softmax 只沿路端候选维度执行，不做列归一化。
2. 真实候选和 null 一起竞争；真实列的行和不大于 1。
3. null value 为零，保留对应概率质量；不重新归一化真实列。
4. 数值稳定计算可使用 FP32，但矩阵乘法前须对齐特征 dtype。
5. 未添加新的几何过滤阈值；保留原有候选筛选。

### 3.4 保留融合、门控、补全

```python
inf_fused = M_fuse @ inf_feat
gate = M_fuse.max(dim=1).values.unsqueeze(-1)
delta = self.fusion_mlp(torch.cat([veh_feat, inf_fused], dim=-1))
new_veh_feat = veh_feat + gate.pow(gamma) * delta
```

gate 关闭时仍遵循原有开关规则。query 内容/位置部分的写回范围与原实现一致。

基础设施 query 是否已被接收，继续使用 `M_fuse[:, j].max() > complement_thr`，之后调用原有 `_query_complementation()`。不额外降低 Attention 的补全预算，也不额外增加目标。

默认 gamma、阈值、开关与 SQSA 实际实验一致。记录补全前后数量以及 gate 分布，检查关联矩阵尺度引发的差异。

## 四、训练监督：保持 SQSA 定义

本任务不要求把 SQSA 的 BCE 改为交叉熵，也不修正 SQSA 的 Sinkhorn 方程。

训练时，独立计算与 SQSA 相同的辅助分支：

```python
if self.training and self.match_loss_weight > 0:
    _, M_aux_aug = self._dustbin_sinkhorn(S)
    raw_aux = self.compute_matching_loss(
        M_aux_aug, veh_ref_pts, inf_ref_pts, veh_scores, inf_scores)
    weighted_aux = self.match_loss_weight * raw_aux
```

使用相同 S，不能 detach。M_aux_aug 仅用于损失，M_fuse 才能用于实际融合。权重只乘一次，沿既有路径加入总 loss。

必须动态验证 `_match_loss` 没有在 Instances 筛选或重建中丢失，且最终优化器确实使用该项。若实际 SQSA 训练没有有效辅助损失，则先记录参照差异，不能仅给 Attention 新增监督后称为完全对齐。需明确选择“对齐实际无辅助监督”或补充对照，不得静默更改参照。

现有辅助标签生成代码是按距离排序的贪心规则，不能在论文中描述为真实 Hungarian 标签；本任务不单独改这套规则。发现公共缺陷应记录为独立问题，不夹带到基线改动中。

推理模式不得调用 `_dustbin_sinkhorn()`；通过 mock/调用计数验收。

## 五、训练实施步骤

1. **读取训练基准。**读取服务器已有的 `UNIV2X_1700_CFG` 和对应日志；在其基础上生成 Attention 配置，继承相同的数据和训练日程。
2. **兼容回归。**在同一 checkpoint、固定输入、eval 模式下，对比新增分支代码前后的 SQSA 输出。算法、权重、Query 输出和评估结果应在预先声明的数值容差内一致。
3. **冒烟训练。**用独立临时输出运行 10–20 个 optimizer steps，核对分支、非零梯度、有限损失以及补全数量；正式训练从规定初始状态重新开始。
4. **对齐初始化。**从该 UniV2X 对齐实验开始时使用的 `INIT_CKPT` 初始化。新增评分器和融合参数采用当前 SQSA 的初始化规则，两个新基线使用对应 seed 下相同初始化；记录允许的新增参数键和 checkpoint 加载结果。
5. **训练至 1700 iter。**按 `UNIV2X_1700_CFG` 的优化器、学习率和冻结日程完成总计 1700 个 optimizer steps。若其本身分阶段，则沿用相同阶段边界，阶段之间仅衔接 Attention 自己的 checkpoint，明确 load_from/resume_from 的语义。
6. **按相同规则评估。**保存并评估累计第 1700 步 checkpoint。主结果选模规则沿用该 UniV2X 对齐实验；若其报告验证最优模型，使用相同验证频率和选择标准，同时单列第 1700 步结果。

必须与 UniV2X 1700 iter 对齐配置保持一致的项目：

| 项目 | 要求 |
|---|---|
| 训练预算 | 总计 1700 个 optimizer steps，按真实累计计数核对 |
| 优化器与调度器 | 类型、base LR、weight decay、warmup、衰减曲线及恢复状态一致 |
| 冻结与参数组 | backbone、bbox head、其他任务头的计划一致；新增关联参数归入对应融合参数组，沿用该组 LR 倍率并记录 |
| 数据与 batch | split、预处理、序列长度、路端输入、global batch 和梯度累积设置一致 |
| 随机性 | 对应 seed 和数据顺序按同一规则设置 |
| 保存与评估 | checkpoint/验证频率、选模指标、评估脚本及数据集一致 |

**“对齐 1700 iter”指采用相同初始状态来源和总训练预算，不是加载 UniV2X 训练到第 1700 步的结果后再额外训练 1700 步。**仅在恢复本基线中断训练时，读取它自己的 optimizer/scheduler 状态，并继续到累计第 1700 步。

不额外指定一套 Stage 1/2/3 日程。若服务器配置采用 EpochBasedRunner，需用实际日志或已有停止机制确认在累计 1700 次优化更新处停止，不能把 max_epochs 直接当作 iter 数。

lr_mult=0 不等于模块处于 eval 状态，须沿用对齐配置的 BN/dropout 等运行状态。只允许方法分支、必要的融合参数组映射和实验输出位置等变更；其余训练差异逐项列入配置 diff，不能静默更改。

先完成一个与 SQSA 可比的 seed；如做三个 seed，三种方法都需具备对应重复实验，或明确区分单次结果和均值，不将单次 SQSA 与多次基线包装成配对统计结论。

## 六、必要验收测试

| 测试 | 通过条件 |
|---|---|
| 全候选高于 null、含多个候选 | 权重有限且行含 null 总和为 1 |
| null 明显高于全部真实候选 | 真实权重和接近 0，融合被门控抑制 |
| 两个车端 Query 指向同一路端 Query | 允许两个车端都分配权重，确认没有一对一列约束 |
| Ni=0 / Nv=0 | 无空维度 max、无 NaN；无路端则返回车端，无车端则按补全开关处理路端 |
| 梯度检查 | 在非退化合成输入上，q/k 投影、geo_mlp、fusion_mlp 有有限梯度；训练图确实包含辅助项 |
| 损失隔离 | 修改辅助输出不能改变同次前向的 M_fuse 与融合结果 |
| 推理无 Sinkhorn | 将辅助 Sinkhorn 方法替换为抛异常函数时，attention_mf 的 eval 前向仍成功 |
| SQSA 回归 | 原模式输出与新增代码前一致 |
| Stage 1 与继承 | 从 Stage 1 启用本方法的 learnable fusion，参数实际可训练；下一阶段完整继承本方法融合参数，无意外重初始化 |
| 辅助权重 | 新基线全部阶段固定 match_loss_weight=0.05，日志可核实；SQSA 参照使用值已另行核对 |
| 配置生效 | 最终实例模式为 attention_mf，配置在 model_ego_agent 下生效 |
| 训练协议对齐 | 与服务器 UniV2X 1700 iter 配置逐项核对通过，正式训练累计 1700 次优化更新，初始权重来源正确 |

所有测试结果归档。不得仅以“训练没有报错”作为验收。

## 七、指标和论文呈现

**评估统一按照服务器 baseline 的现有配置执行，与 SQSA 沿用同一评估口径。**以 baseline 的实际评估配置、启动入口、数据划分、类别/范围、阈值和日志输出为准。仅替换本方法所需的模型关联分支、被评估 checkpoint 和独立输出目录，保留其余评估设置。

完整保存评估日志，并按 baseline 和 SQSA 现有结果表的指标字段汇总两个新基线。日志实际输出什么指标，就按相同名称、定义和单位提取；不单独裁剪为某一组追踪指标，也不另建检测评估流程。

关于 NDS、mAP、AMOTA 等字段，不再根据任务书另行决定新增或删除：已有评估日志输出的项目按原协议保留，未输出的项目不为本任务新增接口或虚构结果。问题 C 已按“沿用 baseline 配置与日志”收口，不构成实施阻塞。

实施时确认派生配置未意外覆盖 baseline 的评估相关字段，并交付独立评估配置与命令。实际评估由用户手动启动。

效率报告总参数、实际参与前向/训练的融合参数、通信字节数、batch=1 推理延迟及峰值显存。未使用的继承参数不能当作参与计算的容量证据。训练开销包含公共辅助 Sinkhorn，推理开销不包含。

同硬件、相同输入和 Query 数量分布进行计时，说明 warmup、重复次数、CUDA 同步和计时范围。所有未跑结果标为“待运行”，不预设 SQSA 必须更优。

若服务器展开配置将 test 与 val 指向同一 pkl，结果必须明确标记为验证集结果，不能称为独立测试集。

论文可使用如下方法说明：

> Attention-MF 复用 SQSA 的多因素评分器、融合网络与辅助匹配监督，将用于 Query 融合的关联矩阵替换为带未匹配选项的行 Softmax。辅助 Sinkhorn 仅在训练损失分支使用，推理阶段采用注意力融合。

训练协议说明：Attention-MF 与 Hungarian-MF 均继承服务器已有 UniV2X 1700 iter 对齐训练配置，以相同初始化来源和总预算完成训练。只有核实既有 SQSA 结果也符合该协议后，才可将整张比较表描述为训练条件完全对齐。

结论限定为“在相同容量与监督下，对比实际融合中的分配机制”；门控和补全依赖该矩阵，其联动影响属于本实验比较范围。两个替代基线不等同于 Long-SCOPE 或 UniMM-V2X 的完整复现。

## 八、交付物和完成定义

实施者应交付：

1. 新增关联分支与 detector 配置透传的代码 patch，保留原 SQSA 默认行为。
2. 基于服务器 `UNIV2X_1700_CFG` 派生的 Attention 1700 iter 训练配置与 eval 配置，以及与参照配置的差异清单；若参照本身分阶段，再提供对应阶段文件。
3. 一个训练/评估启动脚本：支持 GPU 数量、seed、数据与 checkpoint 路径；先完成配置检查，再启动计算。
4. 独立输出目录，例如仓库下 `experiments/attention_mf/seed_<seed>/`。现有 shell 脚本会自行指定 work-dir 并写公共日志，实施者须处理该行为，避免覆盖 SQSA 或另一基线的日志。
5. 验收测试及运行记录、服务器完整展开配置、源代码和初始权重 hash、训练曲线、第 1700 步 checkpoint、按共同规则选择的 checkpoint（若不同）及评估 JSON。
6. 参数量/推理效率表、结果汇总表和一段如实描述实验的论文文字。

配置检查、全部必要测试通过，服务器上按对齐配置完成 1700 iter 训练与评估且结果可复现，才可标记“基线实验完成”。若服务器执行存在实际缺口，应准确记录“实现已完成”和“实验未完成”的边界。

**现有 SQSA 无需仅因补本基线而重训。只有确认参照方法、实际训练协议或计算行为发生改变，才另外讨论更新 SQSA 结果。**
