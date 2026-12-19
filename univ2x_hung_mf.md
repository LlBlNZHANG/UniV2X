# 任务书 02：匈牙利分配＋多因素评分基线

**实验名称：Hungarian-MF（多因素评分的置信度加权硬匹配）。**

**任务要求：在当前 SQSA 项目中新增可独立训练、评估的一对一硬关联分支。复用现有外观/几何/置信度评分及融合网络，以允许未匹配的线性分配替代实际融合中的 Sinkhorn 软关联，保持 SQSA 参照方法及已有权重行为。**

日期：2026-11-15。本文为待实施任务书，不代表代码已修改或实验已完成。

**执行环境：服务器。算法实现以服务器当前项目中的 SQSA 代码为准；训练协议统一继承服务器已有的 UniV2X 1700 iter 对齐训练配置。**

**当前授权阶段：允许代码实现和配置准备，训练与评估由用户手动启动。**实施者可以修改两个新基线所需的代码、配置、启动脚本和说明，执行不占用 GPU 的语法及静态检查；轻量 CPU 单元检查仅在无需加载模型权重、不启动训练/评估、不影响现有任务的情况下执行。不得自动启动训练、冒烟训练、评估、GPU 测试或后台排队任务，不停止或重启服务器正在运行的实验，也不修改正在运行实验所依赖的环境。提交训练和评估命令供用户手动执行。

**工作优先级：先完成 Attention-MF 与 Hungarian-MF 的基线对比。**当前先交付两个新基线的代码、静态验证、1700 iter 对齐配置和手动训练/评估命令。后续训练和评估由用户启动。已有 wo_sinkhorn、wo_gate、wo_complement 的配置修复与重跑延期，单独列为后续任务，不作为新基线实施的前置条件，也不自动加入本次工作范围。

本次对比使用可追溯的 UniV2X baseline、SQSA 主结果与两个新基线结果。开关未生效的三条历史消融记录保留归档，重跑验证前不作为模块贡献证据；原消融表及对应贡献解释暂不用于论文结论。

## 一、目标和实验口径

本实验针对“提升是否来自更强评分器或更多参数，而非软关联”的疑问：让硬关联方法获得同结构的多因素评分器、融合网络及辅助监督，再与 SQSA 对比。

该基线的“硬”指每个真实 Query 最多选择一个跨智能体对应目标；被选中的边仍保留连续置信度权重，用于适配 SQSA 现有门控。

| 项目 | SQSA 参照 | Hungarian-MF |
|---|---|---|
| Query、坐标变换和候选筛选 | 当前实现 | 相同 |
| 外观、几何、置信度评分 | 当前评分器 | 同结构评分器 |
| 实际融合目标 | Sinkhorn 软权重 | 部分一对一分配选中的目标 |
| 匹配边置信度 | Sinkhorn 输出 | 所选边的带 null 行注意力概率 |
| 融合 MLP、gate/complement | 当前实现 | 同规则和超参数 |
| 辅助匹配监督 | 当前 SQSA 损失 | 同一损失分支 |
| 推理阶段 Sinkhorn | 使用 | 不使用 |

**训练时保留 SQSA 的辅助 Sinkhorn 分支，仅用于评分监督；其输出不能参与 Hungarian-MF 的实际分配、特征融合、门控或补全。**此设计避免改造 SQSA，也避免硬分配阻断梯度后评分器缺乏监督。论文必须披露，不得声称训练过程完全无 Sinkhorn。

“同评分器”指结构、容量和对应初始化相同，各方法独立训练后的参数可以不同。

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
- `projects/mmdet3d_plugin/univ2x/fusion_modules/agent_fusion.py`
- `projects/mmdet3d_plugin/univ2x/detectors/univ2x_track.py`
- `tools/train.py` 及实际训练、评估启动脚本
- `UNIV2X_1700_CFG` 对应的训练配置和全部继承文件

若服务器目录或类名略有不同，按实际调用关系定位等价实现，保持功能一致。此前本地副本的文件缺失情况不作为本任务的开始条件。

### 2.3 开始条件

1. 可以解析服务器的 `UNIV2X_1700_CFG`，并保存完整展开配置和原始启动命令。
2. 确认该对齐实验的总训练预算为 **1700 个 optimizer steps**；若包含多个阶段，其累计步数为 1700。
3. 数据、初始权重及所需缓存可读取，服务器当前训练环境能够加载项目及线性分配求解器。
4. 建立 Hungarian 独立配置和输出目录，保留服务器原有 UniV2X/SQSA 配置与结果。
5. 记录实际服务器代码版本、初始权重来源、优化器参数组、seed 和评估规则。若已有 SQSA 结果与此训练协议存在差异，记录差异，不自动修改或重训 SQSA。

保持 `use_learnable_fusion=True` 并通过新关联模式选择本基线，以保留同结构评分器；关闭整个 learnable fusion 会切换方法，不符合本任务定义。

## 三、代码改动要求

### 3.1 独立关联模式

在 LearnableAgentQueryFusion 内增加 `hungarian_mf` 模式，经 UniV2XTrack 透传。与注意力任务统一使用 `fusion_assoc_type` 字段，模式包括 `sqsa`、`attention_mf`、`hungarian_mf`。

原配置未指定新模式时保留原行为；新旧开关矛盾时报错。保留所有 SQSA checkpoint 参数键名和形状，不增大投影维度或 MLP。

配置必须写入 `model_ego_agent`，因为 tools/train.py 从该节点创建模型。

```python
# 新增字段实现后使用；不是当前仓库已支持的配置。
model_ego_agent = dict(
    use_learnable_fusion=True,
    fusion_assoc_type='hungarian_mf',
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

### 3.2 多因素评分

复用 `_compute_score_matrix()`：

`S_ij = dot(Wq f_i, Wk f_j) / sqrt(C) + geo_mlp(dx,dy,dz,distance,inf_score_j) + log(veh_score_i) + log(inf_score_j)`。

不能只用欧氏距离作为正式 Hungarian-MF 评分。距离版可另列为扩展实验，不属于本任务必做项。

不要仅给本方法添加类别、速度或 GT 信息；所有候选使用与 SQSA 一致的坐标系、特征对齐、筛选和 Query 预算。

### 3.3 允许未匹配的线性分配

求解矩阵 H，要求 H 的真实部分为 0/1，真实行和与列和均不大于 1。多个对象可以同时未匹配。

使用 `scipy.optimize.linear_sum_assignment` 处理增广成本矩阵。实现中它是线性分配求解器；SciPy 官方文档说明内部采用修改的 Jonker–Volgenant 算法，报告时可称“匈牙利式一对一硬分配”，不要误述具体内部算法。

**不要只增加一个 dummy 行/列，也不要先强制全匹配再随意删除低分边。**本任务采用每个 Query 一个专属未匹配节点的定义。

设 Nv、Ni 为两侧 Query 数，alpha 为现有 `dustbin_score`，构造最大化分数矩阵 B：

| 区块 | 大小 | 分数定义 |
|---|---|---|
| 左上：真实车端到真实路端 | Nv×Ni | S |
| 右上：车端到专属 dummy | Nv×Nv | 对角 alpha/2，其余禁止 |
| 左下：专属 dummy 到路端 | Ni×Ni | 对角 alpha/2，其余禁止 |
| 右下：dummy 到 dummy | Ni×Nv | 0 |

两侧都选择未匹配时合计分数为 alpha，因此一条真实边在局部上的比较是 `S_ij` 与 `alpha`，与注意力 null 的分数尺度相对应。该定义不是宣称与当前 SQSA 数值实现严格等价，而是明确本基线的部分分配目标。

最小化 `C = -B`；禁止的边设置为正无穷成本（须验证服务器 SciPy 对可行矩阵支持），或具有明确边界的足够大有限成本。检查真实 S 和 alpha 有限；不能任意用一个常数导致禁止边被选中。因为每个 Query 都有 dummy 路径，合法输入应始终可行。

只对求解器副本执行 `S.detach().float().cpu().numpy()`，推荐在 CPU 侧用 float64 构建成本。从最优分配中提取真实行/列的配对，回到原设备构造 H。

H 的建立及离散索引没有梯度，不能对整个 S 或后续概率分支一起 detach。空集合单独处理。

### 3.4 硬支持上的置信度权重

直接令 M=H 会使匹配行的 `M.max()` 恒为 1，改变现有 SQSA 门控含义。本任务使用以下明确定义：

```python
tau = F.softplus(self.temperature) + 0.03
row_logits = torch.cat([S, self.dustbin_score.expand(Nv, 1)], dim=1) / tau
A_full = F.softmax(row_logits.float(), dim=1)
A = A_full[:, :Ni]

H = solve_partial_assignment(S.detach(), self.dustbin_score.detach())
M_fuse = H.to(A.dtype) * A
```

M_fuse 每行、每列最多一条非零真实边；A 只给选中的边提供置信度，不能让其他候选进入融合。

必须称为“置信度加权硬匹配”，不能称为二值融合；也不能称为“可微匈牙利算法”。选择 H 不可微，所选边的权重 A 及辅助损失可微。

### 3.5 融合、门控、补全

沿用：

```python
inf_fused = M_fuse @ inf_feat
gate = M_fuse.max(dim=1).values.unsqueeze(-1)
delta = self.fusion_mlp(torch.cat([veh_feat, inf_fused], dim=-1))
new_veh_feat = veh_feat + gate.pow(gamma) * delta
```

默认使用与 SQSA 相同的 gate 开关与 gamma。未匹配行 M_fuse=0，因此在默认开启 gate 且 gamma>0 时，该行融合残差为零。若参照实际配置不同，需要如实记录其效果。

补全仍以 `M_fuse[:, j].max() > complement_thr` 定义被接收的基础设施 query，并复用 `_query_complementation()`。低置信度选中边与补全联动的行为须记录，不得只为本基线另设额外 NMS 或补全预算。

若做“已选中就不补全”的另一规则，应另列变体，不混入本任务主结果。

## 四、训练监督和梯度要求

保持当前 SQSA 的辅助损失定义、伪标签规则和权重：

```python
if self.training and self.match_loss_weight > 0:
    _, M_aux_aug = self._dustbin_sinkhorn(S)
    raw_aux = self.compute_matching_loss(
        M_aux_aug, veh_ref_pts, inf_ref_pts, veh_scores, inf_scores)
    weighted_aux = self.match_loss_weight * raw_aux
```

辅助分支使用未 detach 的 S，权重只乘一次。M_aux_aug 不参与 H 的求解、M_fuse 的构建或后处理。

此时评分器有两类可能的训练信号：所选边连续置信度 A 的下游梯度，以及覆盖配对/未配对的公共辅助梯度。不能声称梯度穿过了离散最优分配选择。

不使用 straight-through estimator、Gumbel-Sinkhorn 或“训练软匹配、推理硬匹配”替代本任务，避免引入额外训练策略。训练前向也必须实际使用 H*A 融合。

必须验证辅助损失通过 Instances 和 detector 进入最终总 loss。若真实 SQSA 训练没有这项有效监督，不能只给本方法启用后称为单变量比较；需先明确实际参照口径并记录监督差异。

目前 `compute_matching_loss()` 实际使用距离排序的贪心伪标签。本基线的真实 Hungarian 分配发生在融合路径，不能与伪标签生成规则混为一谈。本任务不把公共伪标签规则改为新算法。

推理阶段不得调用 `_dustbin_sinkhorn()`。

## 五、训练实施步骤

1. **读取训练基准。**读取服务器已有的 `UNIV2X_1700_CFG` 和对应日志；在其基础上生成 Hungarian 配置，继承相同的数据和训练日程。
2. **兼容及算法验证。**确认新增代码前后 SQSA 原分支输出一致，完成硬匹配和 dummy 行为测试。
3. **冒烟训练。**用独立临时输出运行 10–20 个 optimizer steps 检查损失与实际梯度；正式训练从规定初始状态重新开始。
4. **对齐初始化。**从该 UniV2X 对齐实验开始时使用的 `INIT_CKPT` 初始化。新增评分器和融合参数采用当前 SQSA 的初始化规则，两个新基线使用对应 seed 下相同初始化；记录允许的新增参数键和 checkpoint 加载结果。
5. **训练至 1700 iter。**按 `UNIV2X_1700_CFG` 的优化器、学习率和冻结日程完成总计 1700 个 optimizer steps。若其本身分阶段，则沿用相同阶段边界，阶段之间仅衔接 Hungarian 自己的 checkpoint，明确 load_from/resume_from 的语义。
6. **按相同规则评估。**保存并评估累计第 1700 步 checkpoint。主结果选模规则沿用该 UniV2X 对齐实验；若其报告验证最优模型，使用相同验证频率和选择标准，同时单列第 1700 步结果。归档训练曲线、评估 JSON 和效率数据。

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

先完成一个可比 seed；若要均值±标准差，建议各方法完成三个对应 seed。未增加 SQSA 重复实验时，应明确其为既有单次结果，不能据此声称配对统计显著。

## 六、必要验收测试

| 测试 | 通过条件 |
|---|---|
| 明确一对一配对 | 高分真边按预期选中，H 行/列和均≤1 |
| 两个车端争用一个路端 | 最多一条真实边被选中 |
| 多个不匹配对象 | 多个车端、路端可同时选择 dummy，不发生被迫错误配对 |
| 所有真实分数低于 alpha | 在该合成设置下应全部未匹配 |
| 交换收益场景 | 设计贪心次优的小矩阵，求解结果达到全局最优；小尺寸可穷举核对 |
| 矩形矩阵 | Nv≠Ni 正常运行，未匹配计数正确 |
| 禁止边 | 最优结果不包含禁止边，成本构造始终可行 |
| Ni=0 / Nv=0 | 无空维度 max/NaN，无路端返回车端，无车端按补全开关处理路端 |
| 置信度门控 | 对非退化分数，被选中边权重处于 0 与 1 之间，gate 不固定为 1 |
| 硬支持 | M_fuse 的非零位置严格包含于 H，不能发生多目标软聚合 |
| 梯度 | 固定非退化样本，q/k 投影、geo_mlp、fusion_mlp 获得有限梯度；不得把整个 S detach |
| 训练/推理一致 | 两者都使用 Hungarian 选择；仅训练多一个辅助损失分支 |
| 推理无 Sinkhorn | 替换辅助 Sinkhorn 为抛异常函数，hungarian_mf eval 仍成功 |
| SQSA 回归 | 已有模式和 checkpoint 在固定输入下与修改前保持数值一致 |
| Stage 1 与继承 | 从 Stage 1 启用本方法的 learnable fusion，参数实际可训练；下一阶段完整继承本方法融合参数，无意外重初始化 |
| 辅助权重 | 新基线全部阶段固定 match_loss_weight=0.05，日志可核实；SQSA 参照使用值已另行核对 |
| 训练协议对齐 | 与服务器 UniV2X 1700 iter 配置逐项核对通过，正式训练累计 1700 次优化更新，初始权重来源正确 |

使用重复/相同分数时记录 tie-breaking 规则和 SciPy 版本；避免用隐藏随机扰动掩盖不确定性。

## 七、指标、效率和论文说明

**评估统一按照服务器 baseline 的现有配置执行，与 SQSA 沿用同一评估口径。**以 baseline 的实际评估配置、启动入口、数据划分、类别/范围、阈值和日志输出为准。仅替换本方法所需的模型关联分支、被评估 checkpoint 和独立输出目录，保留其余评估设置。

完整保存评估日志，并按 baseline 和 SQSA 现有结果表的指标字段汇总两个新基线。日志实际输出什么指标，就按相同名称、定义和单位提取；不单独裁剪为某一组追踪指标，也不另建检测评估流程。

关于 NDS、mAP、AMOTA 等字段，不再根据任务书另行决定新增或删除：已有评估日志输出的项目按原协议保留，未输出的项目不为本任务新增接口或虚构结果。问题 C 已按“沿用 baseline 配置与日志”收口，不构成实施阻塞。

实施时确认派生配置未意外覆盖 baseline 的评估相关字段，并交付独立评估配置与命令。实际评估由用户手动启动。

关联诊断至少记录：两侧候选数量、真实配对数、未匹配数、选中边置信度、补全数量，以及边际分数 S_ij-alpha 的分布。若评估关联正确率，需要独立明确的 GT 对应定义，不能把训练伪标签符合率直接当作真实匹配精度。

效率包括总参数、实际参与前向/训练的融合参数、通信字节数、batch=1 推理延迟、峰值显存。计时必须包括 GPU→CPU 传输、SciPy 分配和结果回传；同时报告纯融合模块和端到端时间更便于解释。

同设备、相同 Query 数量分布、相同 warmup 和同步方式计时。训练开销包含公共辅助 Sinkhorn，推理开销不包含它。冻结或未使用的继承参数不作为新增有效容量的证据。

若服务器展开配置中 val=test 文件，明确称为验证集结果。未运行的指标写“待运行”，不能填写预测提升数值。

论文方法描述可使用：

> Hungarian-MF 采用与 SQSA 相同结构的多因素评分器与融合网络，通过带未匹配节点的一对一线性分配确定对应关系，并以所选边的注意力置信度进行门控融合。训练保留相同的 SQSA 辅助匹配监督，推理仅执行硬分配与融合。

训练协议说明：Attention-MF 与 Hungarian-MF 均继承服务器已有 UniV2X 1700 iter 对齐训练配置，以相同初始化来源和总预算完成训练。只有核实既有 SQSA 结果也符合该协议后，才可将整张比较表描述为训练条件完全对齐。

若结果支持，只能据实说明“在共享模型容量与辅助监督下，软融合分配相较于置信度加权硬分配的效果”。本实验不等同于完整复现其他论文，也不能预设 SQSA 一定胜出。

## 八、交付物和完成定义

1. Hungarian-MF 分支、部分分配求解函数、配置透传代码，以及保持 SQSA 默认行为的 patch。
2. 基于服务器 `UNIV2X_1700_CFG` 派生的 Hungarian 1700 iter 训练配置与 eval 配置，以及与参照配置的差异清单；若参照本身分阶段，再提供对应阶段文件。
3. 训练/评估脚本，支持 GPU 数量、seed、数据与权重路径；包含启动前配置检查。
4. 独立目录，例如仓库下 `experiments/hungarian_mf/seed_<seed>/`；处理现有 shell 脚本自动 work-dir 和公共日志行为，避免覆盖 SQSA 或 Attention 结果。
5. 必要测试及报告、服务器完整展开配置、源代码和初始权重 hash、训练日志、第 1700 步 checkpoint、按共同规则选择的 checkpoint（若不同）及评估 JSON。
6. 参数/效率表、结果汇总表、可复现命令和实验方法文字。

通过所有必要测试、在服务器上按对齐配置完成 1700 iter 训练与评估、交付可追溯结果，才可标记“实验完成”。服务器执行存在实际缺口时，准确记录已完成的实现与尚未完成的实验，不编造结果。

**保持当前 SQSA 为参照。不将公共 Sinkhorn 实现修正或辅助损失重设计夹带进本任务，也不把重训 SQSA 作为补基线的默认前置条件。**

参考接口：[SciPy linear_sum_assignment 官方文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)。
