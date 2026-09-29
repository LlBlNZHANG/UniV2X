# 位姿/定位误差鲁棒性实验任务书

## 一、实验名称

**Pose/Localization Error Robustness Evaluation for Cross-Agent Query Fusion**

中文：

**车路协同跨智能体 Query 融合的位姿/定位误差鲁棒性实验**

---

## 二、实验目的

本文 SQSA 方法针对 UniV2X 原 AgentFusion 中主要依赖车端与路侧 Query 参考点欧氏距离进行确定性一对一匹配的问题，引入：

- Query 语义特征；
- 空间几何关系；
- 检测置信度；
- dustbin Sinkhorn 软匹配；
- 匹配置信度门控融合；
- Query 互补机制。

现有论文动机指出：当车路之间存在定位误差或位姿误差时，经过坐标变换后的车端和路侧 Query 可能产生空间对齐偏差，从而影响跨智能体 Query 匹配。

本实验的目的不是重新训练模型，而是：

> **在测试阶段人为向车路相对位姿中注入不同程度的平移误差和航向角误差，比较原始 UniV2X AgentFusion 与 SQSA 在相同扰动条件下的性能退化程度，从而评价 SQSA 对空间对齐误差的鲁棒性。**

核心假设：

\[
\left|\Delta P_{\mathrm{SQSA}}\right|
<
\left|\Delta P_{\mathrm{UniV2X}}\right|
\]

其中 \(P\) 可以是 AMOTA、MOTA、mAP 等性能指标。

也就是说：

> 随位姿误差增加，两种方法都可能下降，但 SQSA 应比 UniV2X 下降得更慢。

---

## 三、实验性质

本实验属于：

**inference-time robustness evaluation**

即：

> 训练一次，使用已有 checkpoint，测试时加噪声。

禁止为每个噪声等级重新训练模型。

流程：

```text
已有训练模型
    ↓
加载 checkpoint
    ↓
model.eval()
    ↓
在跨智能体坐标对齐阶段注入 pose noise
    ↓
正常执行 Query 匹配和融合
    ↓
正常执行检测/跟踪评价