如果目标是**真正的内生控制**，我建议不要再沿用现在的 A/B 那种“外挂补丁”思路，而是把市场上下文变成 KiT 生成过程的显式条件变量：

\[
v_\theta = v_\theta(z_t,\ t,\ c_{\text{market}})
\]

也就是让上下文直接进入 denoising / rectified-flow 速度场，而不是在采样时事后修正速度，或者只在 `in_proj` 上加一个固定 embedding。

我会把它设计成 **Hierarchical Context-Conditioned KiT**。

---

## 1. 核心架构

```text
历史K线 + 加噪未来窗口
        │
        ▼
KiT token embedding
[register | history | target]
        │
        ├───────────────┐
        │               │
        ▼               ▼
冻结/部分微调DiT     Context Encoder
                       │
        ┌──────────────┼────────────────┐
        ▼              ▼                ▼
   全局市场上下文    个股事件上下文     可靠性/缺失mask
   c_g [B,d]        c_i [B,Lh,d]       r_i, m_i
        │              │                │
        ▼              ▼                ▼
   HyperNet/AdaLN   逐bar FiLM       Cross-Attn Gate
   调制每层modulation  调制target token   将事件注入target token
        └──────────────┼────────────────┘
                       ▼
                 context-conditioned DiT blocks
                       ▼
              context-conditioned output head
                       ▼
                  v_theta(z_t,t,c)
                       ▼
              rectified-flow Euler采样
```

关键点是：上下文不是采样外部的 ODE guidance，也不是单独的 B embedding，而是作为条件 \(c\) 参与每一层、每个目标 bar 的速度场计算。

---

## 2. 上下文编码层：做双分支，而不是一个静态向量

### 2.1 全局市场上下文分支

输入包括：

- 市场整体状态
- 行业状态
- 宏观/政策上下文
- 当日跨股票情绪聚合
- 波动率状态、成交状态、资金状态等

输出一个全局条件：

\[
c_g = \text{AttentionPool}(c_{\text{market}}, c_{\text{industry}}, c_{\text{macro}}, c_{\text{policy}})
\]

形状：

\[
c_g \in \mathbb{R}^{B \times d}
\]

它负责表达“当前市场环境”，适合通过 AdaLN / HyperNet 调制整个 DiT block。

---

### 2.2 个股事件上下文分支

输入是每条公告及其评论区聚合后的事件级特征，例如：

- 情绪得分 \(s_i\)
- announcement surprise
- comment disagreement
- 事件 age / decay
- 新闻数量
- 来源质量
- 与价格方向的冲突度
- 是否落在上午/下午锚点前

对每个目标 K 线 bar 生成局部上下文 token：

\[
c_i = \text{MLP}([s_i, I_i, D_i, \log(1+n_i), e^{-\text{age}_i/\tau}, q_i])
\]

形状：

\[
C_{\text{local}} \in \mathbb{R}^{B \times L_h \times d}
\]

同时输出：

\[
r_i = \sigma(\text{ReliabilityHead}(c_i))
\]

以及可用性 mask：

\[
m_i \in \{0, 1\}
\]

没有信息时必须有：

\[
r_i m_i = 0
\]

这样无新闻样本严格退化为 baseline，不会被噪声上下文污染。

---

## 3. 注入方式：三层控制，不要只做加性 embedding

现在 A/B 的问题本质上是：

- A：上下文被压成窗口级静态向量，只进 AdaLN；
- B：事件表只加到 `in_proj` 输出的目标段，是浅层加性补丁；
- C/ODE：采样时外部修正速度，不是模型内生条件。

新架构建议三层注入。

---

### 3.1 第一层：全局 HyperNet / Context-AdaLN

不要简单做：

\[
\text{mod} = \text{AdaLN}(t_{\text{emb}} + c_{\text{base}})
\]

而是让上下文生成每层 DiT 的 AdaLN 增量：

\[
(\Delta \beta_l, \Delta \gamma_l, \Delta g_l)
=
\text{HyperNet}_l(t_{\text{emb}}, c_g)
\]

然后：

\[
\text{LN}(h)' = \text{LN}(h)(1+\gamma_l+\Delta \gamma_l)
                 + \beta_l+\Delta \beta_l
\]

\[
h' = h + (g_l+\Delta g_l)\cdot \text{Attn}(\text{LN}(h)')
\]

HyperNet 最后一层零初始化，保证训练初期完全等价于原 KiT。

这个负责“市场状态改变整体扩散行为”，比如高波动/高分歧环境下模型应该更保守、区间更宽。

---

### 3.2 第二层：逐 bar FiLM

对每个 target bar 做局部调制：

\[
(\beta_{l,i}, \gamma_{l,i})
=
\text{FiLM}_l(c_i, r_i m_i)
\]

\[
\tilde h_{l,i}
=
\text{LN}(h_{l,i})(1+\gamma_{l,i})+\beta_{l,i}
\]

这比 B 的加性 embedding 更强，因为它不仅平移 token，还改变 token 的尺度。

注意：

\[
(\beta_{l,i}, \gamma_{l,i}) = 0
\quad \text{when} \quad r_i m_i = 0
\]

这样没有事件时严格不改变原 KiT。

---

### 3.3 第三层：Context Cross-Attention Adapter

在每个 DiT block 或每隔一个 block 加一个小 cross-attention：

\[
a_{l,i}
=
\text{CrossAttn}
\left(
Q=h_{l,i},\ 
KV=[c_g, r_{i}m_{i}c_i]
\right)
\]

然后：

\[
h_{l,i} \leftarrow h_{l,i} + \alpha_l \cdot \text{Adapter}_l(a_{l,i})
\]

其中 \(\alpha_l\) 零初始化。

这是最关键的一层。它让目标 K 线 token 能主动查询上下文，而不是被动接受一个固定 embedding。

例如第 5 根未来 bar 附近有强公告冲击，target token 可以只在该位置吸收对应事件信息。

---

## 4. 输出头也要被上下文调制

为了让上下文不仅改方向，还能改不确定性，输出头应该加一层 context-conditioned scale：

\[
v_{\text{out}}
=
v_{\text{base}}
+
\alpha_{\text{head}}
\cdot
\text{Head}_{\text{ctx}}(h_{\text{tgt}}, c_i, c_g)
\]

\(\alpha_{\text{head}}\) 同样零初始化。

这个很重要，因为你们 baseline 本身存在区间偏窄 / spread-skill 不足的问题。如果上下文只改均值方向，CRPS 未必改善；必须允许模型根据新闻分歧和市场状态调整分布宽度。

---

## 5. 训练目标

不要只用 MSE。建议两阶段。

### 阶段 1：条件 rectified-flow 预训练/微调

\[
\mathcal{L}_{\text{flow}}
=
\mathbb{E}_{t,z_t}
\left\|
v_\theta(z_t,t,c)-(\epsilon-y)
\right\|^2
\]

加入 context dropout：

\[
c \rightarrow \varnothing \quad \text{with probability } p=0.2\sim0.5
\]

目的：

- 让模型学会用上下文；
- 但无上下文时仍保持原 KiT 能力；
- 防止过拟合稀疏新闻信号。

---

### 阶段 2：CRPS 端到端微调

用可微 Euler 采样 \(K\) 条路径：

\[
\hat y_{1:K} = \text{Sampler}(v_\theta(\cdot,\cdot,c))
\]

优化：

\[
\mathcal{L}
=
\lambda_{\text{flow}}\mathcal{L}_{\text{flow}}
+
\lambda_{\text{CRPS}}\text{CRPS}(y,\hat y_{1:K})
+
\lambda_{\text{pin}}\sum_{q\in\{0.05,0.5,0.95\}}\rho_q(y,\hat y)
+
\lambda_{\text{reg}}\|\alpha\|^2
\]

这样训练目标和评估目标一致，都是分布预测质量，而不是只拟合 velocity。

---

## 6. 参数冻结策略

推荐按阶段放开：

| 阶段 | 训练参数 |
|---|---|
| Stage 0 | 只训 Context Encoder、FiLM、Cross-Attn Adapter、HyperNet |
| Stage 1 | 加入 DiT block 的 LoRA，rank 8~32，只动 Q/V 或 MLP |
| Stage 2 | 若数据足够，再放开最后 4~8 层 block，小学习率微调 |
| 不建议 | 一开始全量微调整个 284M backbone |

所有新控制分支最后一层零初始化，保证起点严格是 baseline。

---

## 7. 和现有 A/B/C 的本质区别

| 方案 | 上下文在哪里生效 | 问题 |
|---|---|---|
| A / Context Adapter | AdaLN 的全局偏置 | 太静态，无法表达逐 bar 事件 |
| B / Event Embedding | `in_proj` 输出上的加性 embedding | 只能浅层平移 token，表达力弱 |
| C / ODE Guidance | 采样时速度场外部修正 | 不是模型自己学会的条件生成 |
| 建议架构 | DiT 内部 HyperNet + FiLM + Cross-Attn + Head 调制 | 上下文真正成为 \(v_\theta\) 的条件 |

一句话：  
**内生控制不是“生成一个控制信号去推模型”，而是“训练一个知道市场上下文的条件生成模型”。**

---

## 8. 最小可落地版本

如果你想先快速验证，不要一上来大改，可以先做这个最小版本：

1. 保留 KiT backbone 冻结；
2. 新增 Context Encoder：
   - 全局上下文 → \(c_g [B,d]\)
   - 事件上下文 → \(c_i [B,L_h,d]\)
3. 在每个 DiT block 加：
   - global HyperNet AdaLN delta；
   - target-only cross-attention adapter；
   - 零初始化 gate；
4. 输出 head 加 context scale；
5. 两阶段训练：flow MSE → CRPS；
6. rolling OOS 配对评估，和 baseline 用相同噪声种子。

如果最小版本在至少 3/4 个 fold 上 ΔCRPS 正向或 CI 明显改善，再考虑放开 LoRA / 高层 block。

---

## 9. 我建议的最终设计名称

可以把它定义为：

**HCC-KiT：Hierarchical Context-Conditioned KiT**

结构包括四个模块：

1. **PIT Context Builder**  
   严格按上午 11:30 / 下午 15:00 锚点做信息截断，避免未来文本泄漏。

2. **Dual-stream Context Encoder**  
   全局市场上下文 + 个股事件上下文。

3. **Context-in-the-loop DiT Blocks**  
   HyperNet AdaLN + 逐 bar FiLM + Cross-Attention Adapter。

4. **Distributional Training**  
   rectified-flow loss + 可微 CRPS + pinball/calibration regularization。

这比继续调 B 的 \(\lambda\)、gate、embedding scale 更有希望，因为它解决了根本问题：**上下文没有真正参与 KiT 的内部表示和速度场构造**。