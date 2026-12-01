# A股市场分析的形式化定义与数字化实现方法

> 版本：v4.0 ｜ 日期：2026-11-24 ｜ 主题：把"预测股票涨跌"写成一道数学题

---

## 0. 这份文档在讲什么

我们把"预测 A 股涨跌"这件事，写成一道数学题：

$$
\boxed{y = f(x \mid c)}
$$

四个字母，各代表什么：

| 符号 | 数学含义 | A 股中的具体含义 | 数字化实现 |
|---|---|---|---|
| $x$ | 目标对象的观测特征 | **个股**历史行情及交易特征 | 数值特征向量、时间序列张量 |
| $c$ | 条件上下文 | **宏观经济、行业环境、政策、市场情绪** | 结构化特征、文本嵌入、上下文向量 |
| $f(\cdot)$ | 条件映射函数 | 根据个股特征和市场环境预测目标 | MLP、LSTM、Transformer、注意力网络 |
| $y$ | 模型输出 | 未来收益率、涨跌概率、波动率等 | 连续数值、概率分布、多任务输出 |

**这个划分的关键在于"主语"**：

- $x$ 的主语是**这只股票**——它自己的行情、它自己的基本面；
- $c$ 的主语是**市场**——宏观、行业、政策、情绪，是这只股票所处的外部环境；
- $y$ 的主语是**未来**——要预测的结果。

**为什么非要把 $c$ 单拎出来？**

同样一只贵州茅台，同样的"连续涨了 5 天"这个特征：

- 在牛市中，这大概是要**继续涨**的信号；
- 在熊市中，这更可能只是**短期反弹**；
- 在消费行业政策利好的背景下，市场可能**重新评估**对白酒的预期。

个股特征 $x$ 一点没变，但结论 $y$ 反过来了。差别就藏在 $c$ 里。

**所以本文的核心命题是**：传统的股票预测模型研究的是 $P(Y \mid X)$，而我们要研究的是

$$
\boxed{P(Y \mid X, C)}
$$

**这份文档要做的事**，针对这 4 个字母，各说三件事：

1. 它到底指什么（概念）；
2. 具体怎么算出来（可落地的技术做法）；
3. 这个做法参考了哪些论文。

---

## 1. $x$ —— 个股自身特征（Stock-specific Features）

### 1.1 数学定义

$x$ 表示目标股票自身的**历史观测信息**。

例如，要预测贵州茅台未来 5 个交易日的表现，那么 $x$ 就是贵州茅台在当前时点之前的一段历史数据：

$$
x_t = \bigl[ X_{t-L+1}, \ldots, X_t \bigr]
$$

其中：

- $t$：当前预测时点；
- $L$：历史观察窗口长度，例如 20 个交易日；
- $X_t$：某一交易日的股票特征向量。

每个交易日的特征可以表示为：

$$
X_t = \bigl[ O_t, H_t, L_t, C_t, V_t, A_t \bigr]
$$

分别表示：

- $O_t$：开盘价（Open）；
- $H_t$：最高价（High）；
- $L_t$：最低价（Low）；
- $C_t$：收盘价（Close）；
- $V_t$：成交量（Volume）；
- $A_t$：成交额（Amount）。

除此之外，还可以加入收益率、换手率、波动率、技术指标等。

### 1.2 数字化实现方法

$x$ 建议分为三类：

| 特征类别 | 具体指标 | 数字化方法 |
|---|---|---|
| **原始行情** | OHLCV、成交额 | 数值化、归一化 |
| **价格衍生特征** | 收益率、振幅、跳空幅度 | 数学计算 |
| **技术指标** | RSI、MACD、ATR、均线 | 技术指标计算 |

**几个常用的公式**：

$$
r_t = \frac{P_t - P_{t-1}}{P_{t-1}}
\qquad
a_t = \frac{H_t - L_t}{C_{t-1}}
\qquad
\sigma_t = \sqrt{\frac{1}{n-1} \sum_{i=1}^{n} (r_i - \bar{r})^2}
$$

- $r_t$：日收益率；
- $a_t$：当日振幅（最高最低的落差除以前一日收盘）；
- $\sigma_t$：过去 $n$ 日收益率的标准差，即波动率。

最终形成一个时间序列矩阵：

$$
\boxed{X \in \mathbb{R}^{L \times d_x}}
$$

例如，使用 20 个交易日、每天 15 个特征：

$$
X \in \mathbb{R}^{20 \times 15}
$$

这就是可以输入机器学习模型的数字化 $x$。

**A 股落地的三个补充做法**：

- **基本面特征**：盈利能力、估值、成长性等。**必须按"公布日"对齐，不能按"报告期末"对齐**——比如 2025 年三季报写着"报告期截至 9 月 30 日"，但实际是 10 月底才公布的。按报告期末对齐，等于白送了 1–3 个月的未来信息。这是 A 股数据处理最常见、也最致命的错误。
- **大规模因子库**：用 Qlib 的表达式引擎批量生成 158 个人工设计因子（Alpha158）或把最近 60 天的原始价格成交量全部展开（Alpha360），省去手工造因子。
- **去极值 + 标准化**：按每天的横截面做去极值（一般用 MAD 方法，即"中位数绝对偏差"，把偏离太远的极端值压回去）再标准化。**统计量只能用训练期算出来的，然后一天天往后滚动**，绝不能用全样本。

### 1.3 参考论文

| 论文 | 出处 | 重点参考 |
|---|---|---|
| *Advances in Financial Machine Learning* | Marcos López de Prado, Wiley, 2018 | 金融数据特征工程、标签构造、** purged 交叉验证**（金融时间序列专用的验证方法，避免信息泄露）和金融时间序列建模 |
| *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books* | Zhang, Zohren & Roberts, IEEE Trans. Signal Processing 67(11):3001-3012, 2019（arXiv:1808.03668） | 如何将金融市场的**订单簿数据组织为矩阵**，并用 CNN + LSTM 提取市场微观结构特征 |
| *Qlib: An AI-oriented Quantitative Investment Platform* | arXiv:2009.11189 (Microsoft Research, 2020) | Alpha158/Alpha360 数据集、表达式引擎、数据处理范式与防泄露规范 |
| *Survey of Feature Selection and Extraction Techniques for Stock Market Prediction* | Htun, Biehl & Petkov, Financial Innovation 9(1):26, 2023（DOI 10.1186/s40854-022-00441-7） | 系统梳理 OHLCV、技术指标、基本面指标与股票预测目标；特征选择分 filter / wrapper / embedded / 信息论四类，特征提取以 PCA 与自编码器为主 |

> **DeepLOB 的用法说明**：它用的是订单簿数据，而不是简单的日线 OHLCV。可以借鉴其**数据组织与特征提取思路**，不必照搬它的输入形式。

---

## 2. $c$ —— 市场上下文（Market Context）

这是整个系统中最值得重点研究的部分。

### 2.1 概念定义

与 $x$ 不同，$c$ 不只是目标股票自身的历史信息，而是**影响股票表现的外部环境信息**。

用贵州茅台举例：

- 在牛市中，市场整体风险偏好较高；
- 在熊市中，投资者可能倾向于避险；
- 在消费行业政策利好的背景下，市场可能重新评估白酒企业的未来预期。

因此，**相同的个股特征 $x$，在不同的市场上下文 $c$ 下，可能对应不同的预测结果 $y$**。

**划界原则**（这一条决定了 $x$ 和 $c$ 的分工）：

> **凡是"换个股票就不成立"的信息 → $x$；凡是"换个股票照样成立"的信息 → $c$。**

| | $x$（个股特征） | $c$（市场上下文） |
|---|---|---|
| 回答的问题 | "**这只**股票现在怎么样？" | "**眼下**是个什么行情？" |
| 换个股票还成立吗 | **不成立**（这是它自己的事） | **成立**（环境对大家都一样） |
| 典型例子 | 它的K线、财报、公告 | 宏观经济、行业景气、政策风向、全市场情绪 |

一句话记住：**$x$ 是"这只股票的故事"，$c$ 是"整个舞台的剧本"。**

### 2.2 数学定义

上下文拆分为四个子变量：

$$
c_t = \bigl[ c_t^{\text{macro}},\; c_t^{\text{industry}},\; c_t^{\text{policy}},\; c_t^{\text{sentiment}} \bigr]
$$

| 子变量 | 具体内容 | 主要数据来源 |
|---|---|---|
| $c^{\text{macro}}$ | 宏观经济、利率、通货膨胀、货币政策 | 国家统计局、人民银行 |
| $c^{\text{industry}}$ | 行业景气度、行业指数、产业链关系 | 交易所、行业数据库 |
| $c^{\text{policy}}$ | 政策公告、监管动态、上市公司新闻 | 政府网站、交易所公告 |
| $c^{\text{sentiment}}$ | 市场情绪、资金流向、投资者预期 | 行情数据、新闻、舆情数据 |

> **需要特别注意**：行业指数等信息虽然也是金融市场数据，但它们与单只股票自身的行情特征**应当分开组织，避免重复输入**。同一个信息在 $x$ 和 $c$ 里各存一份，模型会把它算两遍。

### 2.3 数字化实现方法

采用**四种不同的编码方式**（这是关键——不同性质的上下文要用不同手段处理）：

| 上下文类型 | 推荐数字化方法 | 最终形式 |
|---|---|---|
| 宏观经济 | 标准化、MLP | 连续向量 |
| 行业环境 | 行业指标编码、图神经网络 | 行业表征向量 |
| 政策新闻 | BERT、事件抽取、文本嵌入 | 语义向量 |
| 市场情绪 | 情感分类、情绪指数、MLP | 情绪向量 |

#### (a) 宏观经济 $c^{\text{macro}}$：标准化 + MLP

**做法**：利率（国债收益率、DR007、MLF）、汇率、社融、M2、PMI、CPI/PPI、大盘指数等，先做标准化，再过一个小 MLP 压成定长向量。

**关键处理**：宏观变量频率远低于日频（一个月才更新一次），**绝不能直接前向填充（把上个月的值一直填到今天）当作"每天的新信息"**，否则模型会误以为这个信息每天都在更新。正确做法有两种：

- **按"公布日"对齐**（推荐）：一个宏观数据在公布日之后才算"已知"，在此之前填上一个已知值，并额外加一个"是否刚公布新值"的标记位；
- **变化量 + 意外值**：用"这次公布值 − 市场预期值"（也就是"超预期多少"）作为特征，这比水平值更有预测力。

> 这与 R9（BERT + TVP-VAR）的研究一脉相承：该文发现情绪对市场的影响**短期强于中长期、且影响不对称**——这正是"把宏观/情绪作为上下文来调节信号强度"的实证依据。

#### (b) 行业环境 $c^{\text{industry}}$：图神经网络

**做法**：这里不建议仅仅把行业名称编码成一个数字。

例如，贵州茅台与五粮液同属白酒行业，它们之间存在行业关联；贵州茅台与某家半导体企业则属于不同的行业关系。

可以把股票、行业、基金持仓等关系构建成图：

$$
G_t = (V, E_t)
$$

其中：

- $V$：股票节点；
- $E_t$：股票之间的行业、持仓或其他关系。

然后通过图神经网络提取上下文表示：

$$
z_{\text{industry}} = \operatorname{GNN}(G_t, X_t)
$$

**这里有个值得注意的做法**（THGNN 论文）：关系图不一定靠人工标注或 NLP 抽取，也可以**直接从历史价格算相关性**得到——按阈值取正相关边和负相关边，构成"异构图"，而且因为按天生成，所以天然是动态的。

#### (c) 政策与新闻 $c^{\text{policy}}$：BERT + 事件抽取

**做法**（两步）：

**第 1 步：事件抽取**

把新闻/政策文本抽成结构化事件。最经典的方案是 IJCAI'15 的做法，把事件表示为三元组：

$$
E = (O_1, P, O_2, T)
$$

- $O_1$：动作发出方（Actor），如"贵州茅台"；
- $P$：动作（Action），如"发布"、"收购"、"中标"；
- $O_2$：动作对象（Object），如"业绩预告"、"某设备厂"；
- $T$：时间戳，用于和行情数据对齐。

**第 2 步：事件向量化**

用神经网络张量网络（Neural Tensor Network）把这些三元组学成稠密向量：

$$
z_{\text{event}} = \operatorname{NTN}(O_1, P, O_2)
$$

这样即使两个事件用词完全不同（"谷歌四季度业绩不及预期" vs "德尔利润未达预估"），只要语义相近，向量就会靠近。

**第 3 步：政策文本的语义编码**

对于成段的政策文本（如"国家出台新的资本市场改革政策"），直接用预训练语言模型编码：

$$
z_{\text{policy}} = \operatorname{BERT}(c_{\text{policy}})
$$

**影响范围的区分很关键**（呼应 $x$ / $c$ 的分工）：

- 影响**全市场**的（降准、关税）→ 归 $c^{\text{policy}}$；
- 只影响**某只股票**的（该公司中标、业绩暴雷）→ 归 $x$。

**时间对齐是重灾区**：政策新闻必须按**发布时间**归属交易日，且要区分"盘中发布"和"收盘后发布"。收盘后发布的政策，应该进入下一天的 $c$，而不是当天的。

#### (d) 市场情绪 $c^{\text{sentiment}}$：情感分类 + 情绪指数

**做法**：构造**全市场层面**的情绪指标。

| 指标 | 怎么算 | 反映什么 |
|---|---|---|
| **市场情绪指数** | 全市场帖子/新闻的情感加权均值 | 整体乐观还是悲观 |
| **情绪波动** | 情绪指数自身的波动 | 分歧程度 |
| **情绪极端度** | 情绪处于历史分位的多极端 | 是否到了"亢奋"或"恐慌" |
| **换手与新增开户** | 市场成交额、换手率 | 资金参与热度 |
| **涨停家数 / 跌停家数** | 每日涨停与跌停的股票数 | 最直观的情绪温度计 |

**情绪权重可以按作者可信度加权**（MMAN 的做法）：

$$
S_{i,t} = \frac{\sum_{k \in \mathcal{P}_{i,t}} w_k \cdot \sigma_k}{\sum_{k \in \mathcal{P}_{i,t}} w_k},
\qquad w_k = \operatorname{credibility}(\text{author}_k)
$$

**情绪为什么必须放在 $c$ 而不是 $x$**：因为它是"整个舞台的氛围"，对每只股票都成立。而且它的作用机制恰恰是**改变信号的解读方式**——这正是 MMF-Trans（多模态 Transformer 框架）把情绪作为独立通道的原因。

#### (e) 补充：A 股制度与市场状态

除了上面四类，A 股特有的交易规则和当前行情状态也必须编码进来：

- **交易制度**：是否涨跌停、是否停牌、T+1 是否可交易、是不是 ST/\*ST（5% 涨跌幅限制）、属于主板 / 创业板 / 科创板 / 北交所（涨跌幅限制分别是 10% / 20% / 30%）、是否在融券名单里。
- **流动性约束**：日均成交额分档、换手率分档（ST 股流动性差，建议剔除）。
- **板块归属**：主板 / 创业板 / 科创板 / 北交所。

**当前市场状态**（波动 / 趋势 / 流动性 / 牛熊）建议用 **HMM**（隐马尔可夫模型）估计：市场状态是**连续的、有惯性的**——不会今天"高波动"明天就变成"低波动"。HMM 会先估计出"当前最可能处于哪个状态"的概率（比如 70% 高波动 / 30% 中波动），把这个概率向量喂给模型，比直接扔一个 0/1 标签平滑得多，也避免了状态边界上的生硬跳变。

**编码方式**：类别型变量不要用简单的 0/1 独热编码（那样 4 个板块就是 4 维，没有额外信息），而是用**可学习的嵌入（Embedding）**——简单说就是给每个板块分配一串数字，数字本身由训练学出来，这样模型能自动发现"创业板和科创板更像"、"主板和它们差得远"。

### 2.4 上下文融合编码

前面得到的是不同模态的向量 $z_m, z_i, z_p, z_s$。

**可以先进行特征拼接**：

$$
z_c = \operatorname{MLP}\bigl([\, z_m ; z_i ; z_p ; z_s \,]\bigr)
$$

**也可以采用注意力机制进行动态融合**：

$$
z_c = \sum_{j=1}^{4} \alpha_j z_j
$$

这样得到的 $z_c$ 就是一个**统一的市场上下文向量**。

### 2.5 参考论文

| 论文 | 出处 | 重点参考 |
|---|---|---|
| *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting* | Lim et al., International Journal of Forecasting, 2021（arXiv:1912.09363） | 区分不同类型的输入变量；**静态上下文编码器**；变量选择网络；注意力机制捕捉时间依赖；融合外部变量进行多步预测 |
| *HATS: A Hierarchical Graph Attention Network for Stock Movement Prediction* | arXiv:1908.07999 (Kim, So, Jeong, Lee, Kim & Kang, 2019) | 利用不同类型的股票关系构建图结构，通过**层次注意力机制**选择有用的关系信息；代码 github.com/dmis-lab/hats |
| *Temporal and Heterogeneous Graph Neural Network for Financial Time Series Prediction* (THGNN) | CIKM '22, ACM DL 10.1145/3511808.3557089（arXiv:2305.08740） | 从历史价格直接生成正/负相关边构成**异构图**，配合 Transformer 时间编码与异构图注意力；**在中国和美国股票市场都做了实验**；代码 github.com/TongjiFinLab/THGNN |
| *Deep Learning for Event-Driven Stock Prediction* | Ding, Zhang, Liu & Duan, IJCAI 2015 | 从新闻中**提取事件 → 事件向量化（NTN）→ 结合股票历史数据预测价格变化**；S&P 500 指数与个股预测均较当时最优基线提升约 6% |
| *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models* | Araci, arXiv:1908.10063, 2019 | 金融领域预训练语言模型提取金融文本语义与情绪信息 |
| *BERT-based Financial Sentiment Index and LSTM-based Stock Return Predictability* | arXiv:1906.09024 | Weibo 采集 → 中文 BERT 微调（正/中/负）→ 日频情感指数 → LSTM 预测收益；含水军检测与人工多专家投票标注协议（117,029 条 / 10,165 条标注） |
| *A time-varying study of Chinese investor sentiment, stock market liquidity and volatility: BERT + TVP-VAR* | arXiv:2205.05719 | 时变参数视角：情绪对市场的影响短期强于中长期，且**影响不对称**——直接支持把情绪做成时变上下文 |
| *Stock Market Sentiment Classification and Backtesting via Fine-tuned BERT* | arXiv:2309.11979 | 东方财富股吧评论采集 → BERT 微调 → 回归预测未来 5 日均价变化 → 自动交易回测 |
| *Chinese Stock Prediction Based on a Multi-Modal Transformer Framework* (MMF-Trans) | arXiv:2501.16621 | 四通道并行编码（技术面 / 金融文本 / 宏观 / 事件知识图谱）+ 动态门控跨模态融合 + 混合频率时间对齐 + 事件影响量化；CSI300 上 RMSE 降低 23.7%，夏普提升 32.6% |

> **关于 TFT 的一点提醒**：TFT 的核心价值不仅是"如何编码上下文"，更在于"**如何利用上下文条件化时间序列预测**"。它把上下文编码、条件化机制、变量选择这三件事都讲清楚了，是本文 $f(\cdot)$ 部分最直接的设计参考。
>
> 但要注意：**A 股的市场上下文大多具有时间变化特征**，需要把它扩展为**动态上下文编码**，不能全部当作 TFT 里的静态变量来处理。这是 TFT 直接搬到 A 股上需要改的地方。

---

## 3. $f(\cdot)$ —— 条件预测函数（Conditional Prediction Function）

### 3.1 数学定义

$f(\cdot)$ 是整个机器学习模型，负责学习：

$$
\boxed{y_t = f_{\phi}(x_t, z_{c,t})}
$$

其中：

- $x_t$：个股自身的历史特征；
- $z_{c,t}$：市场上下文编码器输出的向量；
- $\phi$：预测模型的可训练参数；
- $y_t$：预测结果。

它需要学习的核心问题是：

> **在不同市场环境下，相同的个股特征应该对应怎样的预测结果？**

例如，假设某股票近期上涨了 5%，成交量也明显放大：

- 市场整体处于**牛市**：这种变化可能意味着**上涨趋势延续**；
- 市场整体处于**熊市**：这种变化可能只是**短期反弹**。

因此，模型不能只学习 $x$ 与 $y$ 的关系，还需要学习 **$x$ 与 $c$ 的交互关系**。

### 3.2 可以选择哪些机器学习模型

| 模型 | 核心能力 | 适用场景 |
|---|---|---|
| MLP | 学习非线性特征关系 | 基础基线模型 |
| LSTM | 捕捉时间序列依赖 | 个股历史行情 |
| Transformer | 捕捉长距离时间依赖 | 多时间尺度预测 |
| **TFT** | 融合多种输入及上下文 | 多源市场数据预测 |
| GNN | 学习股票之间的关联 | 行业关系、资金关系 |

> **建议优先选择 TFT 作为研究对象**，而不是一开始就自己设计一个复杂 Transformer。
>
> 因为 TFT 已经提供了比较完整的**外部变量融合、变量选择和上下文条件化预测**机制。

### 3.3 一个更具体的条件预测模型

把 $f(\cdot)$ 拆成四个部件：

$$
h_x = E_x(x_t)
\qquad
h_c = E_c(c_t)
\qquad
h = F_{\phi}(h_x, h_c)
\qquad
\boxed{\hat{y}_t = D_{\phi}(h)}
$$

其中：

- $E_x$：个股特征编码器；
- $E_c$：市场上下文编码器；
- $F_{\phi}$：特征交互与融合模块；
- $D_{\phi}$：预测输出层。

这里的 $h$ 是**融合了个股特征和市场上下文的联合表征**。

**融合模块可以用交叉注意力（Cross-Attention）**：

$$
Q = W_q h_x, \qquad K = W_k h_c, \qquad V = W_v h_c
$$

$$
h_{\text{cross}} = \operatorname{Softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d}}\right) V
$$

这样，个股特征可以通过注意力机制**选择与当前股票预测相关的上下文信息**——比如在消费行业政策利好的语境下，就多关注政策相关的上下文向量。

> **注意**：Cross-Attention 是一种可选的模型设计，**并非一定比简单拼接更好**，需要通过实验验证。

### 3.4 更进一步：让上下文逐层调制（FiLM）

如果希望上下文不只是"最后拼一下"，而是在每一层都改变信号的解读方式，可以用 **FiLM**（特征线性调制）：

$$
h' = \gamma(c) \odot h + \beta(c),
\qquad
\bigl[ \gamma(c),\; \beta(c) \bigr] = W_c\, c + b_c
$$

- $\odot$ 是"逐元素相乘"；
- $\gamma(c)$ 决定"哪些通道放大、哪些缩小"；
- $\beta(c)$ 决定"整体平移多少"。

好处是：**同一套模型参数，在牛市和熊市下的实际行为不一样**（因为 $\gamma$、$\beta$ 变了），但参数量不变。

在每一层都用：

$$
h_\ell^{\text{out}} =
\operatorname{Dropout}\Bigl(
\operatorname{LayerNorm}\bigl(
\gamma_\ell(c) \odot \operatorname{Attn}(h_\ell) + \beta_\ell(c)
\bigr)
\Bigr)
$$

### 3.5 层次化：因子层 / 机器学习层 / 深度层

工程上通常三层一起用：

| 层次 | 形式 | 作用 | A 股落地 |
|---|---|---|---|
| **L1 统计/因子层** | $f_0(x) = \sum_k \alpha_k\, \phi_k(x)$（线性因子） | 好解释的基线、风险控制 | 必备基线 |
| **L2 机器学习层** | $f_{\text{GBM}}(x)$（梯度提升树） | 处理表格型非线性关系 | 主力模型 |
| **L3 深度学习层** | $f_{\text{DL}}(x, c; \theta)$ | 多模态 + 结构信息 | 主攻方向 |

**层间增益有多大？（这是文献给的实测数字）**

- XGBoost 相对 OLS（普通最小二乘线性回归）：样本外 $R^2$ 为 **2.27% vs 0.89%**，约 2.55 倍；多空组合收益高出 **155%**。
- 更广的 A 股综述给出：深度学习模型样本外 $R^2$ 可达 **7.27%**，而传统线性模型只有 **3.46%**。

**这组数字的实际含义**：从"线性因子"到"梯度提升树"是最大的一次性跃升，性价比最高；而从"梯度提升树"到"深度学习"需要**更大的样本**和**更严格的防泄露**才能兑现。

### 3.6 参考论文

| 论文 | 出处 | 重点参考 |
|---|---|---|
| *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting* | Lim et al., IJF 2021（arXiv:1912.09363） | **架构首选参考**：静态上下文编码器、变量选择网络、多头注意力、门控残差连接；"如何用上下文条件化时间序列预测"的完整方案 |
| *Stock Movement Prediction with Multimodal Stable Fusion via Gated Cross-Attention Mechanism* (MSGCA) | arXiv:2406.06594 | 三模态编码 + 成对门控交叉注意力；显式解决**数据稀疏性与语义冲突**；四个多模态数据集上分别提升 8.1%/6.1%/21.7%/31.6% |
| *Higher Order Transformers: Enhancing Stock Movement Prediction On Multimodal Time-Series Data* | arXiv:2412.10540 | 低秩张量分解 + 核注意力（线性复杂度）；encoder-decoder：文本入 encoder、价格序列入 decoder，交叉注意力融合；StockNet 数据集，MC 72.94 |
| *Multi-modal Attention Network for Stock Movements Prediction* (MMAN) | arXiv:2112.13593 | intra- + inter-attention 融合数值与语义特征；**发帖者可信度估计**加权；准确率 61.20%，交易盈利 9.13% |
| *HATS: A Hierarchical Graph Attention Network for Stock Movement Prediction* | arXiv:1908.07999 | 关系内 + 关系间两级注意力；个股预测（节点分类）+ 指数预测（图分类） |
| *XGBoost: A Scalable Tree Boosting System* | Chen & Guestrin, KDD 2016 | L2 层表格非线性主力 |
| *Long Short-Term Memory* | Hochreiter & Schmidhuber, Neural Computation 9(8), 1997 | LSTM 原始文献（A 股日频预测的主流骨干） |
| *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* | Devlin et al., NAACL 2019 | 中文 BERT 骨干 |
| *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books* | Zhang, Zohren & Roberts, IEEE TSP 67(11), 2019（arXiv:1808.03668） | 订单簿数据组织为矩阵 + CNN/LSTM 提取微观结构特征 |

---

## 4. $y$ —— 预测目标（Prediction Target）

### 4.1 概念定义

$y$ 的定义**直接决定整个模型的训练任务、损失函数和评价指标**，所以必须先定下来。

**建议不要直接将未来股价作为唯一预测目标**，而是优先考虑未来收益率或未来涨跌概率。

### 4.2 方案 A：预测未来收益率（回归任务）

$$
\boxed{y_t = \frac{P_{t+h} - P_t}{P_t}}
$$

其中：

- $P_t$：当前时点的**复权**价格；
- $P_{t+h}$：未来第 $h$ 个交易日的复权价格；
- $h$：预测周期，例如 5 个交易日。

例如 $y_t = 0.035$ 意味着未来 5 个交易日的收益率为 3.5%。

模型输出：

$$
\hat{y}_t \in \mathbb{R}
$$

常用损失函数：

$$
\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{t=1}^{N} (y_t - \hat{y}_t)^2
$$

### 4.3 方案 B：预测未来涨跌概率（分类任务）

$$
y_t =
\begin{cases}
1, & r_{t,h} > 0 \\
0, & r_{t,h} \le 0
\end{cases}
$$

模型输出：

$$
\hat{y}_t = P\bigl(Y_t = 1 \mid x_t, c_t\bigr)
$$

例如 $\hat{y}_t = 0.78$ 表示模型预测未来 5 个交易日上涨的概率为 78%。

也可以扩展为三分类：

$$
y_t \in \{\text{上涨},\; \text{震荡},\; \text{下跌}\}
$$

模型通过 Softmax 输出：

$$
\hat{y}_t = \bigl[ P_{\text{up}},\; P_{\text{side}},\; P_{\text{down}} \bigr]
$$

常用损失函数为交叉熵：

$$
\mathcal{L}_{\text{CE}} = -\sum_{k=1}^{3} y_k \log \hat{y}_k
$$

### 4.4 方案 C：多任务预测

如果希望系统输出更丰富的结果，可以同时预测：

$$
y_t = \bigl[ r_{t,h},\; P_{\text{up}},\; P_{\text{down}},\; \sigma_{t,h} \bigr]
$$

其中：

- $r_{t,h}$：未来收益率；
- $P_{\text{up}}$：上涨概率；
- $P_{\text{down}}$：下跌概率；
- $\sigma_{t,h}$：未来波动率。

这种设计需要多任务损失函数，并且要处理不同任务之间的**尺度和优化冲突**。

> **建议**：第一版先选择**未来 5 日收益率回归**，或者**涨跌三分类**，不要同时预测太多目标。

### 4.5 A 股特有的标签修正（必须写进 $y$）

- **T+1 规则**：当天买入的股票当天不能卖。所以 $y$ 的实现窗口必须从第 $t+1$ 天开始算。
- **涨跌停**：如果未来收盘时股价已封死涨停或跌停，那这个"信号"是没法执行的。应把这类样本标为"不可成交"，单独处理或剔除，否则等于奖励一个你根本做不到的收益。
- **停牌**：停牌期间的 $y$ 记为"沿用上一个有效交易日的状态"，并单独打标，不参加常规评测。
- **复权**：统一用后复权价格算涨跌幅，否则除权除息会被误判成一次大跌。
- **涨跌死区**：判断涨跌时建议加一个"忽略门槛"（例如 0.55%，与公开数据集 StockNet 的标注口径一致），过滤掉 A 股噪音很大时的微小波动。

### 4.6 怎么评价模型好坏

$$
\begin{aligned}
\text{IC} &= \operatorname{corr}\bigl(\hat{y}_{i,t},\; y_{i,t}\bigr) \\
\text{RankIC} &= \operatorname{corr}\bigl(\operatorname{rank}(\hat{y}),\; \operatorname{rank}(y)\bigr) \\
\text{ICIR} &= \frac{\operatorname{mean}(\text{IC})}{\operatorname{std}(\text{IC})} \\
\text{年化收益} &= \operatorname{mean}\bigl(\text{Top-k 组收益}\bigr) \times 252 \\
\text{IR} &= \frac{\text{年化收益}}{\text{跟踪误差}}, \qquad \text{最大回撤}
\end{aligned}
$$

- **IC / RankIC**：预测值和真实涨跌的相关性。相关性越高，说明模型的"排序"能力越强。
- **ICIR**：IC 的稳定性，除以波动。数值高说明这套信号长期有效，不靠某几天运气。
- **年化收益 / IR / 最大回撤**：把预测值按高低分组，真的去买一遍，看能赚多少、风险多大。
  - *年化收益*：把赚到的钱折算成"一年赚多少"（用交易日数 × 252 换算）。
  - *最大回撤*：从最高点跌下来的最大幅度，衡量"最惨的时候亏了多少"。
  - *IR*（信息比率）：超额收益 ÷ 波动，衡量"赚的钱是否值得承担的风险"。

**信号层指标建议**：回归任务报 MAE / RMSE，分类任务报 F1 与方向准确率，组合层报回测指标（IC、IR、最大回撤）。

> **一个必须提前知道的现实**：A 股日频方向分类的样本外准确率，长期稳定在 **52%–60%** 之间。
>
> 如果有人告诉你做到了 80%，第一反应应该是"数据漏了"——不是标签里用了未来价格，就是标准化时用了全样本的统计量。**这个区间就是正常水平，不要被吓到，也不要被虚高的数字骗到。**

---

## 5. 四个变量的完整数学表达

把前面的内容统一起来。

### 5.1 A 股条件预测系统

**1. 个股特征编码**

$$
z_x = E_x(x_t)
$$

历史行情、技术指标、基本面数据。

**2. 市场上下文编码**

$$
z_c = E_c(c_t)
$$

宏观、行业、政策、市场情绪。

**3. 条件特征融合**

$$
h_t = F_{\phi}(z_x, z_c)
$$

学习个股特征与市场上下文之间的关系。

**4. 预测输出**

$$
\hat{y}_t = D_{\phi}(h_t)
$$

未来收益率、涨跌概率、风险预测。

### 5.2 完整表达式

$$
\boxed{ \hat{y}_t = D_{\phi}\Bigl(F_{\phi}\bigl(E_x(x_t),\; E_c(c_t)\bigr)\Bigr) }
$$

这个表达式比最初的 $y = f(x \mid c)$ **更适合实际工程实现**，因为它明确区分了**输入编码、上下文编码、特征融合和预测输出**四个环节。

### 5.3 整体框架图

```
    x（这只股票自己的状态）              c（市场上下文）
  ┌────────────────────────────┐    ┌────────────────────────────────────┐
  │ 价格/成交量 OHLCV            │    │ c^macro     宏观经济（利率/汇率/     │
  │ 价格衍生（收益率/振幅）       │    │             PMI/社融/大盘指数）     │
  │ 技术指标 RSI/MACD/ATR        │    │ c^industry  行业环境（景气度/行业    │
  │ 基本面（季频，按公布日）      │    │             指数/产业链图）        │
  │ 微观结构（可选：盘口/订单流）  │    │ c^policy    政策与新闻（BERT+事件    │
  └────────────────────────────┘    │             抽取/情绪极性）          │
         │                         │ c^sentiment 市场情绪（情绪指数/换手/  │
         │                         │             涨跌停家数）              │
         │                         │ + A股制度（涨跌停/ST/板块/T+1）      │
         │                         │ + HMM 市场状态概率                   │
         ▼                         ▼                                    │
    ┌──────────────────────────────────────────────────────────────┐    │
    │  E_x：个股特征编码器            E_c：上下文编码器             │    │
    │  LSTM/Transformer/GBDT         MLP/BERT/GNN/HMM              │    │
    └──────────────────────────────────────────────────────────────┘    │
                                     │                                │
                                     ▼                                │
              ┌──────────────────────────────────────┐                 │
              │  F_φ：条件特征融合                  │                 │
              │  交叉注意力 / 门控融合 / FiLM 调制   │                 │
              └──────────────────────────────────────┘                 │
                                     │                                │
                                     ▼                                │
              ┌──────────────────────────────────────┐                 │
              │  D_φ：预测输出层                   │                 │
              │  收益率 / 涨跌概率 / 波动率           │                 │
              └──────────────────────────────────────┘                 │
                                     ▼                                │
                    y = f(x | c)   （A 股规则约束下的预测）  ◀────────┘
```

### 5.4 形式化总结

$$
\boxed{
\hat{y}_{i,t} =
D_{\phi}\!\left(
F_{\phi}\!\left(
\underbrace{E_{\text{price}}(x^{\text{price}}_{i,t}),\;
E_{\text{tech}}(x^{\text{tech}}_{i,t}),\;
E_{\text{fund}}(x^{\text{fund}}_{i,t})}_{\text{个股特征 } z_x},
\;\;
\underbrace{E_{\text{macro}}(c^{\text{macro}}_t),\;
E_{\text{industry}}(c^{\text{industry}}_{i,t}),\;
E_{\text{policy}}(c^{\text{policy}}_t),\;
E_{\text{sentiment}}(c^{\text{sentiment}}_t)}_{\text{市场上下文 } z_c}
\right)
\right)
}
$$

并且结果还要过一遍 A 股规则的处理：

$$
y_{i,t} = \Phi_{\text{A-share}}\!\left(\hat{y}_{i,t},\; \text{T+1},\; \text{涨跌停},\; \text{停牌},\; \text{复权},\; \text{交易成本}\right)
$$

$\Phi_{\text{A-share}}$ 就是"把上面那些 A 股特有的修正规则套上去"这一步。

---

## 6. 训练与防泄露规范（A 股的工程红线）

> **两个词先解释一下**：
> - *防泄露*：就是防止模型在训练时"偷看到"测试期的信息。用未来的数据去预测过去，成绩会假得离谱，但线上一定亏钱。
> - *幸存者偏差*：只用"活到今天"的股票做研究，会系统性地高估效果——那些退市的、暴雷的，恰恰是最该被模型学会的教训。

**A 股数据必须采用时间点一致性（Point-in-Time）原则**。例如：

- 11 月 24 日收盘后才发布的政策，不能用于预测 11 月 24 日收盘前的交易；
- 第三季度财报如果 11 月才公布，就不能将其当作 9 月底已经知道的数据；
- 退市股票不能从历史训练样本中简单删除，否则可能出现幸存者偏差；
- 涨跌停、停牌、ST、交易费用和滑点都应在回测中处理。

否则，即使模型测试集指标很好，也可能只是利用了未来信息。

| 规范 | 具体怎么做 |
|---|---|
| **时序划分** | 训练 → 验证 → 测试严格按时间先后，**绝不随机打乱**；金融时序建议用 **purged 交叉验证**（López de Prado 的方法，会在验证集两侧留出隔离带，切断训练样本对测试样本的污染） |
| **滚动重训** | 每月或每季重新训练一次，模拟实盘 |
| **标准化** | 统计量只能用训练窗口估计，然后一天天往后滚动 |
| **财报对齐** | 按**公布日**回填，不能按报告期末 |
| **宏观对齐** | 按宏观数据的**公布日**对齐；低频变量不要无脑前向填充 |
| **新闻对齐** | 按发布时间归属交易日；盘中的和盘后的分开处理 |
| **成分股** | 用**当时的历史成分股**，不能拿今天的名单去回溯 |
| **退市股** | **必须保留**退市样本，否则结果有严重的"幸存者偏差" |

**评估协议**：

- **信号层**：IC / ICIR / RankIC / RankICIR；回归任务另报 MAE / RMSE，分类任务另报 F1 与方向准确率
- **组合层**：按 Top-k 分组 → 年化收益 / IR / 最大回撤
- **交易成本**：A 股必须计入**卖出印花税 0.05% + 佣金 + 过户费 + 冲击成本**。不扣成本的收益评估没有意义。

---

## 7. 实施路线建议

### 阶段一：第一版最小可验证实验（2–3 周）

| 项目 | 第一版设计 |
|---|---|
| 研究市场 | A 股 |
| 研究对象 | 沪深 300 成分股 |
| 数据频率 | 日频 |
| 历史窗口 | 20 个交易日 |
| 预测周期 | 未来 5 个交易日 |
| $x$ | OHLCV、收益率、RSI、MACD、波动率 |
| $c$ | 大盘环境、行业环境、政策新闻、市场情绪 |
| Context Encoder | MLP + BERT + 特征融合 |
| 预测模型 $f$ | TFT 或 MLP 基线 |
| $y$ | 未来 5 日收益率或涨跌三分类 |
| 评价指标 | MAE、RMSE、F1、方向准确率、回测指标 |

1. **数据层**：接入 A 股日频数据，落实"按公布日对齐财报"和"用当时的历史成分股"。
2. **基线模型**：
   - 线性因子模型（L1）→ 记下 IC / RankIC；
   - XGBoost（L2）→ 预期样本外 $R^2$ 相对线性回归有明显提升。
3. **防泄露自检**：训练/测试严格按时间划分；**故意做一个"偷看未来"的对照模型**，验证它的成绩应该异常地高——如果不高，说明你的防泄露检查根本没生效。

### 阶段二：加入 $c$（1–2 周）

4. **上下文编码器**：$E_c$ 上线，先用 MLP + BERT 的简单版本，产出一个统一上下文向量 $z_c$。
5. **HMM 市场状态**：估计波动/趋势/流动性状态的概率，把概率向量接进模型。
6. **对照实验**：比较 $f(x)$ 与 $f(x \mid c)$。如果加了上下文之后，在**状态切换明显的月份**（如 2015 年股灾、2018 年贸易摩擦、2020 年疫情）增益明显，就说明 $c$ 确实有用。

### 阶段三：多模态融合（3–4 周）

7. **事件抽取**：把政策/新闻抽成 $(O_1, P, O_2, T)$ 三元组并向量化；先做**单模态增量实验**（只用技术面 vs 技术面 + 文本），确认真的有增益再进融合层。
8. **图模态**：建关系图谱 → HATS 或 THGNN 编码。注意**关系质量比数量更重要**。
9. **融合层**：MSGCA 门控交叉注意力或 TFT；做"**模态缺失**"鲁棒性测试（随机丢掉某个模态，看性能退化是否平缓）。

### 阶段四：把上下文做深（2–3 周）

10. **宏观层**：按公布日对齐宏观数据，用"变化量 + 超预期"作为特征。
11. **行业层**：构建行业景气度与轮动指标；重点验证"同行业内 vs 跨行业"的差异是否真的存在。
12. **政策层**：建立宏观政策事件库（货币/财政/产业/地缘），做影响范围标注（全市场 → $c$；个股 → $x$）。
13. **情绪层**：构造全市场情绪指数 + 情绪状态 HMM。

### 阶段五：走向实盘

14. **回测**：计入完整交易成本、涨跌停不可成交处理、停牌处理。
15. **滚动训练**：滚动方式模拟实盘，监控 IC 衰减与数据漂移。
16. **组合层**：截面选股 + 行业中性 + 风险约束（最大回撤、单票权重上限）。

---

## 8. 常见坑清单

| 坑 | 后果 | 对策 |
|---|---|---|
| 随机打乱训练/测试集 | 准确率虚高到 80%+ | 严格按时间划分 + purged 交叉验证 |
| 用报告期末对齐财报 | 白送 1–3 个月未来信息 | 按**公布日**回填 |
| 低频宏观变量无脑前向填充 | 模型误以为宏观每天都在变 | 按公布日对齐 + 意外值特征 |
| 训练集和测试集分别标准化 | 泄露测试集统计量 | 训练窗口估计 + 往前滚动 |
| 用今天的成分股名单回溯历史 | 幸存者偏差 | 用当时的历史成分股 |
| 剔除退市股 | 严重的幸存者偏差 | 保留退市样本 |
| 忽略涨跌停样本 | 标签根本不可执行 | 剔除或单独成类 |
| 忽略 T+1 | 标签根本不可执行 | 标签窗口从 $t+1$ 开始 |
| 不计交易成本 | 策略收益严重高估 | 印花税 + 佣金 + 冲击成本 |
| 只报准确率，不报 IC/IR | 与实际能不能赚钱脱节 | 信号指标 + 组合指标一起报 |
| 没处理类别不平衡 | 模型偷懒全预测涨 | 类权重 / focal loss |
| 融合层没考虑模态缺失 | 线上数据一缺就崩 | 训练时随机丢弃模态 |
| **把市场级信息塞进 $x$** | 同一宏观信号在 5000 只股票上重复，模型学歪 | 严格按"换个股票是否还成立"划分 $x$ / $c$ |
| **同一个信息在 $x$ 和 $c$ 各存一份** | 被模型算两遍，权重失真 | 行业指数等只放一处 |

---

## 9. 结论

一句话总结：

> **A 股市场分析的形式化本质，是在 A 股规则约束下的条件预测问题：$y = f(x \mid c)$。$x$ 是目标对象（个股）的观测特征，$c$ 是市场上下文（宏观、行业、政策、情绪），$f(\cdot)$ 是条件预测函数（编码 → 融合 → 输出），$y$ 是未来收益率/涨跌概率/波动率。**

**三句最关键的话**：

1. **不要把 $c$ 仅仅当作一个特征集合。** 传统股票预测模型研究 $P(Y \mid X)$，我们要研究的是 $P(Y \mid X, C)$。这意味着可以进一步研究：不同市场环境下模型是否需要不同的特征权重？同一种政策对不同行业、不同股票的影响是否存在差异？如何学习一个**可以被多个下游机器系统复用的市场上下文向量**？上下文向量能否识别牛市、熊市、震荡市等不同状态？

2. **建议把研究重点放在 Context Representation Learning（上下文表征学习）上**，而不是单纯追求股票涨跌预测准确率。这样构建的就不只是一个股票预测模型，而是一个**能够理解、编码和传递金融市场环境信息的独立机器模块**——这与你最初"把一个系统的输出作为另一个系统输入"的想法最为契合。

3. **$y$ 的"能不能真交易"优先于"准确率高不高"**：标签构造内嵌涨跌停/停牌/T+1 处理，评测以 IC/IR 为主、准确率为辅。

> 需要明确的是，上面的建议**并不意味着上下文向量一定能提高预测准确率**。最终需要通过**消融实验、跨市场阶段测试和样本外回测**来证明它的价值。

---

## 10. 参考论文汇总（按用途分组）

### 10.1 架构与上下文融合

| 编号 | 论文 | 出处 | 对应变量 | 重点参考 |
|---|---|---|---|---|
| R1 | *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting* | Lim et al., IJF 2021（arXiv:1912.09363） | $x$、$c$、$f$ | 静态上下文编码器、变量选择网络、门控残差连接；"如何用上下文条件化时间序列预测"的完整方案；**最优先精读** |
| R2 | *Temporal and Heterogeneous Graph Neural Network for Financial Time Series Prediction* (THGNN) | CIKM '22, 10.1145/3511808.3557089（arXiv:2305.08740） | $x$、$c$、$f$ | 从历史价格直接生成正/负相关边构成异构图；**中美两国市场实验**；已部署到真实量化交易系统 |
| R3 | *HATS: A Hierarchical Graph Attention Network for Stock Movement Prediction* | arXiv:1908.07999 (Kim, So, Jeong, Lee, Kim & Kang, 2019) | $c$、$f$ | 不同类型股票关系构建图结构，层次注意力机制选择有用关系信息；个股 + 指数双任务 |

### 10.2 文本、政策与情绪上下文

| 编号 | 论文 | 出处 | 对应变量 | 重点参考 |
|---|---|---|---|---|
| R4 | *Deep Learning for Event-Driven Stock Prediction* | Ding, Zhang, Liu & Duan, IJCAI 2015 | $c$、$f$ | **事件抽取 → 稠密事件向量（NTN）→ 结合历史数据预测**；三元组 $(O_1, P, O_2, T)$ 表示法 |
| R5 | *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models* | Araci, arXiv:1908.10063, 2019 | $c$ | 金融领域预训练语言模型提取文本语义与情绪 |
| R6 | *BERT-based Financial Sentiment Index and LSTM-based Stock Return Predictability* | arXiv:1906.09024 | $c$、$f$ | Weibo 采集 → 中文 BERT 微调 → 日频情感指数 → LSTM 预测收益；水军检测与人工多专家投票标注协议 |
| R7 | *A time-varying study of Chinese investor sentiment, stock market liquidity and volatility: BERT + TVP-VAR* | arXiv:2205.05719 | $c$ | 情绪影响**短期强于中长期且不对称**——支持把情绪做成时变上下文 |
| R8 | *Stock Market Sentiment Classification and Backtesting via Fine-tuned BERT* | arXiv:2309.11979 | $c$、$f$ | 股吧评论 → BERT 微调 → 预测未来 5 日均价变化 → 自动交易回测 |
| R9 | *Chinese Stock Prediction Based on a Multi-Modal Transformer Framework* (MMF-Trans) | arXiv:2501.16621 | $x$、$c$、$f$ | 四通道并行编码 + 动态门控跨模态融合 + 混合频率时间对齐 + 事件影响量化 |

### 10.3 个股特征与数据工程

| 编号 | 论文 | 出处 | 对应变量 | 重点参考 |
|---|---|---|---|---|
| R10 | *Advances in Financial Machine Learning* | López de Prado, Wiley 2018 | $x$、$y$ | 特征工程、标签构造、**purged 交叉验证** |
| R11 | *Survey of Feature Selection and Extraction Techniques for Stock Market Prediction* | Htun, Biehl & Petkov, Financial Innovation 9(1):26, 2023 | $x$、$y$ | 系统梳理 OHLCV / 技术指标 / 基本面与预测目标；特征选择四类方法 |
| R12 | *Qlib: An AI-oriented Quantitative Investment Platform* | arXiv:2009.11189 (Microsoft Research, 2020) | $x$ | Alpha158/Alpha360、表达式引擎、数据处理范式与防泄露规范 |
| R13 | *Application of XGBoost in the A-shares stock market forecasting* | BDEIM '24, 10.1145/3724154.3724237 | $f$ | **A 股实证**：XGBoost 样本外 $R^2$ 2.27% vs OLS 0.89%；多空收益高出 155%；盈利能力与中期动量最重要 |

### 10.4 微观结构（可选，$y$ 下沉到日内时用）

| 编号 | 论文 | 出处 | 对应变量 | 重点参考 |
|---|---|---|---|---|
| R14 | *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books* | Zhang, Zohren & Roberts, IEEE TSP 67(11):3001-3012, 2019（arXiv:1808.03668） | $x$ | 订单簿数据组织为矩阵 + CNN/LSTM 提取微观结构特征；LSE 实盘数据上样本外表现稳定 |
| R15 | *State-dependent Hawkes processes and their application to limit order book modelling* | Morariu-Patrichi & Pakkanen, arXiv:1809.08060; Quantitative Finance 22(2), 2022 | $x$、$f$ | 状态依赖 Hawkes 过程；发现订单流自激性强烈依赖状态 |
| R16 | *LOB modeling using Hawkes processes with a state-dependent factor* | arXiv:2107.12872 | $x$、$f$ | 条件强度 = Hawkes 分量 × 状态因子；下一事件类型预测实验 |
| R17 | *Estimation of an Order Book Dependent Hawkes Process for Large Datasets* | arXiv:2307.09077 | $x$ | 数十亿级数据点的可扩展估计 |
| R18 | *State Dependent Parallel Neural Hawkes Process for LOB Event Stream Prediction and Simulation* | KDD '22, 10.1145/3534678.3539462 | $x$、$f$ | 连续时间 LSTM 并行估计各事件类型强度率 + 事件-状态交互机制 |

### 10.5 基础方法与综述

| 编号 | 论文 | 出处 | 对应变量 | 重点参考 |
|---|---|---|---|---|
| R19 | *Long Short-Term Memory* | Hochreiter & Schmidhuber, Neural Computation 9(8), 1997 | $f$ | LSTM 原始文献 |
| R20 | *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* | Devlin et al., NAACL 2019 | $x$、$c$ | 中文 BERT 骨干 |
| R21 | *XGBoost: A Scalable Tree Boosting System* | Chen & Guestrin, KDD 2016 | $f$ | L2 层表格非线性主力 |
| R22 | *Stock Market Prediction via Deep Learning Techniques: A Survey* | arXiv:2212.12717 (q-fin.GN, 2022) | 全部 | 深度学习预测方法分类学（覆盖 2011–2022 年 94 篇）；明确区分"预测"与"交易"两个子任务 |
| R23 | *A Review of Technical Methods of Machine Learning for Stock Prediction in A-share Market* | Xiang, J. Econ. Bus. Manag. 14(3):184, 2026（DOI 10.18178/joebm.2026.14.3.934） | $x$、$f$ | **A 股专门综述**：深度模型样本外 $R^2$ 可达 7.27%，传统线性模型仅 3.46%；A 股制度下的针对性技术创新 |
| R24 | *Machine Learning for Binary Classification of Daily Stock Price Movements in the Chinese A-Share Market: A Narrative Review* | Wu, Proc. ICRAFM 2026, 17:767-775（DOI 10.70267/icrafm.202617767775） | $y$ | 任务严格定义为"$T$ 日前信息预测 $T+1$ 涨跌"；**52%–60%** 样本外准确率基线；四大通病诊断 |

### 10.6 多模态融合

| 编号 | 论文 | 出处 | 对应变量 | 重点参考 |
|---|---|---|---|---|
| R25 | *Stock Movement Prediction with Multimodal Stable Fusion via Gated Cross-Attention Mechanism* (MSGCA) | arXiv:2406.06594 | $f$ | 三模态编码 + 成对门控交叉注意力；解决数据稀疏性与语义冲突 |
| R26 | *Higher Order Transformers: Enhancing Stock Movement Prediction On Multimodal Time-Series Data* | arXiv:2412.10540 | $f$ | 低秩分解 + 核注意力（线性复杂度）；encoder-decoder 交叉注意力融合 |
| R27 | *Multi-modal Attention Network for Stock Movements Prediction* (MMAN) | arXiv:2112.13593 | $f$ | intra-/inter-attention；发帖者可信度加权 |

---

## 11. 论文阅读路线建议

不是所有论文都能为四个变量提供同等程度的依据。建议按下面的路线读：

| 组别 | 论文 | 对应 | 优先级 |
|---|---|---|---|
| **第一组：整体架构与上下文融合** | TFT (R1) | $x$、$c$、$f$ | **最优先** |
| **第二组：股票关系与外部环境** | HATS (R3)、THGNN (R2) | $c$、$f$ | 优先 |
| **第三组：文本和政策上下文** | FinBERT (R5)、Deep Learning for Event-Driven Stock Prediction (R4) | $c$、$f$ | 专项 |
| **第四组：特征工程与研究方法** | Feature Selection Survey (R11)、Advances in Financial ML (R10) | $x$、$y$ | 综述 |

**特别推荐第一、二组的前三篇**。它们分别从**多源上下文融合、股票关系建模、动态关系学习**三个角度，为系统提供技术参考。

另外，2026 年发表的一篇综述也值得关注：*A survey of fundamental indicators, machine learning techniques and feature extraction techniques for stock price prediction*，系统梳理了 2014–2025 年的 54 项实证研究，涵盖 544 种基本面指标，并讨论了指标与模型的适配关系（Springer，DOI 10.1007/s44163-026-01635-z）。

---

### 附：全部参考文献（按 arXiv / DOI 索引）
