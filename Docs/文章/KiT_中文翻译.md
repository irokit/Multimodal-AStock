# KiT：基于扩散 Transformer 的金融时间序列预测基础模型

> 原文标题：KIT: A FOUNDATION MODEL FOR FINANCIAL TIME-SERIES FORECASTING USING DIFFUSION TRANSFORMERS
>
> 作者：Boyu Zhang¹\*，Haorui Li²\*  
> 单位：¹ 加州大学洛杉矶分校（UCLA），² 东南大学  
> 邮箱：bobo8496@ucla.edu，haoruileee@gmail.com  
> \* 同等贡献  
> arXiv:2609.34507v1 \[cs.LG\]，2026 年 9 月 28 日  
> 代码：https://github.com/Luciferbobo/KiT

## 摘要

金融 K 线（candlestick）预测是量化投资的基础，但由于信噪比极低、市场与标的之间异质性巨大，这一任务始终极具挑战。已有方法大多尝试引入深度学习来捕捉隐含的时间特征，但多数采用自回归形式，导致推理阶段误差累积。与此同时，通用时间序列基础模型并未针对 K 线数据的独特结构进行定制，在下游 K 线预测任务上表现不佳。为解决这些问题，我们提出 KiT——一种 K 线扩散 Transformer 基础模型，并通过流匹配（flow matching）将未来预测重新表述为条件路径生成：给定历史上下文窗口，模型生成一簇可能的未来 OHLCV 轨迹。我们在跨越多个市场和时间尺度、数十亿根 K 线上，以多种参数规模对 KiT 进行预训练。在三个市场、七种分辨率上，KiT 取得平均收益率 RankIC 0.057、平均波动率 RankIC 0.66，在所有时间尺度上均领先，并显著优于任务专用的金融预测模型和通用时间序列基础模型。代码将发布于：https://github.com/Luciferbobo/KiT。

## 1 引言

一根 K 线（candlestick bar）在固定区间内汇总开盘价、最高价、最低价、收盘价和成交量（OHLCV），通常称为 K 线（K-lines），是金融市场记录、传播和据以决策的原子单元。对 K 线的预测支撑着量化投资流程的几乎每一个环节，从 alpha 发现、组合构建，到风险控制与执行调度。然而，K 线预测仍是时间序列建模中最不“宽容”的场景之一，主要有三方面原因。

第一，信噪比极低（Fama, 1970；Lopez de Prado, 2018）。第二，数据高度异质：不同标的的绝对价格水平跨越三个数量级，各市场的波动率状态不同，同一标的在一分钟粒度和日线粒度下的表现也截然不同。第三，也是常被忽视的一点：被预测对象本质上是一个分布，而非单一数值。下游配置或风险决策真正消费的尾部风险、不确定性宽度和路径依赖，根本无法用点预测表达。

现有方法最多只解决其中一个挑战。早期深度学习工作使用 LSTM 和 GRU（Fischer & Krauss, 2018；Zhang et al., 2017），以及将 K 线图视为图像的卷积架构（Chen & Tsai, 2020）来捕捉时间依赖，但这些模型按市场和预测步长分别训练，迁移能力有限。更近期的 Transformer 预测模型，如 iTransformer（Liu et al., 2024a）、PatchTST（Nie et al., 2023）和 Temporal Fusion Transformers（Lim et al., 2021），在通用基准上取得更强结果；TFT 还预测分位数以量化不确定性。通用时间序列基础模型（Ansari et al., 2024；Das et al., 2024；Woo et al., 2024；Rasul et al., 2024；Liu et al., 2024b；Goswami et al., 2024）带来了大规模预训练，Chronos 在分词前先做数值归一化。近期领域专用模型 Kronos（Shi et al., 2026）通过在大规模多市场 K 线语料上预训练，填补了部分空白，但仍继承两个局限：它通过学习得到的量化器将每根 K 线离散化（Zhao et al., 2025），使映射有损，并让解码器可以自由生成几何上不可能的蜡烛；同时它采用自回归解码，推理时会累积误差，且推理序列越长误差越大。

与此同时，非自回归生成模型成为有前景的替代方案。在扩散类方法中，TimeGrad（Rasul et al., 2021）和 CSDI（Tashiro et al., 2021）开创了条件预测与插补；随后的 TSDiff（Kollovieh et al., 2023）、Diffusion-TS（Yuan & Qiao, 2024）和非平稳的 NsDiff（Ye et al., 2025）在标准基准上取得强劲结果。此外，流匹配变体如 FlowTS（Hu et al., 2025）和 TSFlow（Kollovieh et al., 2025）用确定性 ODE 路径取代随机扩散，实现更快采样。在金融领域，DiffSTOCK（Daiya et al., 2024）探索了用于股票预测的去噪扩散。然而，所有这些生成方法都是在同质、单领域数据上以基准规模开发和评估的，尚未被证明可作为金融市场的基础模型。

我们的出发点是：上述三个困难最好通过同时改变“生成什么、如何表示、条件从哪里进入”来联合攻克。我们将预测重新表述为条件路径生成：给定历史窗口，模型通过流匹配（Liu et al., 2023；Esser et al., 2024）的传输，一次性生成整个未来视野作为样本，而不是一次生成一根 K 线。因此不存在时间展开（rollout），从构造上消除了误差累积。为应对异质性，我们将每根 K 线重新编码为五维、无尺度、严格可逆的状态，由对数比率构成：隔夜跳空、实体、上影线、下影线和成交量。这以相对方式表示价格变动，使 5 美元的股票和 2000 美元的股票共享同一尺度。我们遵循数据本身决定条件注入方式：在窗口内恒定的信号（市场、板块、标的、时间尺度、流时间）调制每一层；逐根变化的信号（时钟、时段位置、日历、交易事件）直接加到 token 嵌入中，使其时间对齐得以保留。历史与预测范围共享同一 token 流，历史不加噪，因此注意力在整个窗口上是双向的，条件上下文被精确保留。

我们将这一设计实现为 KiT（K-line Diffusion Transformer）。它采用扩散 Transformer（Peebles & Xie, 2023）架构作为骨干，通过流匹配（Lipman et al., 2023）训练。我们在相同数据协议下训练三个参数规模（31M、101M、284M）的模型族，数据涵盖美股、中国 A 股和加密货币，从一分钟到日线七种粒度、数十亿根 K 线，归一化统计量仅在训练期拟合，避免泄漏。对标的身份和历史本身应用的无分类器引导（Ho & Salimans, 2022）提供了推理时权衡样本多样性与上下文忠实度的旋钮。在跨市场、跨标的的评估中，KiT 取得最先进的 RankIC 和 IC，大幅超越任务专用金融预测模型和通用时间序列基础模型。

我们的主要贡献如下：

- 提出 KiT，首个基于扩散的 K 线基础模型，通过流匹配将蜡烛图预测重新表述为条件路径生成，消除自回归方法固有的误差累积。
- 设计领域专用的蜡烛结构分解，可可逆地还原为 OHLCV，并配合稳健归一化与丰富的多源条件，使单个扩散模型能够跨市场、标的、时间尺度泛化。该设计无需额外 tokenizer，从而避免分词误差。
- 在来自不同市场的数十亿根 K 线上，以三种参数规模预训练 KiT，并在全面指标上取得最先进结果，在多种时间尺度上大幅超越已有基线。源码与预训练权重将公开。

## 2 相关工作

**时间序列预测。** 时间序列预测是机器学习中的基础问题，应用广泛。在金融市场中，由于信噪比低、非平稳性和重尾分布（Cont, 2001），准确预测价格动态尤其困难。经典统计方法，包括 ARIMA（Box & Jenkins, 1970）、用于波动率建模的 GARCH（Bollerslev, 1986）以及指数平滑（Hyndman et al., 2008），仍是常见基线；梯度提升树（XGBoost，Chen & Guestrin, 2016；LightGBM，Ke et al., 2017）和随机森林等机器学习方法提供了更高灵活性。但这些方法难以处理高维、非平稳的金融数据，无法捕捉复杂的跨资产依赖。此后，基于 Transformer 的模型成为主流范式：Informer（Zhou et al., 2021）、Autoformer（Wu et al., 2021）和 FEDformer（Zhou et al., 2022）提升长程注意力效率；PatchTST（Nie et al., 2023）、TimesNet（Wu et al., 2023a）和 Crossformer（Zhang & Yan, 2023）引入 patch、多周期结构和跨维度建模。值得注意的是，Zeng et al.（2023）表明单个线性层即可匹配许多 Transformer 变体，催生了面向通道的设计如 iTransformer（Liu et al., 2024a）以及 TimeMixer（Wang et al., 2024）的多尺度混合。近期工作进一步推进该领域：FreDF（Wang et al., 2025）缓解标签相关性偏差，ICTSP（Lu et al., 2025）将预测视为上下文预测，Lau et al.（2025）引入双流在线自适应。尽管取得这些进展，上述方法都面向连续序列的点预测，无法原生处理蜡烛图数据的结构化几何——其最高价、最低价、开盘价、收盘价满足严格的大小约束（Huang et al., 2024b）——也无法产生捕捉尾部风险和路径依赖的完整分布预测。

**时间序列基础模型。** 大语言模型的成功推动了在海量多领域语料上训练、用于零样本或少样本迁移的时间序列基础模型（TSFM）。代表工作包括 Chronos（Ansari et al., 2024）、TimesFM（Das et al., 2024）、Moirai（Woo et al., 2024）、MOMENT（Goswami et al., 2024）、Timer（Liu et al., 2024b）、Lag-Llama（Rasul et al., 2024）、Time-LLM（Jin et al., 2024）、Sundial（Liu et al., 2025）、FinCast（Zhu et al., 2025）和 LENS（Xu et al., 2025）。这些模型支持迁移，Chronos 等模型还使用归一化数值表示。在金融领域，Kronos（Shi et al., 2026）是首个面向 K 线数据的基础模型，通过二值球面量化对 OHLCV 分词，并在 120 亿根 K 线上自回归预训练；然而离散分词丢失了连续价格几何，自回归解码会在预测范围内累积误差（Arora et al., 2022）。补充性的金融大模型（BloombergGPT，Wu et al., 2023b；FinGPT，Yang et al., 2023）处理 NLP 任务，但不生成数值价格路径；MarS（Li et al., 2025）等市场模拟器在订单层级而非蜡烛图层级运行。KiT 同样是金融时间序列基础模型，但有根本区别：它通过流匹配在连续空间运行，而非离散 token，并以单次前向、非自回归方式生成整个预测范围。

**面向时间序列的扩散模型。** 去噪扩散模型（Ho et al., 2020；Song et al., 2021b,a）及其基于 ODE 的后继者流匹配（Lipman et al., 2023；Liu et al., 2023）构成现代生成骨干；架构上，DiT（Peebles & Xie, 2023）表明基于 Transformer 的扩散可有效扩展（Happyhorse, 2026；Seedance, 2026）。在时间序列中，TimeGrad（Rasul et al., 2021）、CSDI（Tashiro et al., 2021）、D3VAE（Li et al., 2022）和 TimeDiff（Shen & Kwok, 2023）等早期工作展示了基于扩散的预测与插补。后续进展包括 TSDiff（Kollovieh et al., 2023）、TMDM（Li et al., 2024）、mr-Diff（Shen et al., 2024）和 Diffusion-TS（Yuan & Qiao, 2024）。金融领域中，FTS-Diffusion（Huang et al., 2024a）处理不规则性与尺度不变性，但作用于日线聚合而非多分辨率蜡烛图。可控金融生成也有研究（Tanaka et al., 2025；Zhang et al., 2026）。TSFlow（Kollovieh et al., 2025）将流匹配与高斯过程先验结合，是最接近的流匹配基线；TimeDiT（Cao et al., 2025）将 DiT 与扩散结合用于通用时间序列任务，但缺乏领域专用的蜡烛结构。近期工作如 LLaDA（Nie et al., 2025）、MDLM（Sahoo et al., 2024）和 ELF（Hu et al., 2026）表明扩散模型有潜力媲美或取代自回归生成。此前没有工作将扩散基础模型应用于金融蜡烛图生成，KiT 填补了这一空白。

## 3 KiT

我们介绍 KiT：一个通过流匹配，将多步长蜡烛图预测表述为条件路径生成的基础模型。整体流程如图 1 所示：原始 OHLCV K 线被编码为无尺度的五维状态（a）；历史与预测范围被组装为单一 token 序列，并由 KiT 骨干处理（b），其重复块细节见（c）。下面先回顾流匹配预备知识（§3.1），再依次描述各组件。

### 图 1：KiT 的结构

（a）每根原始 OHLCV K 线被编码为五维对数比率状态 \(x_t=(r_{\text{gap}},r_{\text{body}},r_{\text{up}},r_{\text{dn}},v_t)\)，这是扩散模型操作的状态。其中：

\[
\begin{aligned}
r_{\text{gap}}&=\ln\frac{O_t}{C_{t-1}}, &
r_{\text{body}}&=\ln\frac{C_t}{O_t}, \\
r_{\text{up}}&=\ln\frac{H_t}{\max(O_t,C_t)}, &
r_{\text{dn}}&=\ln\frac{\min(O_t,C_t)}{L_t}, \\
v_t&=\ln\frac{V_t+1}{E_t+1}.
\end{aligned}
\]

（b）KiT 将历史段和预测段放入同一 token 序列。历史按位原样返回，只有预测段填充生成的 K 线。（c）KiT 块采用 QK-Norm 和 SwiGLU 以提升训练稳定性。窗口内恒定的信号通过共享 AdaLN 主干调制每一层；逐根变化的信号直接加到 token 嵌入中。

示意图文字要素包括：注册 token、历史 token（\(L_c\)）、目标 token（\(L_h\)）；身份信号（市场、板块、标的、尺度）；流时间 \(t\)（正弦编码 + MLP）；共享 AdaLN：\(c_{\text{ctx}}=\text{AdaLN}(t=0)\)，\(c_{\text{tgt}}=\text{AdaLN}(t)\)；流匹配目标：\(z_t=(1-t)x+t\epsilon,\ t\sim\text{sigmoid}(\mathcal{N}(0,1))\)，损失在目标 K 线上计算 \(\mathcal{L}=\lVert v_\theta-(\epsilon-x)\rVert_2^2\)；逐根条件：clock、session、day-of-week、month、year-of-day、event，按 token 角色选择并加 Per-layer bias，\((\beta_1,\gamma_1,\alpha_1,\beta_2,\gamma_2,\alpha_2)=\text{split}(\text{mod})\)，目标 token 用 \(c_{\text{tgt}}\)，注册与上下文 token 用 \(c_{\text{ctx}}\)；输出头为 Linear(d→5) → \(v_\theta\)；网络含 RMSNorm、带 RoPE 与 QK-Norm 的自注意力、SwiGLU FFN，块数为 \(N\)。

### 3.1 预备知识

流匹配（Liu et al., 2023；Esser et al., 2024）定义数据 \(x_0\sim p_{\text{data}}\) 与噪声 \(\epsilon\sim\mathcal N(0,I)\) 之间沿线性插值路径的确定性传输。流时间 \(t\in[0,1]\) 下的加噪状态为

\[
z_t=(1-t)x_0+t\epsilon. \tag{1}
\]

因此真实速度场为 \(v^*=\epsilon-x_0\)。神经网络 \(v_\theta(z_t,t)\) 通过最小化均方误差来预测该速度：

\[
\mathcal L_{\text{RF}}=\mathbb E_{t,x_0,\epsilon}\!\left[\left\lVert v_\theta(z_t,t)-(\epsilon-x_0)\right\rVert_2^2\right], \tag{2}
\]

其中 \(t\) 从 logit-normal 分布采样，\(t=\sigma(\mathcal N(0,1))\)，使训练集中于中等噪声水平（Esser et al., 2024）。推理时，用 Euler 求解器将学习到的 ODE \(dz_t=v_\theta(z_t,t)\,dt\) 从 \(z_1=\epsilon\) 积分回 \(z_0\approx x_0\)，得到样本。

### 3.2 KiT 序列编码

原始 OHLCV 值并不适合作为扩散状态。绝对价格在不同标的间跨越三个数量级，波动率状态随时间尺度变化，成交量单位因市场而异。简单归一化到零均值并不能消除这些异质性：两个标准化后开盘价相同的标的，其价格与影线的比例仍可能天差地别。

因此，我们将每根蜡烛分解为五维对数比率状态 \(x_t\in\mathbb R^5\)（图 1(a)）：

\[
x_t=
\begin{pmatrix}
r_{\text{gap}}\\ r_{\text{body}}\\ r_{\text{up}}\\ r_{\text{dn}}\\ v
\end{pmatrix}_t
=
\begin{pmatrix}
\ln(O_t/C_{t-1})\\
\ln(C_t/O_t)\\
\ln\!\big(H_t/\max(O_t,C_t)\big)\\
\ln\!\big(\min(O_t,C_t)/L_t\big)\\
\ln\!\big((V_t+1)/(E_t+1)\big)
\end{pmatrix}, \tag{3}
\]

其中 \(E_t\) 是成交量的严格因果指数移动平均（EMA）。该编码有三个关键性质。（i）可逆性：给定前收盘价 \(C_{t-1}\)，五个坐标可通过闭式指数链恢复 \((O,H,L,C,V)_t\)，不丢失信息。（ii）无尺度性：每个坐标都是对数比率，表示对绝对价格水平和成交量乘性缩放不变，使单一模型可跨标的与市场。（iii）结构合法性：上下影线坐标由构造满足 \(r_{\text{up}}\ge0\) 与 \(r_{\text{dn}}\ge0\)。生成时简单截断（clamp）即可强制该约束，保证解码出的每根蜡烛满足 \(H_t\ge\max(O_t,C_t)\) 且 \(L_t\le\min(O_t,C_t)\)。

进入模型前，每个坐标按（市场、时间尺度、特征）的稳健统计量归一化：先做中位数绝对偏差（MAD）缩放，再做 tanh 软截断以限制取值范围，从而在不丢弃异常值的前提下保证训练稳定。

### 3.3 KiT 架构

KiT 将输入排列为一条扁平序列（图 1(b)）：

\[
[\,\underbrace{r_1,\ldots,r_{n_r}}_{\text{register}},\;
\underbrace{x^{\text{ctx}}_1,\ldots,x^{\text{ctx}}_{L_c}}_{\text{context}},\;
\underbrace{z^{\text{tgt}}_1,\ldots,z^{\text{tgt}}_{L_h}}_{\text{target}}\,] . \tag{4}
\]

\(n_r\) 个注册 token（register）是可学习参数，作为全局注意力汇聚点（sink）和信息聚合器。上下文段包含 \(L_c\) 根干净（未加噪）的历史 K 线；目标段包含 \(L_h\) 根未来 K 线，训练时携带噪声 \(z_t\)，推理时为纯高斯噪声。每根五维 K 线通过线性层投影到模型维度 \(d\)，并逐元素加上角色嵌入 \(e_{\text{role}}\in\{e_{\text{ctx}},e_{\text{tgt}}\}\) 和一组日历嵌入。历史永不加噪，并在输出处按位原样返回，因此上下文信息被精确保留。

KiT 接收两类条件信号，并按其粒度采用不同机制处理。窗口内恒定（身份）信号，如市场、板块、标的、时间尺度标识，各自映射为可学习嵌入，并求和为单一基础条件向量 \(c_{\text{base}}\in\mathbb R^d\)。遵循 PixArt-\(\alpha\) 的共享 AdaLN 设计（Chen et al., 2024），一个浅层 MLP 将 \(c_{\text{base}}\) 与正弦流时间嵌入 \(e_t\) 之和映射为一组调制参数，广播到每个 Transformer 层。关键在于，该主干被计算两次：一次使用实际流时间 \(t\)，生成作用于目标 token 的调制 \(c_{\text{tgt}}\)；一次使用 \(t=0\)，生成作用于上下文 token 的调制 \(c_{\text{ctx}}\)。对上下文令 \(t=0\) 是自然的：历史 K 线没有噪声，其调制应对应流的干净数据端。这种双重计算成本可忽略，因为主干 MLP 共享且轻量，却为每种 token 角色提供了适当校准的归一化统计量。逐根（日历）信号，包括傅里叶编码的日内时间、时段位置、星期几、事件标记、月份和年内天数，逐根变化且在推理时可确定性获知。这些信号被嵌入后，在第一个 Transformer 层之前直接加到 token 表示上，既保持时间对齐，又不膨胀 AdaLN 参数量。

在最后一层 Transformer 之后，仅提取 \(L_h\) 个目标位置的隐藏状态。它们经过 RMSNorm，由来自 \(c_{\text{tgt}}\) 的最终一组 AdaLN 参数调制，再由线性层投影回五维，得到速度预测 \(\hat v\in\mathbb R^{L_h\times5}\)。

### 3.4 KiT 块

每层 Transformer 遵循图 1(c) 所示的 KiT 块设计，在标准 DiT 块（Peebles & Xie, 2023）基础上扩展出角色感知的双重调制。

在第 \(l\) 层，token 的调制向量按其角色选择，并加上逐层可学习偏置：

\[
m_l=\text{select}(\text{role},c_{\text{ctx}},c_{\text{tgt}})+b_l, \tag{5}
\]

其中 \(b_l\) 初始化为零。向量 \(m_l\) 被拆分为六组调制参数 \((\beta_1,\gamma_1,\alpha_1,\beta_2,\gamma_2,\alpha_2)\)，每组维度为 \(d\)。

注意力前路径对 RMSNorm（Zhang & Sennrich, 2019）施加仿射调制：

\[
x \leftarrow x+\alpha_1\odot \text{Attn}\big(\text{RMSNorm}(x)\odot(1+\gamma_1)+\beta_1\big), \tag{6}
\]

其中 Attn 表示双向多头自注意力，使用旋转位置编码（RoPE）（Su et al., 2024），并对查询和键施加 QK-Norm（Henry et al., 2020）以提升训练稳定性。注意力不是因果的：每个 token（包括未来 token）都关注完整序列，使模型能够利用加噪预测段内的 K 线间依赖。

注意力后路径结构对称：

\[
x \leftarrow x+\alpha_2\odot \text{SwiGLU}\big(\text{RMSNorm}(x)\odot(1+\gamma_2)+\beta_2\big), \tag{7}
\]

用 SwiGLU（Shazeer, 2020）前馈网络替代标准 MLP。

AdaLN 主干中所有产生门控标量（\(\alpha_1,\alpha_2\)）的输出投影，以及逐层偏置 \(b_l\)，均初始化为零。因此训练开始时每个块都相当于恒等映射，\(v_\theta(\cdot)=0\) 与输入无关。这确保初始速度预测为零，使模型从定义良好的起点出发，避免训练早期出现幅度大但无信息量的梯度更新（Peebles & Xie, 2023）。

### 3.5 训练与推理

**训练目标。** 损失是式（2）的掩码 MSE，仅在 \(L_h\) 个目标位置计算：

\[
\mathcal L=\mathbb E_{t,x_0,\epsilon}\!\left[\frac{1}{L_h}\sum_{i=1}^{L_h}\left\lVert v_\theta(z_t,t)_i-(\epsilon_i-x_{0,i})\right\rVert_2^2\right], \tag{8}
\]

其中上下文 token 参与注意力，但不计入损失。流时间 \(t\) 通过 logit-normal 调度采样。

**面向 KiT 的无分类器引导。** 我们设计一个针对蜡烛图预测定制的无分类器引导（CFG）机制来调整预测分布（Ho & Salimans, 2022）。具体地，训练时采用三种随机条件丢弃方案：标的与板块嵌入替换为共享的 [UNK] token；所有身份信号（市场、板块、标的、时间尺度）替换为 [NULL] 向量；整个历史上下文置零。

**推理。** 测试时，从 \(z_1=\epsilon\sim\mathcal N(0,I)\) 开始，用 Euler 求解器积分学习到的 ODE。为利用两条条件轴，我们施加双重无分类器引导：

\[
\hat v=v_\theta+(w_{\text{id}}-1)\big(v_\theta-v^{\emptyset}_{\text{id}}\big)+(w_{\text{hist}}-1)\big(v_\theta-v^{\emptyset}_{\text{hist}}\big), \tag{9}
\]

其中 \(v^{\emptyset}_{\text{id}}\) 与 \(v^{\emptyset}_{\text{hist}}\) 分别是丢弃身份条件和丢弃历史条件时的速度预测，\(w_{\text{id}},w_{\text{hist}}\ge1\) 控制各轴的引导强度。抽取 \(M\) 个独立样本，并各自通过式（3）的可逆映射解码，得到 \(M\) 条可能的 OHLCV 轨迹组成的集合，任何分布式统计量都可从中直接计算。

## 4 实验

为评估 KiT 的有效性，我们收集多个市场十年的蜡烛图数据，并构建三种参数规模的模型（§4.1）。我们评估收益预测与波动率预测性能（§4.2），并开展回测（§4.3）。随后通过消融研究验证 KiT 各组件的设计选择（§4.4 与附录 E）。

### 4.1 实验设置

我们从三个市场、七种时间尺度收集 OHLCV K 线：1、5、15、30 分钟，1、2 小时和 1 天。中国 A 股覆盖 3,914 个标的，美股覆盖 888 个标的，加密货币覆盖 28 个产品，时间均为 2016 年 8 月 1 日至 2026 年 4 月 10 日。将一分钟源数据聚合到更粗网格后，合并树包含 4,830 个标的、30 亿根 K 线。价格采用后复权。归一化统计量（各市场、各时间尺度的 MAD 尺度）仅在训练期拟合。

**表 1：按分辨率划分的收益预测。** 在测试窗口内跨三个市场评估。每项为预测的平均终点收益与实现收益（收盘对收盘对数收益之和）之间的 RankIC。

| 配置 | 1m ↑ | 5m ↑ | 15m ↑ | 30m ↑ | 1h ↑ | 2h ↑ | 1d ↑ | 均值 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KiT | .0215 | .0576 | .0526 | .0474 | .0383 | .0651 | .1168 | .0571 |
| Kronos-base | .0158 | .0426 | .0442 | −.0064 | −.0128 | .0514 | .1046 | .0342 |
| Kronos-base-FT | .0192 | .0536 | .0484 | .0408 | .0304 | .0622 | .1101 | .0521 |
| Sundial | .0148 | .0386 | .0434 | −.0082 | −.0046 | −.0214 | .0837 | .0209 |
| Chronos-Bolt extended | −.0362 | .0088 | .0186 | −.0964 | −.0068 | −.2159 | .0052 | −.0461 |
| Chronos-2 | .0168 | .0286 | .0362 | −.0184 | −.0162 | −.0648 | .0556 | .0054 |
| TimesFM 2.5 | .0126 | .0284 | −.0160 | −.0797 | −.0089 | −.0747 | .0116 | −.0181 |
| TimesFM 3 | .0046 | .0338 | .0374 | −.0168 | .0294 | −.0586 | .0479 | .0111 |
| Historical return bootstrap | −.0296 | −.0128 | −.0346 | .0267 | .0341 | .0020 | .0982 | .0120 |
| TimeGrad adapted | .0136 | .0088 | .0362 | .0046 | −.0248 | .0574 | .0792 | .0250 |
| Diffusion-TS adapted | .0090 | .0284 | .0206 | .0292 | −.0746 | .0198 | −.1654 | −.0190 |
| TSFlow adapted | .0174 | .0554 | .0466 | .0228 | .0102 | .0596 | .0673 | .0399 |

**表 2：按分辨率划分的波动率预测。** 在测试窗口内跨三个市场评估。每项为预测的平均实现波动率与实现样本波动率之间的 RankIC。

| 配置 | 1m ↑ | 5m ↑ | 15m ↑ | 30m ↑ | 1h ↑ | 2h ↑ | 1d ↑ | 均值 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KiT | .7599 | .6947 | .6900 | .5919 | .5958 | .6652 | .6225 | .6600 |
| Kronos-base | .5900 | .4934 | .3955 | .3049 | .4699 | .5281 | .4498 | .4617 |
| Kronos-base-FT | .6193 | .5478 | .4466 | .3671 | .4974 | .5306 | .4727 | .4974 |
| Sundial | .6024 | .5477 | .5164 | .4591 | .5691 | .5534 | .4486 | .5281 |
| Chronos-Bolt extended | .5766 | .4821 | .4113 | .4289 | .3543 | .3797 | .3310 | .4234 |
| Chronos-2 | .4427 | .3944 | .3671 | .4092 | .4264 | .4452 | .2260 | .3873 |
| TimesFM 2.5 | .5184 | .4609 | .4435 | .4537 | .5407 | .4688 | .3096 | .4565 |
| TimesFM 3 | .3870 | .4655 | .4117 | .3474 | .4470 | .3977 | .2507 | .3867 |
| GARCH | .3520 | .5940 | .6469 | .4850 | .5842 | .5681 | .4255 | .5222 |
| TimeGrad adapted | .0736 | .1967 | .0056 | −.1586 | .5201 | .4418 | .1702 | .1785 |
| Diffusion-TS adapted | .4462 | .1787 | .1483 | .0246 | .4236 | .3488 | .4563 | .2895 |
| TSFlow adapted | .3244 | .3230 | .4043 | .5658 | .5290 | .3648 | .5250 | .4338 |

训练使用截至 2023 年 12 月 31 日的所有 K 线。验证期为 2024 年 1 月 1 日至 2025 年 12 月 31 日。测试窗口为 2026 年 1 月 1 日至 2026 年 4 月 10 日。训练采用 AdamW（\(\beta_1=0.9\)，\(\beta_2=0.95\)，weight decay 0.1）、BF16、全局 batch 4,096、梯度裁剪 1.0，以及衰减 0.9999 的参数 EMA。峰值学习率 \(10^{-4}\)，前 1,000 次更新为 warmup。训练使用 128 张 NVIDIA H200 GPU，直到监控的各（市场，时间尺度）桶等权平均的验证损失不再改善。我们在共享数据协议下实例化三种规模：KiT-S（31M）、KiT-M（101M）和 KiT-L（284M）。后续所有评估使用最大参数版本，记为 KiT。

更多模型设置细节见附录 A.1。推理时抽取 16 个样本并取平均作为预测轨迹。无分类器引导权重默认为 1；CFG 消融见附录 D。

我们用信息系数（IC）（Grinold, 1989；Lopez de Prado, 2018）和秩信息系数（RankIC）（Spearman, 1904）评估预测。IC 是预测与结果的横截面 Pearson 相关系数；RankIC 是相应的 Spearman 秩相关系数。IC 与 RankIC 越高越好。我们将 KiT 与近期最先进的时间序列预测方法比较，包括金融基础模型和通用时间序列模型。基线实现细节见附录 A.2。

**图 2：** 三市场、七种分辨率下波动率的平均 RankIC 与 IC（柱状比较 KiT、Kronos-base、Kronos-base-FT、Sundial、Chronos-Bolt、Chronos-2、TimesFM 2.5、TimesFM 3、GARCH、TimeGrad、Diffusion-TS、TSFlow；分值范围约 0.0–0.6）。

### 4.2 预测结果

**收益预测。** 表 1 报告测试窗口（2026 年 1 月 1 日至 2026 年 4 月 10 日）内七种分辨率下预测终点收益的 RankIC。KiT 取得最佳平均 RankIC 0.0571 与最佳平均 IC 0.0491，并在从一分钟（0.0215）到日线（0.1168）的每种分辨率上领先。与该指标上最强的金融基础模型 Kronos-base-FT 相比，平均 RankIC 从 0.0521 升至 0.0571（相对提升约 10%），平均 IC 从 0.0247 升至 0.0491。收益 IC 方面最接近的基线是 TimeGrad（0.0446），相对提升约 10%；TSFlow（0.0399）和 Kronos-base（0.0342）的 RankIC 落后更多。各分辨率收益 IC 见附录 C。

**波动率预测。** 表 2 中，KiT 取得最佳平均 RankIC 0.6600 与最佳平均 IC 0.6797，并在每种分辨率上领先。相对最强基线，RankIC 比 Sundial（0.5281）高 +0.132（相对约 25%），IC 比 GARCH（0.5470）高 +0.133（相对约 24%）。RankIC 上 GARCH（0.5222）与 Kronos-base-FT（0.4974）紧随其后。平均波动率 IC 见图 2；各分辨率波动率 IC 见附录 C。

我们给出若干 OHLCV 预测样本以展示 KiT 的真实预测能力。灰色蜡烛为历史；彩色蜡烛为实现的未来。线条是生成收盘价的中位数，带为收盘价的分位数区间。如图 3 所示，KiT 能识别市场开盘、收盘等关键时间事件，预测结果在这些时点呈现明显的价格波动和成交量激增。此外，该能力跨不同时间尺度与产品一致泛化，也正是日历注入设计想要产生的行为。更多预测结果与价格序列预测见附录 C。

**图 3：KiT 的定性蜡烛图预测。** 示例包括 601318.SH 1h（训练期 2023-09-15、验证期 2024-06-14）与 002594.SZ 15m（训练期 2023-11-10、验证期 2025-01-17）。灰色蜡烛为历史；蓝色和紫色为预测，红色和绿色为真实值；线条为预测收盘中位数，阴影为 q05–q95 区间。

### 4.3 回测

为进一步验证 KiT 的实际适用性，我们力求得到一个交易结果。因此，按预测终点收益对标的排序，在 A 股上回测一年期（2025.05–2026.04）的多头组合。Top-N 与调仓频率在验证集上选择后固定。跳过会在涨停处成交的买入。成本为买入 12.5 bp、卖出 22.5 bp（佣金 2.5 bp，印花税 10 bp，每边滑点 10 bp）。

图 4 显示两种时间尺度扣除成本后的回测结果。KiT 组合最终高于同组标的的等权组合，也高于单标的中位数买入持有，并相对沪深 300 与中证 500 均显示超额收益。测试年化净收益在 5 分钟 K 线上为 +65.2%（Sharpe 1.70），在 2 小时 K 线上为 +64.4%（Sharpe 2.46）。

**图 4：基于收益的多头回测，一年期，使用 KiT 预测两种时间尺度。** （a）5 分钟；（b）2 小时。曲线对比 CSI 300、CSI 500、最佳单产品、中位数单产品、等权 universe 与 KiT，纵轴为累计净收益（%）。

### 4.4 消融研究

**无分类器引导。** 我们在附录 D 中研究 CFG 在 KiT 上的作用。身份引导和历史引导移动的是同一集合的不同边际。在式（9）中，提高 \(w_{\text{id}}\) 将样本拉向每个产品典型的波动率，而提高 \(w_{\text{hist}}\) 将终点收益拉向近期窗口。

**模型规模。** 为评估 KiT 的缩放能力，我们在同一数据集上训练 KiT 家族的不同变体：KiT-S、KiT-M 和 KiT-L。KiT-L 的性能已在 §4 中给出。我们观察到，增加参数量在收益预测和波动率预测上都带来适度提升，表明在该数据规模下放大模型尺寸可提升整体性能（Chickering et al., 2026；Hoffmann et al., 2022）（附录 B）。我们还对蜡烛表示和条件注入开展消融，以证明 KiT 各组件设计的合理性，详见附录 E。

## 5 结论

我们提出 KiT——一个利用流匹配扩散 Transformer 建模蜡烛图路径的新框架。我们设计了严格保持蜡烛图几何的五维 OHLCV 表示，并针对扩散模型的固有性质定制了通用的条件注入机制。在多个市场、多种时间尺度、七种分辨率上的全面评估表明，KiT 在收益预测与波动率预测上均显著优于以往方法。此外，理论回测表明其生成的路径预测具有很强的经济相关性。

未来扩展包括整合更高维数据以及面向下游任务的微调。由于无需离散 tokenizer，KiT 可以无缝容纳高维输入，如 Level-3 限价订单簿数据和 alpha 因子。KiT 提供了一个稳健的基础模型，探索有针对性的微调仍是后续研究的有前景方向。

## 参考文献

1. Abdul Fatir Ansari et al. “Chronos: Learning the language of time series.” *Transactions on Machine Learning Research*, 2024. https://openreview.net/forum?id=gerNCVqqtR
2. Abdul Fatir Ansari et al. “Chronos-2: From univariate to universal forecasting.” arXiv:2510.15821, 2025. https://arxiv.org/abs/2510.15821
3. Kushal Arora et al. “Why exposure bias matters: An imitation learning perspective of error accumulation in language generation.” *Findings of ACL 2022*, pp. 700–710. doi:10.18653/v1/2022.findings-acl.58
4. Tim Bollerslev. “Generalized autoregressive conditional heteroskedasticity.” *Journal of Econometrics*, 31(3):307–327, 1986.
5. George E. P. Box and Gwilym M. Jenkins. *Time Series Analysis: Forecasting and Control*. Holden-Day, 1970.
6. Defu Cao et al. “TimeDiT: General-purpose diffusion transformers for time series foundation model.” arXiv:2409.02322, 2025.
7. Jun-Hao Chen and Yun-Cheng Tsai. “Encoding candlesticks as images for pattern classification using convolutional neural networks.” *Financial Innovation*, 6(1):26, 2020. doi:10.1186/s40854-020-00187-0
8. Junsong Chen et al. “PixArt-α: Fast training of diffusion transformer for photorealistic text-to-image synthesis.” ICLR 2024.
9. Tianqi Chen and Carlos Guestrin. “XGBoost: A scalable tree boosting system.” KDD 2016, pp. 785–794.
10. Kyle Chickering et al. “Abra: Scaling diffusion image training,” 2026. https://arxiv.org/abs/2608.17286
11. Rama Cont. “Empirical properties of asset returns: Stylized facts and statistical issues.” *Quantitative Finance*, 1(2):223–236, 2001.
12. Divyanshu Daiya, Monika Yadav, and Harshit Singh Rao. “DiffSTOCK: Probabilistic relational stock market predictions using diffusion models.” ICASSP 2024, pp. 7335–7339.
13. Abhimanyu Das et al. “A decoder-only foundation model for time-series forecasting.” ICML 2024, PMLR 235:10148–10167.
14. Patrick Esser et al. “Scaling rectified flow transformers for high-resolution image synthesis.” ICML 2024, PMLR 235:12606–12633.
15. Eugene F. Fama. “Efficient capital markets: A review of theory and empirical work.” *The Journal of Finance*, 25(2):383–417, 1970.
16. Thomas Fischer and Christopher Krauss. “Deep learning with long short-term memory networks for financial market predictions.” *EJOR*, 270(2):654–669, 2018.
17. Google Research. “TimesFM 2.5: Official model card,” 2025. https://huggingface.co/google/timesfm-2.5-200m-pytorch
18. Google Research. “TimesFM 3.0: Official model card,” 2026. https://huggingface.co/google/timesfm-3.0-pytorch
19. Mononito Goswami et al. “MOMENT: A family of open time-series foundation models.” ICML 2024, PMLR 235:16115–16152.
20. Richard C. Grinold. “The fundamental law of active management.” *The Journal of Portfolio Management*, 15(3):30–37, 1989.
21. Team Happyhorse. “Happyhorse 1.0.” Video Generation Platform, 2026.
22. Alex Henry et al. “Query-key normalization for transformers.” *Findings of EMNLP 2020*, pp. 4246–4253.
23. Jonathan Ho and Tim Salimans. “Classifier-free diffusion guidance.” arXiv:2207.12598, 2022.
24. Jonathan Ho, Ajay Jain, and Pieter Abbeel. “Denoising diffusion probabilistic models.” NeurIPS 2020, pp. 6840–6851.
25. Jordan Hoffmann et al. “An empirical analysis of compute-optimal large language model training.” NeurIPS 2022, pp. 30016–30030.
26. Keya Hu et al. “ELF: Embedded language flows.” arXiv:2605.10938, 2026.
27. Yang Hu et al. “FlowTS: Time series generation via rectified flow.” arXiv:2411.07506, 2025 (v3).
28. Hongbin Huang, Minghua Chen, and Xiao Qiao. “Generative learning for financial time series with irregular and scale-invariant patterns.” ICLR 2024a.
29. Wenyang Huang, Huiwen Wang, and Shanshan Wang. “A structural VAR and VECM modeling method for open-high-low-close data contained in candlestick chart.” *Financial Innovation*, 10(1):97, 2024b.
30. Rob J. Hyndman et al. *Forecasting with Exponential Smoothing: The State Space Approach*. Springer, 2008.
31. Ming Jin et al. “Time-LLM: Time series forecasting by reprogramming large language models.” ICLR 2024.
32. Guolin Ke et al. “LightGBM: A highly efficient gradient boosting decision tree.” NeurIPS 2017.
33. Marcel Kollovieh et al. “Predict, refine, synthesize: Self-guiding diffusion models for probabilistic time series forecasting.” NeurIPS 2023, pp. 28341–28364.
34. Marcel Kollovieh et al. “Flow matching with gaussian process priors for probabilistic time series forecasting.” ICLR 2025.
35. Ying-yee Ava Lau, Zhiwen Shao, and Dit-Yan Yeung. “Fast and slow streams for online time series forecasting without information leakage.” ICLR 2025.
36. Junjie Li et al. “MarS: A financial market simulation engine powered by generative foundation model.” ICLR 2025.
37. Yan Li et al. “Generative time series forecasting with diffusion, denoise, and disentanglement.” NeurIPS 2022, pp. 23009–23022.
38. Yuxin Li et al. “Transformer-modulated diffusion models for probabilistic multivariate time series forecasting.” ICLR 2024.
39. Bryan Lim et al. “Temporal fusion transformers for interpretable multi-horizon time series forecasting.” *International Journal of Forecasting*, 37(4):1748–1764, 2021.
40. Yaron Lipman et al. “Flow matching for generative modeling.” ICLR 2023.
41. Xingchao Liu, Chengyue Gong, and Qiang Liu. “Flow straight and fast: Learning to generate and transfer data with rectified flow.” ICLR 2023.
42. Yong Liu et al. “iTransformer: Inverted transformers are effective for time series forecasting.” ICLR 2024a.
43. Yong Liu et al. “Timer: Generative pre-trained transformers are large time series models.” ICML 2024b, PMLR 235:32369–32399.
44. Yong Liu et al. “Sundial: A family of highly capable time series foundation models.” ICML 2025, PMLR 267:39295–39317.
45. Marcos Lopez de Prado. *Advances in Financial Machine Learning*. John Wiley & Sons, 2018.
46. Jiecheng Lu, Yan Sun, and Shihao Yang. “In-context time series predictor.” ICLR 2025.
47. Shen Nie et al. “Large language diffusion models.” NeurIPS 2025.
48. Yuqi Nie et al. “A time series is worth 64 words: Long-term forecasting with transformers.” ICLR 2023.
49. William Peebles and Saining Xie. “Scalable diffusion models with transformers.” ICCV 2023, pp. 4195–4205.
50. Kashif Rasul et al. “Autoregressive denoising diffusion models for multivariate probabilistic time series forecasting.” ICML 2021, PMLR 139:8857–8868.
51. Kashif Rasul et al. “Lag-Llama: Towards foundation models for probabilistic time series forecasting.” arXiv:2310.08278, 2024 (v3).
52. Subham Sekhar Sahoo et al. “Simple and effective masked diffusion language models.” NeurIPS 2024.
53. Team Seedance. “Seedance 2.0: Advancing video generation for world complexity,” 2026. arXiv:2604.14148.
54. Noam Shazeer. “GLU variants improve transformer.” arXiv:2002.05202, 2020.
55. Lifeng Shen and James Kwok. “Non-autoregressive conditional diffusion models for time series prediction.” ICML 2023, PMLR 202:31016–31029.
56. Lifeng Shen, Weiyu Chen, and James Kwok. “Multi-resolution diffusion models for time series forecasting.” ICLR 2024.
57. Jingzhe Shi et al. “Scaling law for time series forecasting.” NeurIPS 2024, pp. 83314–83344.
58. Yu Shi et al. “Kronos: A foundation model for the language of financial markets.” *AAAI*, 40(30):25366–25373, 2026.
59. Jiaming Song, Chenlin Meng, and Stefano Ermon. “Denoising diffusion implicit models.” ICLR 2021a.
60. Yang Song et al. “Score-based generative modeling through stochastic differential equations.” ICLR 2021b.
61. Charles Spearman. “The proof and measurement of association between two things.” *The American Journal of Psychology*, 15(1):72–101, 1904.
62. Jianlin Su et al. “RoFormer: Enhanced transformer with rotary position embedding.” *Neurocomputing*, 568:127063, 2024.
63. Yuki Tanaka et al. “CoFinDiff: Controllable financial diffusion model for time series generation.” IJCAI 2025, pp. 9357–9365.
64. Yusuke Tashiro et al. “CSDI: Conditional score-based diffusion models for probabilistic time series imputation.” NeurIPS 2021, pp. 24804–24816.
65. Hao Wang et al. “FreDF: Learning to forecast in the frequency domain.” ICLR 2025.
66. Shiyu Wang et al. “TimeMixer: Decomposable multiscale mixing for time series forecasting.” ICLR 2024.
67. Gerald Woo et al. “Unified training of universal time series forecasting transformers.” ICML 2024, PMLR 235:53140–53164.
68. Haixu Wu et al. “Autoformer: Decomposition transformers with auto-correlation for long-term series forecasting.” NeurIPS 2021, pp. 22419–22430.
69. Haixu Wu et al. “TimesNet: Temporal 2D-variation modeling for general time series analysis.” ICLR 2023a.
70. Shijie Wu et al. “BloombergGPT: A large language model for finance.” arXiv:2303.17564, 2023b.
71. Yuanjian Xu et al. “LENS: Large pre-trained transformer for exploring financial time series regularities.” ACM ICAIF 2025, pp. 771–778.
72. Hongyang Yang, Xiao-Yang Liu, and Christina Dan Wang. “FinGPT: Open-source financial large language models.” arXiv:2306.06031, 2023.
73. Weiwei Ye, Zhuopeng Xu, and Ning Gui. “Non-stationary diffusion for probabilistic time series forecasting.” ICML 2025, PMLR 267:72112–72130.
74. Xinyu Yuan and Yan Qiao. “Diffusion-TS: Interpretable diffusion for general time series generation.” ICLR 2024.
75. Ailing Zeng et al. “Are transformers effective for time series forecasting?” AAAI 2023, pp. 11121–11128.
76. Biao Zhang and Rico Sennrich. “Root mean square layer normalization.” NeurIPS 2019.
77. Liheng Zhang, Charu Aggarwal, and Guo-Jun Qi. “Stock price prediction via discovering multi-frequency trading patterns.” KDD 2017, pp. 2141–2149.
78. Yingxiao Zhang et al. “TF-CoDiT: Conditional time series synthesis with diffusion transformers for treasury futures.” arXiv:2601.11880, 2026.
79. Yunhao Zhang and Junchi Yan. “Crossformer: Transformer utilizing cross-dimension dependency for multivariate time series forecasting.” ICLR 2023.
80. Yue Zhao, Yuanjun Xiong, and Philipp Krähenbühl. “Image and video tokenization with binary spherical quantization.” ICLR 2025.
81. Haoyi Zhou et al. “Informer: Beyond efficient transformer for long sequence time-series forecasting.” AAAI 2021, pp. 11106–11115.
82. Tian Zhou et al. “FEDformer: Frequency enhanced decomposed transformer for long-term series forecasting.” ICML 2022, PMLR 162:27268–27286.
83. Zhuohang Zhu et al. “FinCast: A foundation model for financial time-series forecasting.” ACM CIKM 2025, pp. 4539–4549.

## 附录 A 实验细节

### A.1 模型族

表 3 列出 KiT-S/M/L 家族。所有模型采用相同的七种分辨率训练。不同 K 线时间尺度使用不同的历史与预测窗口长度，具体设置见表 4。该多尺度窗口配置的设计理由是在模型计算成本与金融时间序列内在物理动态之间建立最优平衡。

**表 3：模型配置。**

| 配置 | KiT-S | KiT-M | KiT-L |
|---|---:|---:|---:|
| 参数量 | 31.0M | 101.0M | 283.7M |
| 层数 | 8 | 13 | 21 |
| 宽度 | 512 | 768 | 1,024 |
| 头数 | 4 | 6 | 8 |
| FFN | 1,408 | 2,048 | 2,816 |
| 步数 | 50k | 50k | 50k |

**表 4：窗口大小。**

| 分辨率 | 历史 | 预测 |
|---|---:|---:|
| 1 分钟 | 1,200 | 120 |
| 5 分钟 | 960 | 96 |
| 15 分钟 | 800 | 64 |
| 30 分钟 | 640 | 40 |
| 1 小时 | 400 | 20 |
| 2 小时 | 360 | 20 |
| 1 天 | 250 | 20 |

### A.2 基线实现

以下设置描述仅使用收盘价的基线。正文 RankIC 表与附录 C 采用同一比较方式。每个方法只接收观测到的历史，并预测对应分辨率的预测范围。对采样得到的收盘价路径，计算其终点收盘对收盘对数收益以及单根 K 线对数收益的样本标准差。在计算横截面 IC 或 RankIC 之前，先对 \(K\) 条路径的这两个统计量取平均。Sundial、统计基线和三个改编的生成模型使用 \(K=16\)。下述 Chronos 与 TimesFM 接口提供单点路径（\(K=1\)）；其波动率分数为该路径的时间变异性。边缘分位数不被视为独立的联合路径样本。所有这些验证运行记录推理种子 91000。

- **Kronos。** 官方 Kronos（Shi et al., 2026）发布包含 102M 参数的 base 检查点。我们用其官方收盘通道评估该公开 Kronos-base 模型，\(K=8\) 个样本。Kronos-base-FT 是相同架构在我们混合市场训练划分上微调所得；记录测试集分数最佳的检查点。
- **Sundial。** 使用公开的 128M 参数 `thuml/sundial-base-128m` 检查点（Liu et al., 2025），不做额外训练。模型接收原始单位的单变量收盘价，无未来协变量。其原生生成接口以 FP32 产生 16 条未来收盘价路径，预测长度设为评估步长。此处最长步长 120 根，在模型原生 720 根预测上限内。
- **Chronos-Bolt extended。** 验证运行使用 `amazon/chronos-bolt-small`（48M 参数）（Ansari et al., 2024），BF16，不微调。它接收观测到的收盘序列，返回边缘预测。验证适配器在 `mean_quantile_forecast` 下记录单点读数。“extended”设置覆盖完整请求步长，包括超过其原生 64 根输出块的 96 与 120 根步长。所得序列作为一条点路径评分，而非祖先采样集合。
- **Chronos-2。** 使用公开的 `amazon/chronos-2` 检查点（Ansari et al., 2025），不做金融微调。仅收盘适配器根据每个标的观测历史预测。验证运行使用 BF16，每例记录一个点预测。其返回的收盘序列在统一评分接口下同时提供终点收益与步长内波动率读数。
- **TimesFM 2.5 与 TimesFM 3。** 使用 `google/timesfm-2.5-200m-pytorch` 与 `google/timesfm-3.0-pytorch`（Google Research, 2025; 2026）作为公开预训练检查点，以观测收盘价为单变量输入，不做额外训练。TimesFM 2.5 验证适配器读取解码输出的通道 5 作为点预测。TimesFM 3 适配器使用中位数（q0.5），若无中位数则回退到均值。两者每例产生一条未来收盘序列。这些是点预测比较；可用分位数输出不转换为联合随机轨迹。
- **Historical return bootstrap。** 对每个案例，从其观测历史构造单根对数收益的经验分布。16 个预测各自独立地从该分布有放回抽取 \(H\) 个收益，\(H\) 为对应分辨率的步长。求和得到终点对数收益；样本标准差给出波动率预测。该基线无需学习参数。重采样单根收益保留经验边缘分布，但不保留序列依赖。
- **GARCH。** 验证基线为零均值高斯 GARCH(1,1) 过程（Bollerslev, 1986），系数固定：

\[
r_{t+1}=\sqrt{v_t}\,\epsilon_{t+1},\qquad
v_{t+1}=10^{-8}+0.05\,r_{t+1}^2+0.90\,v_t,\qquad
\epsilon_{t+1}\sim\mathcal N(0,1).
\]

方差由历史对数收益的样本方差初始化，并在预测前对观测序列滤波。在所需步长上模拟 16 条路径，使用与上述相同的收益与波动率统计量。系数跨标的、跨分辨率固定；本运行不通过极大似然拟合 GARCH 参数。

**改编生成模型的历史训练。** TimeGrad、Diffusion-TS 和 TSFlow 分别在每个分辨率上训练，使用目标截至 2023 年 12 月 31 日的历史 A 股窗口；历史验证目标落在 2024 年。输入历史长度在 1、5、15、30 分钟为 512 根，1 小时为 400 根，2 小时为 360 根，日线为 250 根。预测步长与表 4 一致。收盘价以对数空间表示相对于最后观测收盘价的比值，再用拟合于训练窗口极值的仿射缩放器映射。推理时复用同一缩放器，并在采样后逆变换。每个模型每个分辨率恰好训练 10,000 次优化器更新。“Terminal-10k”表示这一固定训练预算和最终检查点；不表示在 2026 评估窗口上拟合或选择最佳评估分数。

- **TimeGrad adapted。** 保留官方 TimeGrad 网络（Rasul et al., 2021），提供两个收盘衍生通道：归一化对数收盘价及其因果一阶差分。仅对生成的收盘通道逆变换并评分。网络使用两层 LSTM、每层 40 个单元、dropout 0.1，每个自回归未来 K 线 100 个扩散步。训练使用 batch size 32 和 Adam（weight decay \(10^{-6}\)），OneCycle 学习率峰值 \(10^{-2}\)。推理从终端非 EMA 检查点抽取 16 条路径。
- **Diffusion-TS adapted。** 使用官方仅收盘的 Diffusion-TS 模型（Yuan & Qiao, 2024），编码器与解码器各两层，宽度 64，四个注意力头，500 个训练扩散步，cosine 调度。训练 batch 为 8，两次梯度累积，EMA 衰减 0.995，每 10 次优化器步更新一次。预测使用终端 EMA 权重和条件填充：归一化观测前缀带显式掩码提供，未知后缀初始化为零。原生采样器以 200 个采样步和输入梯度细化生成 16 条路径（系数 0.01，学习率 0.05）。由于细化会额外调用网络，200 步不代表测得的网络评估次数。
- **TSFlow adapted。** 保留 TSFlow 官方单变量 S4 骨干与 Ornstein–Uhlenbeck 先验（Kollovieh et al., 2025），使用无季节分支、无 lag 特征。其额外尺度因子为归一化历史的平均绝对值，下限 \(10^{-6}\)，仅由观测上下文计算。先验上下文使用该历史中能容纳的最大完整 \(H\) 倍数。训练使用 batch size 64、Adam \(10^{-3}\)、梯度范数裁剪 0.5，以及官方 EMA（衰减 0.9999，更新延迟 128 步）。终端 EMA 检查点用 Euler 积分在 32 个时间网格点上生成 16 条路径。我们报告网格大小，不将其改称为 32 次网络评估。

## 附录 B 预训练规模与预测质量

图 5 展示三种模型规模在 50k 优化器更新过程中的训练与验证损失曲线。在 50k 时，末尾 1,000 次更新的训练均值分别为小、中、大模型 1.183、1.157、1.121；等分辨率验证均值分别为 1.577、1.575、1.568。验证曲线在约 30k 更新时收敛到相近水平。

**图 5：模型族的训练损失曲线与验证损失曲线。** 所有曲线止于 50k 优化器更新。训练使用末尾 1,000 次更新均值；验证为七种分辨率损失的均值。（a）原始权重的掩码 MSE（训练，约 1.20–1.65）；（b）EMA 掩码 MSE（验证，七尺度均值，约 1.8–3.0）；曲线标注 S31、M101、L284。

图 6 比较 KiT-S（31M）、KiT-M（101M）与 KiT-L（284M）在同一三市场、七分辨率测试面板上的平均收益与波动率分数。KiT-L 是正文报告的检查点：收益 RankIC 0.0571、收益 IC 0.0491、波动率 RankIC 0.6600、波动率 IC 0.6797。

RankIC 柱状图遵循温和的缩放律（Shi et al., 2024）。在当前数据量下，更大模型仍提升 RankIC（Spearman, 1904）：每次规模提升约相对提高 2%，收益和波动率均按 KiT-S、KiT-M、KiT-L 排序。增益不大，但尚未趋于平坦。在该语料上增加容量仍然有用，与三个模型间的训练损失差距方向一致。

**图 6：跨模型规模的预测质量。** 收益：RankIC 0.0549 / 0.0561 / 0.0571，IC 0.0472 / 0.0482 / 0.0491；波动率：RankIC 0.6345 / 0.6468 / 0.6600，IC 0.6534 / 0.6661 / 0.6797（对应 KiT-S/M/L）。

## 附录 C 扩展预测结果

这里提供更详细的收益与波动率预测评估结果。以下评估结果与 §4.2 使用相同测试期，均在 2026 年 1 月 1 日至 2026 年 4 月 10 日的测试窗口内计算。

### C.1 收益 IC

收益 IC 比较平均预测终点收盘对收盘对数收益与实现值。

**表 5：按分辨率划分的收益 IC。** 越高越好；粗体表示每列最佳值。

| 配置 | 1m ↑ | 5m ↑ | 15m ↑ | 30m ↑ | 1h ↑ | 2h ↑ | 1d ↑ | 均值 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KiT | .0235 | .0552 | .0445 | .0330 | .0241 | .0475 | .1158 | .0491 |
| Kronos-base | .0072 | .0344 | .0368 | −.0244 | −.0209 | .0186 | −.0048 | .0067 |
| Kronos-base-FT | .0164 | .0506 | .0392 | .0136 | .0125 | .0348 | .0058 | .0247 |
| Sundial | .0086 | .0074 | .0362 | .0221 | .0152 | .0284 | .1026 | .0315 |
| Chronos-Bolt extended | −.0364 | .0292 | .0246 | −.0724 | .0068 | −.2223 | .0276 | −.0347 |
| Chronos-2 | .0188 | .0383 | .0372 | −.0402 | −.0841 | −.1789 | .0962 | −.0161 |
| TimesFM 2.5 | −.0124 | .0426 | .0348 | −.0286 | .0186 | −.0592 | .0924 | .0126 |
| TimesFM 3 | −.0062 | .0384 | .0352 | −.0116 | .0196 | −.0242 | .1042 | .0222 |
| Historical return bootstrap | −.0112 | .0199 | −.0805 | −.0114 | .0194 | −.0434 | −.1000 | −.0296 |
| TimeGrad adapted | .0212 | .0454 | .0400 | .0314 | .0228 | .0428 | .1086 | .0446 |
| Diffusion-TS adapted | −.0209 | .0412 | −.0096 | .0084 | −.0491 | .0386 | −.0142 | −.0008 |
| TSFlow adapted | .0188 | .0412 | .0376 | .0089 | .0216 | .0394 | .0124 | .0257 |

### C.2 波动率 IC

波动率 IC 比较平均预测路径波动率与实现未来波动率。

**表 6：按分辨率划分的波动率 IC。** 越高越好；粗体表示每列最佳值。

| 配置 | 1m ↑ | 5m ↑ | 15m ↑ | 30m ↑ | 1h ↑ | 2h ↑ | 1d ↑ | 均值 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KiT | .7459 | .6749 | .6888 | .6553 | .6621 | .7586 | .5726 | .6797 |
| Kronos-base | .5654 | .4369 | .3616 | .3175 | .4491 | .5745 | .4377 | .4490 |
| Kronos-base-FT | .5836 | .4695 | .3884 | .3759 | .4667 | .5736 | .4470 | .4721 |
| Sundial | .6055 | .5178 | .5233 | .5041 | .5757 | .5138 | .4081 | .5212 |
| Chronos-Bolt extended | .5830 | .4926 | .4169 | .4907 | .4261 | .4414 | .1562 | .4296 |
| Chronos-2 | .4156 | .3688 | .3185 | .5068 | .3665 | .5365 | .1272 | .3771 |
| TimesFM 2.5 | .5172 | .4250 | .4760 | .4784 | .5770 | .4618 | .4369 | .4818 |
| TimesFM 3 | .3851 | .3758 | .3810 | .3723 | .5436 | .4191 | .1277 | .3721 |
| GARCH | .3810 | .5285 | .6566 | .6001 | .5697 | .6324 | .4610 | .5470 |
| TimeGrad adapted | .1311 | .2646 | .0467 | −.1019 | .5642 | .5463 | .1176 | .2241 |
| Diffusion-TS adapted | .4492 | .1991 | .1305 | .0395 | .4833 | .4467 | .4695 | .3168 |
| TSFlow adapted | .3817 | .4176 | .4393 | .6422 | .5132 | .5517 | .5289 | .4964 |

### C.3 价格序列预测

此外，我们在测试窗口（2026 年 1 月 1 日至 4 月 10 日）评估价格序列预测性能。结果表明 KiT 优于基线及微调后的 Kronos 模型。

**表 7：价格序列预测。** 数值为七种分辨率、三个市场的平均。

| 配置 | IC/RankIC ↑ |
|---|---:|
| KiT | 0.0372/0.0407 |
| Kronos-base | 0.0090/0.0148 |
| Kronos-base-FT | 0.0132/0.0205 |

### C.4 随时间变化的收益预测

图 7–9 展示横截面收益 RankIC 与 IC 如何从一个锚点日期变化到下一个，分别针对 A 股、加密货币和美股。每个点为一个锚点，线条为滚动均值。评估窗口为 2026.01.01–2026.04.10。每个点代表一次时间锚点，因此下图每个点表示该市场所有产品的平均测试结果。例如，A 股图中的一个点是 3,914 个预测结果的平均。

**图 7：A 股收益 RankIC 与 IC。** 各分辨率均值（RankIC / IC）：1m（n=62）+0.0744 / +0.0765；5m（n=31）+0.0905 / +0.0905；15m（n=15）+0.0980 / +0.0788；30m（n=12）+0.0926 / +0.0803；1h（n=12）+0.0770 / +0.0605；2h（n=6）+0.1227 / +0.1030；1d（n=3）+0.1352 / +0.0961。

**图 8：加密货币收益 RankIC 与 IC。** 各分辨率均值（RankIC / IC）：1m（n=99）+0.0055 / +0.0167；5m（n=99）+0.0394 / +0.0464；15m（n=99）+0.0242 / +0.0267；30m（n=99）+0.0199 / +0.0087；1h（n=99）+0.0501 / +0.0330；2h（n=49）+0.0926 / +0.0611；1d（n=4）+0.1957 / +0.1990。

**图 9：美股收益 RankIC 与 IC。** 各分辨率均值（RankIC / IC）：1m（n=60）−0.0153 / −0.0228；5m（n=30）+0.0429 / +0.0287；15m（n=20）+0.0357 / +0.0280；30m（n=15）+0.0298 / +0.0100；1h（n=20）−0.0123 / −0.0213；2h（n=12）−0.0200 / −0.0216；1d（n=3）+0.0196 / +0.0522。

## 附录 D 无分类器引导

无分类器引导是条件生成模型中常用的推理时控制手段（Ho & Salimans, 2022）。训练时随机将条件替换为空输入，使一个网络同时表示条件与无条件速度。采样时对两个预测做外推：

\[
v=v^{\emptyset}+w\,(v^{c}-v^{\emptyset}), \tag{10}
\]

其中 \(w=1\) 恢复条件模型，\(w>1\) 放大条件作用。权重越大，样本越严格遵循请求的条件，多样性越低。

KiT 将这一权衡应用于蜡烛图预测，其输出是未来路径上的分布。两个上下文决定分布的位置，正文式（9）分别对它们外推。身份（Identity），即市场、板块、标的和时间尺度，承载产品的慢变特征：典型漂移、波动率和蜡烛几何。历史承载近期路径。训练使用正文中的三种随机替换：标的与板块嵌入替换为共享 [UNK] token；所有身份信号（市场、板块、标的、时间尺度）替换为 [NULL] 向量；历史上下文置零。推理时，\(w_{\text{id}}\) 缩放身份修正，\(w_{\text{hist}}\) 缩放历史修正。提高 \(w_{\text{id}}\) 使集合向该产品对应的分布移动；提高 \(w_{\text{hist}}\) 使其向近期窗口移动。任一增加都会使样本更集中。主评估中两个权重均为 1，即条件模型。

我们选取 100 个产品，对每个产品从同一初始噪声抽取 \(K=64\) 条路径。每个权重在 \(\{1,2,3,4\}\) 中扫描，另一个保持为 1，因此同一列的差异仅来自该权重。三个诊断量在 100 个产品上平均。

- **先验差距（Prior gap）：** 比较集合与产品自身特征。对产品 \(i\)，\(\sigma_i^{\text{id}}\) 是预测锚点之前、排除最近预测步长、该产品长期因果窗口上对数收益的标准差。集合波动率 \(\sigma_i^{\text{ens}}\) 是 \(K\) 条路径上每条路径对数收益标准差的平均。先验差距为 \(|\sigma_i^{\text{ens}}-\sigma_i^{\text{id}}|/\sigma_i^{\text{id}}\)。越小表示样本越接近该产品的典型尺度。
- **历史差距（History gap）：** 比较集合与近期窗口。令 \(r_i^{\text{hist}}\) 为上下文最后一段预测步长长度内的对数收益，\(r_i^{\text{ens}}\) 为 \(K\) 条路径的平均终点对数收益。历史差距为 \(|r_i^{\text{ens}}-r_i^{\text{hist}}|/s_i\)，其中 \(s_i=\sigma_i^{\text{id}}\sqrt{H}\)，即同一产品的历史收益尺度乘以步长长度的平方根。越小表示样本越接近近期路径。
- **离散度（Spread）：** 集合的多样性，即 \(K\) 个终点对数收益的标准差除以同一 \(s_i\)。越小表示路径集合越紧。

表 8 记录扫描结果。

**表 8：在 100 个产品上平均的引导扫描。**

| \(w\) | 身份 \(w_{\text{id}}\)（\(w_{\text{hist}}=1\)）先验 ↓ | 身份历史 ↓ | 身份离散度 ↓ | 历史 \(w_{\text{hist}}\)（\(w_{\text{id}}=1\)）先验 ↓ | 历史历史 ↓ | 历史离散度 ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.41 | 0.52 | 1.08 | 0.41 | 0.52 | 1.08 |
| 2 | 0.28 | 0.49 | 0.91 | 0.39 | 0.37 | 0.93 |
| 3 | 0.20 | 0.47 | 0.78 | 0.37 | 0.26 | 0.81 |
| 4 | 0.15 | 0.46 | 0.69 | 0.36 | 0.19 | 0.72 |

两个权重移动的是同一集合的不同边际。将 \(w_{\text{id}}\) 从 1 提高到 4，先验差距从 0.41 降至 0.15，样本向产品自身波动率靠拢，而历史差距保持在 0.5 左右。将 \(w_{\text{hist}}\) 从 1 提高到 4，历史差距从 0.52 降至 0.19，样本向近期窗口靠拢，而先验差距保持在 0.4 左右。两个轴上的离散度都下降：从 \(w=1\) 时的 1.08 降至身份引导下的 0.69 和历史引导下的 0.72——对所选上下文的忠实度提高，伴随着集合多样性降低。我们还比较了收益预测的 IC 与 RankIC：更大的 CFG 使某些产品的预测更集中，也观察到对某些高波动产品，提高 CFG 改善预测性能；但平均 IC 总体基本不变。因此主结果中两个权重都保持为 1。

## 附录 E 更多消融研究

我们进一步开展消融实验，验证 KiT 各组件的设计选择：蜡烛图表示、窗口恒定的身份信号（市场、板块、标的、时间尺度）是否通过 AdaLN 主干注入，以及逐根信号（时钟、时段、星期几、月份、年内天数、事件标记）是否注入 token 嵌入。每个变体固定主模型的数据协议与训练配方，只改变一个因素，并统一用平均收益 RankIC 评分。

**表 9：蜡烛图表示的消融。** 每行只改变输入状态，其余设置遵循主模型。

| 一根 K 线的表示 | 平均收益 RankIC ↑ |
|---|---:|
| 五维对数比率状态（KiT） | 0.0571 |
| 仅收盘价的对数价格输入 | 0.0183 |
| 朴素 OHLCV 输入（归一化） | 0.0209 |

表 9 验证了蜡烛图表示的有效性。将一根 K 线编码为原始 OHLCV 水平，即便经过稳健归一化，也丢弃了蜡烛的无尺度相对形式，平均 RankIC 降至 0.0209；进一步简化为仅收盘价的对数价格，还丢掉 K 线内部区间和成交量，得分最低，为 0.0183。

**表 10：条件注入的消融。** Identity 表示窗口恒定信号（市场、板块、标的、时间尺度）；Calendar 表示逐根信号（时钟、时段、星期几、月份、年内天数、事件标记）。

| 配置 | 平均收益 RankIC ↑ |
|---|---:|
| AdaLN 身份 + 逐根日历（KiT） | 0.0571 |
| **Identity → AdaLN** | |
| 仅市场与板块（去掉标的、尺度） | 0.0386 |
| 无身份信号 | 0.0329 |
| **逐根条件 → token 嵌入** | |
| 无逐根条件 | 0.0372 |

表 10 表明两条条件通路都有贡献。完全撤去身份信号（\(c_{\text{base}}=0\)）代价最大，平均 RankIC 从 0.0571 降至 0.0329；仅保留粗粒度的市场与板块标识可恢复到 0.0386：细粒度的标的与时间尺度嵌入因此携带粗粒度先验无法提供的信号。去掉逐根日历信号同样将分数降至 0.0372，说明时钟、时段和事件上下文提供了身份条件与观测历史自身都无法提供的时序结构。综上，这些结果证明了完整设计的合理性：每类信号都按其性质匹配相应的注入粒度。
