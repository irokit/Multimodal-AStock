# 多模态个股研判分析

- 标的：300750.SZ
- 周期：1d
- 决策时点：2026-12-15 15:00 Asia/Shanghai
- 时间边界自测：通过（5 项）

## 场外文本

- 对齐新闻数：6
- 情感加权分数 S_ext：0.2724
- 分歧度：0.0000
- 置信度：0.25
- 当前文本方法为弱监督词典基线，confidence 固定为 0.25，尚未使用微调 BERT 或人工 gold 集。

## KiT 路径统计

- 不可用：No genuine KiT output supplied. Run official KiT inference and pass its exported arrays via --kit-npz.

## 融合与一致性

- CSI：不可计算。CSI 是未校准情绪指数，不是上涨概率。
- 一致性判断：{"available": false, "reason": "Both KiT and aligned text signals are required"}
- CSI 演示参数尚未在验证集上校准。

## 新闻事件关联

- 图节点/边：12/6
- 图表达可回查的时间关联，不构成因果推断。

## 融合预测评估

- {"available": false, "reason": "No validated timestamp-ordered labeled dataset supplied"}

## 数据与限制

- 新闻使用原始 published_at 做决策时点过滤。缺失时分的日期记录被排除，fetched_at 不参与对齐。
- KiT 仅在提供真实 infer 输出 NPZ 时统计。未以价格历史或模拟路径代替 KiT 预测。
- 本报告不构成投资建议。
