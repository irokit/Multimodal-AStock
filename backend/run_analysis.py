from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from multimodal_stock_step3.aligner import alignment_self_test, filter_aligned_news
from multimodal_stock_step3.csi import calculate_csi, consistency_matrix
from multimodal_stock_step3.event_graph import build_event_graph
from multimodal_stock_step3.fusion import evaluate_dataset
from multimodal_stock_step3.kit_engine import save_stats, summarize_paths, unavailable
from multimodal_stock_step3.text_quant import aggregate, quantify

ROOT = Path(__file__).resolve().parent


def read_news(stock_code: str, database: Path) -> list[dict]:
    if not database.exists():
        return []
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT id, source, title, clean_content, url, published_at, fetched_at FROM stock_intel WHERE stock_code=?",
            (stock_code,),
        ).fetchall()
    return [dict(row) for row in rows]


def render_report(symbol: str, scale: str, anchor: str, news: list[dict], text: dict,
                  kit: dict, csi: dict, consistency: dict, alignment: dict,
                  graph: dict, fusion: dict) -> str:
    lines = ["# 多模态个股研判分析", "", f"- 标的：{symbol}", f"- 周期：{scale}", f"- 决策时点：{anchor} Asia/Shanghai",
             f"- 时间边界自测：{'通过' if alignment['passed'] else '失败'}（{len(alignment['cases'])} 项）", "",
             "## 场外文本", "", f"- 对齐新闻数：{len(news)}", f"- 情感加权分数 S_ext：{text['s_ext']:.4f}",
             f"- 分歧度：{text['disagreement']:.4f}", f"- 置信度：{text['confidence_ext']:.2f}",
             "- 当前文本方法为弱监督词典基线，confidence 固定为 0.25，尚未使用微调 BERT 或人工 gold 集。", "",
             "## KiT 路径统计", ""]
    if kit.get("available"):
        lines += [f"- 路径数：{kit['path_count']}", f"- 平均累计收益：{kit['mu_ret']:.6f}", f"- 路径波动：{kit['sigma_vol']:.6f}",
                  f"- 上涨路径比例：{kit['p_up_kit']:.4f}", f"- 终值分位数 q05/q25/q75/q95：{kit['q05']:.4f}/{kit['q25']:.4f}/{kit['q75']:.4f}/{kit['q95']:.4f}"]
    else:
        lines.append(f"- 不可用：{kit['reason']}")
    lines += ["", "## 融合与一致性", "", f"- CSI：{csi.get('csi') if csi.get('available') else '不可计算'}。CSI 是未校准情绪指数，不是上涨概率。",
              f"- 一致性判断：{json.dumps(consistency, ensure_ascii=False)}", "- CSI 演示参数尚未在验证集上校准。", "",
              "## 新闻事件关联", "", f"- 图节点/边：{graph['node_count']}/{graph['edge_count']}",
              "- 图表达可回查的时间关联，不构成因果推断。", "",
              "## 融合预测评估", "", f"- {json.dumps(fusion, ensure_ascii=False)}", "",
              "## 数据与限制", "", "- 新闻使用原始 published_at 做决策时点过滤。缺失时分的日期记录被排除，fetched_at 不参与对齐。",
              "- KiT 仅在提供真实 infer 输出 NPZ 时统计。未以价格历史或模拟路径代替 KiT 预测。",
              "- 本报告不构成投资建议。", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an auditable Report 5 analysis package")
    parser.add_argument("--code", default="300750.SZ", help="A-share symbol, e.g. 300750.SZ")
    parser.add_argument("--timescale", default="1d", choices=("1d", "30m"))
    parser.add_argument("--anchor", default=None, help='Asia/Shanghai decision time, e.g. "2026-12-15 15:00"')
    parser.add_argument("--lookback-days", type=int, default=10)
    parser.add_argument("--kit-npz", type=Path, default=None, help="KiT output with log_rets and cum_close_paths")
    parser.add_argument("--labeled-csv", type=Path, default=None, help="Timestamp-ordered labeled fusion dataset")
    parser.add_argument("--database", type=Path, default=ROOT / "data" / "stock_intel.db")
    parser.add_argument("--output", type=Path, default=ROOT / "multimodal_stock_step3" / "outputs")
    args = parser.parse_args()
    symbol = args.code.upper()
    stock_code = symbol.split(".")[0].removeprefix("SH").removeprefix("SZ")
    if not stock_code.isdigit() or len(stock_code) != 6:
        parser.error("--code must contain a six-digit A-share code")
    anchor = args.anchor or datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d 15:00")
    anchor_time = datetime.strptime(anchor, "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("Asia/Shanghai"))
    args.output.mkdir(parents=True, exist_ok=True)
    raw_news = read_news(stock_code, args.database)
    aligned = filter_aligned_news(raw_news, anchor_time, args.lookback_days)
    quantized = [quantify(item) for item in aligned]
    for row, item in zip(quantized, aligned):
        row.update({"pub_time": item["pub_time"], "age_hours": item["age_hours"], "age_weight": item["age_weight"]})
    text = aggregate(quantized)
    kit = summarize_paths(args.kit_npz) if args.kit_npz else unavailable("No genuine KiT output supplied. Run official KiT inference and pass its exported arrays via --kit-npz.")
    csi = calculate_csi(kit, text)
    consistency = consistency_matrix(kit, text)
    alignment = alignment_self_test()
    graph = build_event_graph(quantized, args.output / "event_graph.html")
    fusion = evaluate_dataset(args.labeled_csv) if args.labeled_csv else {"available": False, "reason": "No validated timestamp-ordered labeled dataset supplied"}
    evidence = {"symbol": symbol, "scale": args.timescale, "anchor": anchor, "news": quantized,
                "text_aggregate": text, "kit_stats": kit, "csi": csi, "consistency": consistency}
    (args.output / "aligned_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    save_stats(kit, args.output / "kit_stats.json")
    (args.output / "metrics.json").write_text(json.dumps({"alignment": alignment, "text": text, "kit": kit, "csi": csi,
        "consistency": consistency, "event_graph": graph, "fusion": fusion}, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "analysis.md").write_text(render_report(symbol, args.timescale, anchor, quantized, text, kit, csi,
        consistency, alignment, graph, fusion), encoding="utf-8")
    print(f"Generated analysis package at {args.output.resolve()}")
    print(f"Aligned news: {len(quantized)} | alignment self-test: {'PASS' if alignment['passed'] else 'FAIL'} | KiT: {'available' if kit.get('available') else 'unavailable'}")


if __name__ == "__main__":
    main()
