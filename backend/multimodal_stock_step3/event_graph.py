from __future__ import annotations

import html
import json
from pathlib import Path


def build_event_graph(news: list[dict], output: str | Path) -> dict:
    nodes, edges = [], []
    for index, item in enumerate(news, 1):
        news_id, cause_id = f"N{index}", f"C{index}"
        nodes.append({"id": news_id, "kind": "news", "label": item.get("title", "")[:100],
                      "pub_time": item.get("pub_time"), "confidence": item.get("confidence"),
                      "evidence_span": item.get("evidence_span"), "url": item.get("url")})
        nodes.append({"id": cause_id, "kind": "cause", "label": item.get("event_type", "OTHER")})
        edges.append({"from": news_id, "to": cause_id, "label": "event classification",
                      "confidence": item.get("confidence"), "evidence_span": item.get("evidence_span")})
    payload = {"nodes": nodes, "edges": edges, "graph_interpretation": "time-aligned evidence association, not causal inference"}
    table_rows = "".join(f"<tr><td>{html.escape(str(n.get('id')))}</td><td>{html.escape(str(n.get('pub_time') or ''))}</td><td>{html.escape(str(n.get('label') or ''))}</td><td>{html.escape(str(n.get('evidence_span') or ''))}</td></tr>" for n in nodes if n["kind"] == "news")
    document = "<!doctype html><meta charset='utf-8'><title>Event evidence graph</title><h1>Time-aligned event evidence</h1><p>Association graph, not causal inference.</p><table border='1' cellpadding='6'><thead><tr><th>ID</th><th>Published</th><th>Event</th><th>Evidence</th></tr></thead><tbody>" + table_rows + "</tbody></table><script type='application/json' id='graph-data'>" + json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c") + "</script>"
    Path(output).write_text(document, encoding="utf-8")
    return {"node_count": len(nodes), "edge_count": len(edges), "available": True,
            "interpretation": payload["graph_interpretation"]}
