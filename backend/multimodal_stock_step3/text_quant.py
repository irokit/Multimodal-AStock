from __future__ import annotations

import re

POSITIVE = ("增长", "上升", "突破", "签订", "中标", "增持", "回购", "超预期", "创新高", "利好")
NEGATIVE = ("下降", "下滑", "亏损", "减持", "处罚", "诉讼", "违约", "风险", "低于预期", "利空")
EVENT_TERMS = {
    "EARNINGS": ("业绩", "营收", "净利润", "预增", "预亏"),
    "POLICY_INDUSTRY": ("政策", "补贴", "行业", "监管"),
    "CAPACITY_ORDER": ("订单", "签订", "中标", "产能"),
    "CAPITAL_ACTION": ("回购", "增持", "减持", "定增"),
    "RISK": ("处罚", "诉讼", "违约", "风险", "调查"),
}


def quantify(item: dict) -> dict:
    title = str(item.get("title") or "")
    content = str(item.get("clean_content") or "")
    text = f"{title} {content}"
    positive_hits = [term for term in POSITIVE if term in text]
    negative_hits = [term for term in NEGATIVE if term in text]
    denominator = max(len(positive_hits) + len(negative_hits), 1)
    sentiment = max(-1.0, min(1.0, (len(positive_hits) - len(negative_hits)) / denominator))
    event_type = next((name for name, terms in EVENT_TERMS.items() if any(term in text for term in terms)), "OTHER")
    evidence = next((line for line in re.split(r"[。！？\n]", text) if any(term in line for term in positive_hits + negative_hits)), title)
    return {
        "id": item["id"], "event_type": event_type,
        "direction": "BULLISH" if sentiment > 0 else "BEARISH" if sentiment < 0 else "NEUTRAL",
        "sentiment_score": sentiment,
        "impact_weight": min(1.0, 0.35 + 0.1 * min(len(positive_hits) + len(negative_hits), 5)),
        "confidence": 0.25, "horizon": "short_to_mid", "evidence_span": evidence[:240],
        "method": "weak_lexicon_baseline", "source": item.get("source", ""),
        "title": title, "url": item.get("url", ""), "published_at": item.get("published_at", ""),
        "positive_terms": positive_hits, "negative_terms": negative_hits,
    }


def aggregate(items: list[dict]) -> dict:
    import math
    weighted = [(row, row["impact_weight"] * row["confidence"] * math.exp(-0.01 * row["age_hours"])) for row in items]
    total = sum(weight for _, weight in weighted)
    score = sum(row["sentiment_score"] * weight for row, weight in weighted) / total if total else 0.0
    positive_weight = sum(weight for row, weight in weighted if row["sentiment_score"] > 0)
    negative_weight = sum(weight for row, weight in weighted if row["sentiment_score"] < 0)
    positive_score = sum(row["sentiment_score"] * weight for row, weight in weighted if row["sentiment_score"] > 0) / positive_weight if positive_weight else 0.0
    negative_score = sum(row["sentiment_score"] * weight for row, weight in weighted if row["sentiment_score"] < 0) / negative_weight if negative_weight else 0.0
    disagreement = (positive_weight * negative_weight / total**2 * (positive_score - negative_score)) if total else 0.0
    confidence = sum(row["confidence"] * weight for row, weight in weighted) / total if total else 0.0
    return {"s_ext": score, "disagreement": disagreement, "confidence_ext": confidence,
            "news_count": len(items), "has_text": bool(items), "weight_sum": total}
