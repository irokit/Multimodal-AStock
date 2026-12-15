from __future__ import annotations

import math


def calculate_csi(kit: dict, text: dict, alpha1: float = 1.0, alpha2: float = 2.0,
                  beta: float = 0.8, gamma: float = 0.3, epsilon: float = 1e-8) -> dict:
    if not kit.get("available"):
        return {"available": False, "reason": "KiT path statistics are unavailable", "csi": None,
                "z_in": None, "z_ext": None, "z": None, "parameters": {"alpha1": alpha1, "alpha2": alpha2, "beta": beta, "gamma": gamma}}
    z_in = alpha1 * kit["mu_ret"] / (kit["sigma_vol"] + epsilon) + alpha2 * (kit["p_up_kit"] - 0.5)
    z_ext = beta * text["s_ext"] * text["confidence_ext"]
    z = z_in + z_ext - gamma * text["disagreement"]
    return {"available": True, "z_in": z_in, "z_ext": z_ext, "z": z,
            "csi": 100 / (1 + math.exp(-max(-60, min(60, z)))),
            "interpretation": "un calibrated sentiment index, not an up-move probability",
            "parameters": {"alpha1": alpha1, "alpha2": alpha2, "beta": beta, "gamma": gamma}}


def consistency_matrix(kit: dict, text: dict) -> dict:
    if not kit.get("available") or not text.get("has_text"):
        return {"available": False, "reason": "Both KiT and aligned text signals are required"}
    kit_bull = kit["p_up_kit"] >= 0.5
    text_bull = text["s_ext"] >= 0
    return {"available": True, "kit_direction": "bullish" if kit_bull else "bearish",
            "news_direction": "bullish" if text_bull else "bearish",
            "consistent": kit_bull == text_bull,
            "risk_note": "A single aligned sample is descriptive and does not establish predictive validity."}
