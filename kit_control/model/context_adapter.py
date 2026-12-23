"""Context adapter for KiT: PIT market context -> identity-condition residual.

Design (see Docs/Report_5/KiT_市场上下文内生控制_实施计划.md §2):

    u = E_psi(features, mask, age, quality)
    delta = has_context * u
    c_base_for_target = c_base + lambda * delta

The adapter is a small MLP whose final layer is zero-initialised, so attaching it
to a frozen pre-trained KiT is exactly a no-op at step 0.  The KiT trunk is left
untouched unless :func:`attach_adapter` is called explicitly, which monkeypatches
``KlineDiT.forward`` to inject the residual into the *target* branch only.  The
history branch keeps the original identity condition.

Five context groups follow the formal definition (c_macro, c_industry,
c_policy, c_sentiment, c_research_industry).  Each group has a fixed feature width; callers provide
tensors of shape ``[B, n_features]`` plus a boolean ``mask`` of shape ``[B, 4]``,
an age vector in days ``[B, 4]`` and a quality/confidence vector ``[B, 4]``.
All inputs are normalised inside the adapter using running statistics collected
at fit time (or caller-supplied stats), so the adapter can be trained on one
period and replayed on another with the exact same transformation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CONTEXT_GROUPS: Tuple[str, ...] = ("macro", "industry", "policy", "sentiment", "research_industry")
DEFAULT_GROUP_DIMS: Dict[str, int] = {
    "macro": 4,      # release value, change vs prev, new-release flag, days since release
    "industry": 4,   # 1/5/20d rel return, breadth, rolling vol (illustrative first-version set)
    "policy": 5,     # category one-hot (3) + event count + freshness
    "sentiment": 3,  # polarity, disagreement, log news count
    "research_industry": 4,  # analyst tone, dispersion, coverage, quality
}


@dataclass
class ContextSpec:
    """Schema of the context feature vector (immutable metadata for an adapter checkpoint)."""
    group_dims: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_GROUP_DIMS))
    feature_names: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def active_groups(self) -> Tuple[str, ...]:
        """Groups actually present in this spec (supports legacy 4-group ckpts)."""
        return tuple(g for g in CONTEXT_GROUPS if self.group_dims[g] > 0)

    @property
    def total_dim(self) -> int:
        return sum(self.group_dims[g] for g in self.active_groups)

    def slices(self) -> Dict[str, slice]:
        out: Dict[str, slice] = {}
        off = 0
        for g in self.active_groups:
            out[g] = slice(off, off + self.group_dims[g])
            off += self.group_dims[g]
        return out

    def to_dict(self) -> dict:
        return {"groups": list(CONTEXT_GROUPS), "group_dims": self.group_dims,
                "feature_names": self.feature_names, "total_dim": self.total_dim}

    @classmethod
    def from_dict(cls, d: dict) -> "ContextSpec":
        raw_groups = d.get("groups", list(CONTEXT_GROUPS))
        dims_raw = d["group_dims"]
        # Backward compatibility: checkpoints saved with the earlier 4-group /
        # 16-dim schema omit research_industry; pad it with zeros so old adapter
        # weights load unchanged and produce exactly the same delta on 4 groups.
        dims = {g: int(dims_raw.get(g, 0)) for g in CONTEXT_GROUPS}
        dims["research_industry"] = DEFAULT_GROUP_DIMS["research_industry"]
        if len(raw_groups) == 4 and "research_industry" not in dims_raw:
            dims["research_industry"] = 0
        return cls(group_dims=dims, feature_names=dict(d.get("feature_names", {})))


class ContextAdapter(nn.Module):
    """Maps PIT context features to a d_model residual for target-token AdaLN.

    Forward accepts either a flat feature tensor ``x`` of shape [B, total_dim]
    (with optional ``mask``/``age``/``quality`` per group) or a dict with keys
    ``features``, ``mask``, ``age``, ``quality``.  Normalisation uses registered
    buffers (mean, std) so it travels with the saved state_dict.  The final
    Linear layer is zero-initialised; ``reset_zero()`` restores that property.
    """

    def __init__(self, spec: ContextSpec, d_model: int,
                 hidden: int = 128, n_layers: int = 2) -> None:
        super().__init__()
        self.spec = spec
        self.d_model = int(d_model)
        D = spec.total_dim
        self.register_buffer("feat_mean", torch.zeros(D))
        self.register_buffer("feat_std", torch.ones(D))
        # per-group transformations: features + mask + age + quality -> d_model
        layers: List[nn.Module] = []
        n_groups = len(self.spec.active_groups)
        aux_dim = 3 * n_groups   # mask + age + quality, one per active group
        dim = D + aux_dim
        for i in range(max(1, n_layers)):
            out = hidden if i < n_layers - 1 else d_model
            layers += [nn.Linear(dim, out), nn.SiLU()]
            dim = out
        # The last Linear in `layers` is the output projection; zero it.
        self.mlp = nn.Sequential(*layers)
        self.reset_zero()

    def reset_zero(self) -> None:
        """Zero the output projection so delta == 0 exactly on a fresh adapter."""
        # 输出层置零：初始时 delta=0，挂上适配器后的 KiT 与原版逐位相同，
        # 训练只是从“不改任何东西”出发去学习增量。
        last = next((m for m in reversed(self.mlp) if isinstance(m, nn.Linear)), None)
        if last is not None:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    @staticmethod
    def _as_group_tensor(value: Optional[torch.Tensor], B: int, n_groups: int, device, dtype,
                         fill: float) -> torch.Tensor:
        if value is None:
            return torch.full((B, n_groups), fill, device=device, dtype=dtype)
        v = torch.as_tensor(value, device=device, dtype=dtype)
        if v.dim() == 1:
            v = v.unsqueeze(0).expand(B, -1)
        if v.shape != (B, n_groups):
            raise ValueError(f"expected group tensor [{B}, {n_groups}], got {tuple(v.shape)}")
        return v

    def forward(self, features: torch.Tensor, mask: Optional[torch.Tensor] = None,
                age: Optional[torch.Tensor] = None,
                quality: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return delta [B, d_model], already masked by availability."""
        device = features.device
        x = torch.as_tensor(features, device=device, dtype=torch.float32)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        B = x.shape[0]
        if x.shape != (B, self.spec.total_dim):
            raise ValueError(f"expected features [{B}, {self.spec.total_dim}], got {tuple(x.shape)}")
        n_groups = len(self.spec.active_groups)
        # 可用性 mask [B, n_groups]，取 0/1
        m = self._as_group_tensor(mask, B, n_groups, device, torch.float32, fill=1.0)
        m = (m > 0.5).to(torch.float32)
        # 时效（天）与来源置信度，都先做平滑压缩
        a = self._as_group_tensor(age, B, n_groups, device, torch.float32, fill=0.0)
        q = self._as_group_tensor(quality, B, n_groups, device, torch.float32, fill=1.0)
        # 年龄用 log1p/5 压缩：1 天≈0.14，7 天≈0.42，30 天≈0.68，避免长龄段过大的值
        a = torch.log1p(a.clamp_min(0)) / 5.0
        q = q.clamp(0.0, 1.0)
        # 特征标准化后再按组清零缺失项。
        # 若某特征在训练集里几乎不变（std 近似 0），除以它会放大任何微小偏差，
        # 所以这类特征按常数处理（std=1，z 近似 0），并把 z 截断在 [-8, 8] 内。
        std = torch.where(self.feat_std < 1e-3, torch.ones_like(self.feat_std), self.feat_std)
        z = ((x - self.feat_mean) / std).clamp(-8.0, 8.0)
        slices = self.spec.slices()
        for gi, g in enumerate(self.spec.active_groups):
            # 不可用的组，其特征整体置零（但 mask/age/quality 仍作为辅助输入告知网络“缺失”）
            z[:, slices[g]] *= m[:, gi:gi + 1]
        aux = torch.cat([m, a, q], dim=-1)                          # [B, 3*n_groups]
        net_input = torch.cat([z, aux], dim=-1)
        # 两层 MLP（SiLU），最后一层零初始化，故初始时 delta 恒为 0
        delta = self.mlp(net_input)
        # 全局门控：所有组全都缺失时，残差必须严格为 0（保证与原版 KiT 等价）；
        # 只要有一组可用，就允许产生控制信号。
        any_ctx = m.any(dim=1, keepdim=True).to(delta.dtype)
        delta = delta * any_ctx
        return delta

    def set_norm_stats(self, mean: Sequence[float], std: Sequence[float]) -> None:
        m = torch.as_tensor(mean, dtype=torch.float32)
        s = torch.as_tensor(std, dtype=torch.float32)
        if m.numel() != self.spec.total_dim or s.numel() != self.spec.total_dim:
            raise ValueError("norm stats length does not match spec.total_dim")
        self.feat_mean.copy_(m)
        self.feat_std.copy_(s.clamp_min(1e-6))

    def estimate_norm_stats(self, features: torch.Tensor) -> None:
        """Estimate mean/std from a training tensor [N, total_dim] (no gradients)."""
        # 关键：只能用训练块估计统计量；若用验证/测试块，就会泄漏未来信息。
        x = torch.as_tensor(features, dtype=torch.float64)
        if x.ndim != 2 or x.shape[1] != self.spec.total_dim:
            raise ValueError("features must be [N, total_dim]")
        self.feat_mean.copy_(x.mean(0).float())
        self.feat_std.copy_(x.std(0, unbiased=False).clamp_min(1e-6).float())


def adapter_fingerprint(checkpoint: Optional[str], spec: ContextSpec,
                        extra: Optional[dict] = None) -> str:
    """Content hash for provenance: weights file hash + schema + optional metadata."""
    h = hashlib.sha256()
    if checkpoint:
        p = Path(checkpoint)
        if p.is_file():
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        else:
            h.update(checkpoint.encode())
    payload = json.dumps({"spec": spec.to_dict(), "extra": extra or {}},
                         sort_keys=True, ensure_ascii=False).encode()
    h.update(payload)
    return h.hexdigest()
