"""Inc-JEPA V3.0 cascading rollout primitives.

The V2 model is loaded read-only.  V3 adds:

* a lightweight causal-drift monitor driven by the router gate probability and
  the per-token residual norm;
* a bounded per-token KV bank whose static background rows remain locked while
  only the current query tokens and monitor-selected causal-impacted tokens are
  refreshed through the local FIM/query path;
* V3 checkpoint IO using only ``_v3``-suffixed files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_inc_jepa import IncJEPAConfig, IncrementalJEPAWorldModel


def _jsonable_v3(value):
    if isinstance(value, dict):
        return {str(k): _jsonable_v3(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_v3(v) for v in value]
    if isinstance(value, set):
        return sorted(_jsonable_v3(v) for v in value)
    if hasattr(value, "value"):
        return _jsonable_v3(value.value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@dataclass
class DriftBankV3:
    """Per-token KV bank plus the cached latent-side head outputs."""

    idx: torch.Tensor
    keys: List[torch.Tensor]
    values: List[torch.Tensor]
    cached_pred: torch.Tensor
    cached_logits: torch.Tensor
    cached_delta: torch.Tensor
    cached_gate: torch.Tensor
    present: torch.Tensor


class CausalDriftMonitorV3(nn.Module):
    """Maps gate energy and residual norm to a refresh probability."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # Start as a calibrated function of the router gate; the residual MLP
        # learns task-specific corrections from gate energy and ||delta||.
        with torch.no_grad():
            self.net[0].weight.zero_()
            self.net[0].bias.zero_()
            last = self.net[-1]
            last.weight.zero_()
            last.bias.zero_()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = features.float()
        # Untrained fallback: logit(2 * gate - 1).  The learned residual then
        # calibrates the gate/RMS decision across cascade steps.
        base = 2.0 * features[:, 0] - 1.0
        return base + self.net(features).squeeze(-1)


class CascadingJEPAV3(IncrementalJEPAWorldModel):
    """V2-compatible world model with drift-bounded selective KV refresh."""

    def __init__(self, config: IncJEPAConfig, drift_hidden: int = 32):
        super().__init__(config)
        device = self.mask_token.device
        self.drift_monitor = CausalDriftMonitorV3(drift_hidden).to(device=device, dtype=torch.float32)
        self.v3_settings: Dict[str, Any] = {
            "refresh_budget_fraction": 0.125,
            "refresh_max_tokens": 0,
            "refresh_threshold": 0.25,
            "refresh_min_gate": 0.05,
            "refresh_min_delta_rms": 0.002,
            "drift_hidden": int(drift_hidden),
            "monitor_pos_weight": 1.0,
        }

    # ------------------------------------------------------------------ monitor
    def drift_features(self, logits: torch.Tensor, delta: torch.Tensor):
        """Return monitor features, gate, residual RMS, and gate*RMS energy."""
        gate = torch.sigmoid(logits.float().reshape(-1))
        d = delta.float().reshape(-1, delta.shape[-1])
        rms = torch.sqrt(d.pow(2).mean(dim=-1) + 1e-12)
        log_rms = torch.log1p(10.0 * rms)
        energy = gate * log_rms
        features = torch.stack([gate, log_rms, energy, gate * energy], dim=-1)
        return features, gate, rms, energy

    def monitor_logits(self, logits: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        features, _, _, _ = self.drift_features(logits, delta)
        return self.drift_monitor(features)

    def monitor_loss(
        self,
        outputs: Dict[str, Any],
        causal_target: torch.Tensor,
        pos_weight: float = 1.0,
    ):
        logits = outputs["causal_logits"]
        delta = outputs["delta_latents"]
        if delta.ndim == 3:
            delta = delta[0]
        target = causal_target.reshape(-1).float()
        m_logits = self.monitor_logits(logits.reshape(-1), delta)
        pw = torch.tensor(float(pos_weight), dtype=torch.float32, device=m_logits.device)
        return F.binary_cross_entropy_with_logits(m_logits, target, pos_weight=pw)

    def select_refresh_tokens(
        self,
        logits: torch.Tensor,
        delta: torch.Tensor,
        present: torch.Tensor,
        exclude: torch.Tensor,
        *,
        budget_tokens: int = 0,
        threshold: float = 0.5,
        min_gate: float = 0.05,
        min_delta_rms: float = 0.002,
    ) -> torch.Tensor:
        """Select at most ``budget_tokens`` causal-impacted tokens to refresh."""
        features, gate, rms, _ = self.drift_features(logits, delta)
        prob = torch.sigmoid(self.drift_monitor(features))
        eligible = present.bool() & (~exclude.bool()) & (gate >= min_gate) & (rms >= min_delta_rms)
        cand = eligible.nonzero(as_tuple=False).squeeze(-1)
        if cand.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=logits.device)
        order = torch.argsort(prob[cand], descending=True, stable=True)
        cand = cand[order]
        cand = cand[prob[cand] >= float(threshold)]
        if budget_tokens > 0:
            cand = cand[: int(budget_tokens)]
        return torch.sort(cand).values

    # -------------------------------------------------------------------- bank
    def _cache_from_pairs(self, pairs):
        from transformers.cache_utils import DynamicCache

        try:
            return DynamicCache(ddp_cache_data=pairs, config=self._transformer().config)
        except TypeError:
            return DynamicCache(ddp_cache_data=pairs)

    @staticmethod
    def _snapshot_past(past) -> List[tuple[torch.Tensor, torch.Tensor]]:
        pairs = []
        if past is not None and hasattr(past, "layers"):
            for layer in past.layers:
                if getattr(layer, "keys", None) is not None and getattr(layer, "values", None) is not None:
                    pairs.append((layer.keys.clone(), layer.values.clone()))
        if not pairs:
            raise RuntimeError("Qwen prefill did not expose a usable DynamicCache; V3 bank cannot be built.")
        return pairs

    @torch.no_grad()
    def build_initial_bank(
        self,
        z_nat: torch.Tensor,
        time_ids: torch.Tensor,
        role_ids: torch.Tensor,
        object_ids: torch.Tensor,
        instruction_ids: torch.Tensor,
        qnat: torch.Tensor,
    ) -> DriftBankV3:
        """Build the immutable initial bank on anchors (excluding first queries)."""
        z = self._prepare_latents(z_nat)
        N = z.shape[1]
        t, r, o = time_ids[0], role_ids[0], object_ids[0]
        inst = self._normalize_instruction_ids(instruction_ids, N)
        q = torch.as_tensor(qnat, dtype=torch.long, device=z.device).sort().values
        is_q = torch.zeros(N, dtype=torch.bool, device=z.device)
        is_q[q] = True
        a_idx = (~is_q).nonzero(as_tuple=False).squeeze(-1)
        _, ctx_a, llm_a = self._encode_anchors(z[0, a_idx], t[a_idx], r[a_idx], o[a_idx], inst[a_idx])
        attn = torch.ones((1, a_idx.numel()), dtype=torch.long, device=llm_a.device)
        pos = torch.arange(a_idx.numel(), device=llm_a.device).unsqueeze(0)
        out = self._llm_forward(llm_a.unsqueeze(0), attention_mask=attn, position_ids=pos, use_cache=True)
        hidden_a = out.last_hidden_state[0]
        logits_a, delta_a, pred_a, gate_a = self._heads(hidden_a, z[0, a_idx])
        pairs = self._snapshot_past(out.past_key_values)
        keys = [p[0].detach() for p in pairs]
        values = [p[1].detach() for p in pairs]
        dtype = pred_a.dtype
        cached_pred = z[0].to(dtype).clone()
        cached_pred[a_idx] = pred_a
        cached_logits = torch.full((N,), -6.0, dtype=logits_a.dtype, device=z.device)
        cached_logits[a_idx] = logits_a
        cached_delta = torch.zeros((N, self.latent_dim), dtype=delta_a.dtype, device=z.device)
        cached_delta[a_idx] = delta_a
        cached_gate = torch.zeros((N,), dtype=gate_a.dtype, device=z.device)
        cached_gate[a_idx] = gate_a
        present = torch.zeros(N, dtype=torch.bool, device=z.device)
        present[a_idx] = True
        return DriftBankV3(
            idx=a_idx.detach(),
            keys=keys,
            values=values,
            cached_pred=cached_pred,
            cached_logits=cached_logits,
            cached_delta=cached_delta,
            cached_gate=cached_gate,
            present=present,
        )

    @torch.no_grad()
    def forward_step_bank(
        self,
        z_nat: torch.Tensor,
        bank: DriftBankV3,
        time_ids: torch.Tensor,
        role_ids: torch.Tensor,
        object_ids: torch.Tensor,
        instruction_ids: torch.Tensor,
        qnat: torch.Tensor,
        refresh_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run one local edit, refreshing only query/impacted rows.

        Current query tokens use the FIM query path.  Previously impacted
        anchor tokens that the monitor selects are re-encoded through the
        anchor path from their current latent, updating their KV rows and head
        outputs without re-editing them as masked queries.  All non-active KV
        rows stay untouched.
        """
        z = self._prepare_latents(z_nat)
        N = z.shape[1]
        device = z.device
        t, r, o = time_ids[0], role_ids[0], object_ids[0]
        inst = self._normalize_instruction_ids(instruction_ids, N)
        q = torch.as_tensor(qnat, dtype=torch.long, device=device).sort().values
        if refresh_idx is None or refresh_idx.numel() == 0:
            refresh = torch.empty(0, dtype=torch.long, device=device)
        else:
            refresh = torch.unique(torch.as_tensor(refresh_idx, dtype=torch.long, device=device), sorted=True)
            refresh = refresh[~torch.isin(refresh, q)]
        active = torch.cat([refresh, q])  # refreshed anchors precede the current query
        active_mask = torch.zeros(N, dtype=torch.bool, device=device)
        active_mask[active] = True
        # Anchor encoder sees every token except the current masked queries, so
        # refreshed anchors contribute to the fresh bidirectional query context.
        q_mask = torch.zeros(N, dtype=torch.bool, device=device)
        q_mask[q] = True
        a_idx = (~q_mask).nonzero(as_tuple=False).squeeze(-1)
        if a_idx.numel() == 0:
            raise RuntimeError("All tokens became active; selective refresh needs retained anchors.")
        _, ctx_a, llm_a = self._encode_anchors(z[0, a_idx], t[a_idx], r[a_idx], o[a_idx], inst[a_idx])
        _, _, llm_q = self._decode_queries(ctx_a, t[q], r[q], o[q], inst[q])
        if refresh.numel() > 0:
            r_in_anchors = torch.isin(a_idx, refresh)
            llm_r = llm_a[r_in_anchors]
            llm_active = torch.cat([llm_r, llm_q], dim=0)
        else:
            llm_active = llm_q

        # Remove active rows from the KV bank; retained rows remain immutable.
        keep = ~active_mask[bank.idx]
        keep_pos = keep.nonzero(as_tuple=False).squeeze(-1)
        if keep_pos.numel() == 0:
            raise RuntimeError("No retained KV rows; cannot perform selective refresh.")
        retained_pairs = []
        for k, v in zip(bank.keys, bank.values):
            retained_pairs.append((k.index_select(-2, keep_pos), v.index_select(-2, keep_pos)))
        past_for_call = self._cache_from_pairs(retained_pairs)
        L = int(keep_pos.numel())
        E = int(active.numel())
        attn = torch.ones((1, L + E), dtype=torch.long, device=device)
        pos = torch.arange(L, L + E, device=device).unsqueeze(0)
        cache_position = torch.arange(L, L + E, device=device)
        out = self._llm_forward(
            llm_active.unsqueeze(0),
            attention_mask=attn,
            position_ids=pos,
            past_key_values=past_for_call,
            use_cache=True,
            cache_position=cache_position,
        )
        hidden_active = out.last_hidden_state[0]
        logits_ac, delta_ac, pred_ac, gate_ac = self._heads(hidden_active, z[0, active])
        new_pairs = self._snapshot_past(out.past_key_values)
        new_idx = torch.cat([bank.idx[keep], active])
        bank.idx = new_idx.detach()
        bank.keys = [p[0].detach() for p in new_pairs]
        bank.values = [p[1].detach() for p in new_pairs]
        bank.cached_pred = bank.cached_pred.clone()
        bank.cached_logits = bank.cached_logits.clone()
        bank.cached_delta = bank.cached_delta.clone()
        bank.cached_gate = bank.cached_gate.clone()
        bank.present = bank.present.clone()
        bank.cached_pred[active] = pred_ac
        bank.cached_logits[active] = logits_ac
        bank.cached_delta[active] = delta_ac
        bank.cached_gate[active] = gate_ac
        bank.present[active] = True
        return {
            "pred_latents_natural": bank.cached_pred.clone().unsqueeze(0),
            "causal_logits_natural": bank.cached_logits.clone().unsqueeze(0),
            "delta_natural": bank.cached_delta,
            "gate_natural": bank.cached_gate,
            "active_idx": active,
            "refresh_idx": refresh,
            "query_idx": q,
            "num_active": E,
            "num_refreshed": int(E - q.numel()),
            "num_retained": L,
        }

    # --------------------------------------------------------------- checkpoints
    def parameter_summary(self) -> Dict[str, int]:
        base = super().parameter_summary()
        base["drift_monitor"] = sum(p.numel() for p in self.drift_monitor.parameters())
        base["v3_trainable"] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return base

    def save_checkpoint_v3(self, path: str | Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Save only lightweight V3 adapter/head/calibrator files with _v3 names."""
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file

        path = Path(path)
        if "checkpoints_v3" not in path.parts:
            raise ValueError(f"Refusing to write V3 checkpoint outside checkpoints_v3: {path}")
        path.mkdir(parents=True, exist_ok=True)
        adapter_sd = get_peft_model_state_dict(self.backbone)
        adapter_sd = {k: v.detach().cpu().contiguous() for k, v in adapter_sd.items() if v.is_floating_point()}
        save_file(adapter_sd, str(path / "adapter_model_v3.safetensors"), metadata={"format": "pt"})
        peft_cfg = _jsonable_v3(self.backbone.peft_config["default"].to_dict())
        (path / "adapter_config_v3.json").write_text(
            json.dumps(peft_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        inc_sd = {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if k.startswith("inc.") or k == "mask_token"
        }
        torch.save(inc_sd, path / "inc_modules_v3.pt")
        torch.save(
            {k: v.detach().cpu() for k, v in self.drift_monitor.state_dict().items()},
            path / "drift_monitor_v3.pt",
        )
        self.config.save(path / "config_v3.json")
        meta = {
            "version": "v3.0",
            "llm_path": self.config.llm_path,
            "parameter_summary": self.parameter_summary(),
            "metadata": metadata or {},
            "v3_settings": self.v3_settings,
            "format": "all files use the _v3 suffix",
        }
        (path / "meta_v3.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_checkpoint_v3(self, path: str | Path) -> None:
        """Load a V3 checkpoint; V2 checkpoint loading uses the inherited loader."""
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        path = Path(path)
        adapter = path / "adapter_model_v3.safetensors"
        inc_path = path / "inc_modules_v3.pt"
        mon_path = path / "drift_monitor_v3.pt"
        if not (adapter.exists() and inc_path.exists() and mon_path.exists()):
            raise FileNotFoundError(f"Incomplete V3 checkpoint: {path}")
        sd = load_file(str(adapter))
        result = set_peft_model_state_dict(self.backbone, sd, adapter_name="default")
        missing_adapter = [
            k for k in getattr(result, "missing_keys", []) if "lora_" in k or "modules_to_save" in k or "mask_token" in k
        ]
        unexpected_adapter = list(getattr(result, "unexpected_keys", []))
        if missing_adapter or unexpected_adapter:
            print(
                f"[v3 checkpoint] adapter missing={missing_adapter[:4]} unexpected={unexpected_adapter[:4]}"
            )
        inc_sd = torch.load(inc_path, map_location=self._embedding_device(), weights_only=True)
        missing, unexpected = self.load_state_dict(inc_sd, strict=False)
        missing = [k for k in missing if k.startswith("inc.") or k == "mask_token"]
        unexpected = [k for k in unexpected if k.startswith("inc.") or k == "mask_token"]
        if missing or unexpected:
            raise RuntimeError(f"V3 inc module mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        mon_sd = torch.load(mon_path, map_location=self._embedding_device(), weights_only=True)
        self.drift_monitor.load_state_dict(mon_sd, strict=True)
        self.inc.to(device=self._embedding_device(), dtype=torch.bfloat16)
        self.mask_token.data = self.mask_token.data.to(device=self._embedding_device(), dtype=torch.bfloat16)
        self.drift_monitor.to(device=self._embedding_device(), dtype=torch.float32)
        meta_path = path / "meta_v3.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta.get("v3_settings"), dict):
                self.v3_settings.update(meta["v3_settings"])


__all__ = ["CausalDriftMonitorV3", "CascadingJEPAV3", "DriftBankV3"]
