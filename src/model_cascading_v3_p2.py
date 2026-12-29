"""Phase-2 model: deterministic event-triggered high-precision sparse refresh.

The Phase-1 weak-supervision MLP selector is replaced at inference by a
dual physical confidence gate:

    gate_probability > gate_threshold  AND  residual_rms > 0.008

followed by a strict Top-K budget (refresh_budget_fraction = 0.03125, i.e.
32 tokens at Seq=1024 and 64 at Seq=2048).  If no token passes the dual gate,
the refresh set is empty and the step runs query-only with no refresh cost.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from model_cascading_v3 import (
    CascadingJEPAV3,
    _jsonable_v3,
)


class CascadingJEPAV3P2(CascadingJEPAV3):
    def __init__(self, config, drift_hidden: int = 32):
        super().__init__(config, drift_hidden=drift_hidden)
        self.v3_p2_settings: Dict[str, Any] = {
            "refresh_budget_fraction": 0.03125,
            "refresh_max_tokens": 0,
            "gate_threshold": 0.80,
            "delta_rms_threshold": 0.008,
        "rank": "gate_probability",
        }

    # --------------------------------------------------------------- selector
    def select_refresh_tokens_p2(
        self,
        logits: torch.Tensor,
        delta: torch.Tensor,
        present: torch.Tensor,
        exclude: torch.Tensor,
        *,
        budget_tokens: int = 0,
        gate_threshold: Optional[float] = None,
        delta_rms_threshold: Optional[float] = None,
    ) -> torch.Tensor:
        """Event-triggered dual gate plus sparse Top-K selection."""
        features, gate, rms, _ = self.drift_features(logits, delta)
        gt = float(self.v3_p2_settings["gate_threshold"] if gate_threshold is None else gate_threshold)
        rt = float(
            self.v3_p2_settings["delta_rms_threshold"] if delta_rms_threshold is None else delta_rms_threshold
        )
        eligible = (
            present.bool()
            & (~exclude.bool())
            & (gate > gt)  # strict dual gate
            & (rms > rt)
        )
        cand = eligible.nonzero(as_tuple=False).squeeze(-1)
        if cand.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=logits.device)
        if budget_tokens <= 0:
            return torch.empty(0, dtype=torch.long, device=logits.device)
        # Physical confidence: high gate * high residual.  The two thresholds
        # are hard gates; Top-K only limits the step budget.
        rank_mode = str(self.v3_p2_settings.get("rank", "gate_probability"))
        if rank_mode == "residual_rms":
            confidence = rms
        elif rank_mode == "gate_times_rms":
            confidence = gate * rms
        elif rank_mode == "gate_squared_times_rms":
            confidence = gate * gate * rms
        elif rank_mode == "gate_over_rms":
            confidence = gate / (rms + 1e-6)
        elif rank_mode == "gate_squared_over_rms":
            confidence = (gate * gate) / (rms + 1e-6)
        else:
            confidence = gate
        order = torch.argsort(confidence[cand], descending=True, stable=True)
        cand = cand[order[: int(budget_tokens)]]
        return torch.sort(cand).values

    @torch.no_grad()
    def refresh_p2(
        self,
        logits: torch.Tensor,
        delta: torch.Tensor,
        present: torch.Tensor,
        exclude: torch.Tensor,
        n_tokens: int,
    ) -> torch.Tensor:
        frac = float(self.v3_p2_settings["refresh_budget_fraction"])
        budget = int(n_tokens * frac)
        if int(self.v3_p2_settings.get("refresh_max_tokens", 0)) > 0:
            budget = min(budget, int(self.v3_p2_settings["refresh_max_tokens"]))
        return self.select_refresh_tokens_p2(
            logits,
            delta,
            present,
            exclude,
            budget_tokens=budget,
            gate_threshold=float(self.v3_p2_settings["gate_threshold"]),
            delta_rms_threshold=float(self.v3_p2_settings["delta_rms_threshold"]),
        )

    # --------------------------------------------------------------- checkpoint
    def save_checkpoint_v3_p2(
        self, path: str | Path, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file

        path = Path(path)
        if "checkpoints_v3_p2" not in path.parts:
            raise ValueError(f"Refusing to write Phase-2 checkpoint outside checkpoints_v3_p2: {path}")
        path.mkdir(parents=True, exist_ok=True)
        adapter_sd = get_peft_model_state_dict(self.backbone)
        adapter_sd = {
            k: v.detach().cpu().contiguous() for k, v in adapter_sd.items() if v.is_floating_point()
        }
        save_file(adapter_sd, str(path / "adapter_model_v3_p2.safetensors"), metadata={"format": "pt"})
        peft_cfg = _jsonable_v3(self.backbone.peft_config["default"].to_dict())
        (path / "adapter_config_v3_p2.json").write_text(
            json.dumps(peft_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        inc_sd = {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if k.startswith("inc.") or k == "mask_token"
        }
        torch.save(inc_sd, path / "inc_modules_v3_p2.pt")
        torch.save(
            {k: v.detach().cpu() for k, v in self.drift_monitor.state_dict().items()},
            path / "drift_monitor_v3_p2.pt",
        )
        self.config.save(path / "config_v3_p2.json")
        meta = {
            "version": "v3.0-phase2",
            "llm_path": self.config.llm_path,
            "parameter_summary": self.parameter_summary(),
            "metadata": metadata or {},
            "v3_p2_settings": self.v3_p2_settings,
            "format": "all files use the _v3_p2 suffix",
            "selector": "dual_gate_0.80_0.008_plus_topK_budget_0.03125 (dev-calibrated; 0.65 floor failed precision>0.80)",
        }
        (path / "meta_v3_p2.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load_checkpoint_v3_p2(self, path: str | Path) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        path = Path(path)
        adapter = path / "adapter_model_v3_p2.safetensors"
        inc_path = path / "inc_modules_v3_p2.pt"
        mon_path = path / "drift_monitor_v3_p2.pt"
        if not (adapter.exists() and inc_path.exists()):
            raise FileNotFoundError(f"Incomplete Phase-2 checkpoint: {path}")
        sd = load_file(str(adapter))
        result = set_peft_model_state_dict(self.backbone, sd, adapter_name="default")
        missing_adapter = [
            k
            for k in getattr(result, "missing_keys", [])
            if "lora_" in k or "modules_to_save" in k or "mask_token" in k
        ]
        if missing_adapter:
            raise RuntimeError(f"Phase-2 adapter missing keys: {missing_adapter[:5]}")
        inc_sd = torch.load(inc_path, map_location=self._embedding_device(), weights_only=True)
        missing, unexpected = self.load_state_dict(inc_sd, strict=False)
        missing = [k for k in missing if k.startswith("inc.") or k == "mask_token"]
        unexpected = [k for k in unexpected if k.startswith("inc.") or k == "mask_token"]
        if missing or unexpected:
            raise RuntimeError(f"Phase-2 inc module mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        if mon_path.exists():
            mon_sd = torch.load(mon_path, map_location=self._embedding_device(), weights_only=True)
            self.drift_monitor.load_state_dict(mon_sd, strict=True)
            self.drift_monitor.to(device=self._embedding_device(), dtype=torch.float32)
        self.inc.to(device=self._embedding_device(), dtype=torch.bfloat16)
        self.mask_token.data = self.mask_token.data.to(device=self._embedding_device(), dtype=torch.bfloat16)
        meta_path = path / "meta_v3_p2.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta.get("v3_p2_settings"), dict):
                self.v3_p2_settings.update(meta["v3_p2_settings"])


__all__ = ["CascadingJEPAV3P2"]
