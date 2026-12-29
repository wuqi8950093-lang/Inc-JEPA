"""Zero-shot Residual Reuse baseline for the locked cascade benchmark.

Adaptation of Balestriero et al., arXiv:2611.24778 Eq. (1):

    z_hat_{t+1}(a') = z_obs + mu(z_t, a') - mu(z_t, a_fact)

In the latent-only Push-T cascade there is no action-conditioned factual
world model with the paper's continuous action interface.  We therefore use
the frozen V2 model's current-instruction prediction difference relative to
the input baseline as the action-prediction difference, and estimate one
observed residual from the true first-step branch.  That residual is reused
for every later step without any new observation, cache refresh, or gradient
updates.  This is deliberately a zero-shot external baseline, not a claim of
an exact reproduction of the paper's continuous-control experiments.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from cascading_data_v3 import reordered_to_natural


def cuda_timed(fn):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    out = fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)), out


@torch.inference_mode()
def action_prediction_natural(model, z_nat: torch.Tensor, sc: Dict[str, Any]) -> torch.Tensor:
    """V2 local-FIM prediction under the current instruction, in natural order."""
    z_in = F.normalize(z_nat.float(), dim=-1, eps=1e-6)
    out = model(
        z_in[:, sc["order"]],
        sc["edit_mask"],
        sc["time_reord"],
        sc["role_reord"],
        sc["obj_reord"],
        sc["inst_reord"],
    )
    return reordered_to_natural(out["pred_latents"], sc["order"], z_nat.shape[1]).float()


@torch.inference_mode()
def rollout_residual_reuse(
    model,
    payload: Dict[str, Any],
    base_index: int,
    contexts: List[Dict[str, Any]],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Run K=1..8 closed-loop residual reuse and return one state per horizon."""
    z0 = F.normalize(payload["latent"][base_index, 0].float().to(device), dim=-1, eps=1e-6)
    z1_true = F.normalize(payload["latent"][base_index, 1].float().to(device), dim=-1, eps=1e-6)
    step_times: List[float] = []
    ms1, mu1 = cuda_timed(lambda: action_prediction_natural(model, z0.unsqueeze(0), contexts[0]))
    step_times.append(ms1)
    # Observed residual from the first true branch after the first action
    # prediction.  z_hat_1 = mu_1 + R_obs = z_1^true exactly.
    r_obs = z1_true - mu1[0]
    z_state = mu1[0] + r_obs
    rows = [
        {
            "K": 1,
            "z_state": z_state.unsqueeze(0),
            "step_ms": ms1,
            "cumulative_ms": ms1,
            "instruction": int(contexts[0]["instruction"]),
            "residual_rms": float(torch.sqrt(r_obs.pow(2).mean()).item()),
        }
    ]
    for j in range(1, 8):
        z_in = F.normalize(z_state.float(), dim=-1, eps=1e-6).unsqueeze(0)
        ms, mu = cuda_timed(lambda: action_prediction_natural(model, z_in, contexts[j]))
        step_times.append(ms)
        delta = mu[0] - z_in[0]
        z_state = z_in[0] + delta + r_obs
        rows.append(
            {
                "K": j + 1,
                "z_state": z_state.unsqueeze(0),
                "step_ms": ms,
                "cumulative_ms": float(sum(step_times)),
                "instruction": int(contexts[j]["instruction"]),
                "residual_rms": float(torch.sqrt(r_obs.pow(2).mean()).item()),
            }
        )
    return rows


__all__ = ["action_prediction_natural", "cuda_timed", "rollout_residual_reuse"]
