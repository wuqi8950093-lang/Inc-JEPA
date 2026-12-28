"""Incremental JEPA world model.

Core ideas implemented here
---------------------------
* A frozen 4-bit Qwen2.5 backbone with LoRA adapters ("LLM causal routing head").
* Bidirectional anchor encoder over prefix + suffix observed latent tokens.
* A query decoder that fills a locally masked (FIM) object-time region from anchors.
* Two losses: causal-domain BCE and latent-dynamics Smooth-L1.
* Cached incremental inference: anchor hidden states / context / KV cache are
  computed once; a new local edit only runs the query decoder and the LLM on the
  query suffix.

All tensor tensors are batch-size one by design. This is a hard requirement of
the project's RTX 3080 16GB memory budget and also keeps the incremental cache
semantics simple and auditable.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class IncJEPAConfig:
    llm_path: str = "models_cache/Qwen2.5-3B-Instruct"
    latent_dim: int = 1024
    max_time_steps: int = 64
    tokens_per_frame: int = 32
    anchor_dim: int = 256
    anchor_layers: int = 2
    anchor_heads: int = 4
    anchor_ff: int = 512
    query_layers: int = 2
    query_heads: int = 4
    query_ff: int = 512
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    load_in_4bit: bool = True
    gradient_checkpointing: bool = True
    causal_loss_weight: float = 1.0
    dynamics_loss_weight: float = 1.0
    router_hidden: int = 128
    router_bias: float = -2.0
    causal_pos_weight: float = 1.0
    freeze_llm_input_grad: bool = False
    max_vram_gb: float = 10.9
    num_instructions: int = 2
    zero_drift_weight: float = 0.0
    zero_drift_beta: float = 0.1

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["lora_target_modules"] = list(self.lora_target_modules)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IncJEPAConfig":
        data = dict(data)
        if "lora_target_modules" in data:
            data["lora_target_modules"] = tuple(data["lora_target_modules"])
        return cls(**data)

    def save(self, path: os.PathLike | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: os.PathLike | str) -> "IncJEPAConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def cuda_memory_report(device: Optional[torch.device] = None) -> Dict[str, float]:
    """Return allocated/reserved/peak information in GiB (safe on CPU-only runs)."""
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "peak_allocated_gb": 0.0, "peak_reserved_gb": 0.0}
    dev = device if device is not None else torch.device("cuda:0")
    g = float(1024**3)
    return {
        "allocated_gb": torch.cuda.memory_allocated(dev) / g,
        "reserved_gb": torch.cuda.memory_reserved(dev) / g,
        "peak_allocated_gb": torch.cuda.max_memory_allocated(dev) / g,
        "peak_reserved_gb": torch.cuda.max_memory_reserved(dev) / g,
    }


def set_cuda_memory_limit(max_gb: float = 10.9) -> None:
    """Hard-cap this process' CUDA allocator below the 11GB project redline.

    The cap is applied as a fraction of the physical device's total memory.
    It is a safety rail in addition to (not a replacement for) actual peak
    memory measurement. Call before the first CUDA allocation.
    """
    if not torch.cuda.is_available():
        return
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = min(1.0, float(max_gb) * (1024**3) / float(total))
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    print(f"[memory-guard] CUDA allocator cap: {max_gb:.2f} GiB ({fraction:.4f} of {total/1024**3:.2f} GiB)")


def _load_llm_backbone(config: IncJEPAConfig):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError(
            "IncrementalJEPAWorldModel requires a CUDA device: this project is configured for "
            "4-bit QLoRA/BF16 on the RTX 3080. CPU-only torch or a missing CUDA build would violate the protocol."
        )

    quant_config = None
    if config.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        config.llm_path,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=Path(config.llm_path).exists(),
    )
    model.config.use_cache = False

    if config.load_in_4bit:
        # Required even without checkpointing: freezes the quantized base,
        # upcasts normalization layers, and enables input grads for adapters.
        model.enable_input_require_grads()
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )

    lora = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(config.lora_target_modules),
    )
    peft_model = get_peft_model(model, lora)
    if config.gradient_checkpointing:
        peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peft_model.config.use_cache = False
    peft_model.train()
    return peft_model


class IncrementalJEPAWorldModel(nn.Module):
    """Incremental JEPA with a 4-bit Qwen2.5 causal-routing backbone.

    Sequence convention
    -------------------
    The input order is ``[anchors (edit_mask == 0), queries (edit_mask == 1)]``.
    Anchors contain both prefix and suffix temporal context; therefore the
    bidirectional anchor encoder sees future tokens. Queries are the locally
    modified FIM region and are always placed after anchors, which makes a
    cached incremental prefill semantically equivalent to the full causal pass.
    """

    def __init__(self, config: IncJEPAConfig):
        super().__init__()
        self.config = config
        self.backbone = _load_llm_backbone(config)

        base = self.backbone.base_model.model
        self._hidden_size = int(base.config.hidden_size)
        self._num_llm_layers = int(base.config.num_hidden_layers)

        inc = nn.ModuleDict()
        # --- anchor / FIM latent-side modules -------------------------------
        inc["latent_norm"] = nn.LayerNorm(config.latent_dim)
        inc["latent_to_anchor"] = nn.Linear(config.latent_dim, config.anchor_dim)
        inc["anchor_pos"] = nn.Embedding(config.max_time_steps, config.anchor_dim)
        inc["anchor_role"] = nn.Embedding(3, config.anchor_dim)
        inc["anchor_obj"] = nn.Embedding(3, config.anchor_dim)
        inc["instruction_anchor"] = nn.Embedding(config.num_instructions, config.anchor_dim)
        self.mask_token = nn.Parameter(torch.zeros(config.anchor_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.anchor_dim,
            nhead=config.anchor_heads,
            dim_feedforward=config.anchor_ff,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        inc["anchor_encoder"] = nn.TransformerEncoder(
            encoder_layer, num_layers=config.anchor_layers, enable_nested_tensor=False
        )
        inc["anchor_norm"] = nn.LayerNorm(config.anchor_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.anchor_dim,
            nhead=config.query_heads,
            dim_feedforward=config.query_ff,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        inc["query_decoder"] = nn.TransformerDecoder(decoder_layer, num_layers=config.query_layers)
        inc["query_norm"] = nn.LayerNorm(config.anchor_dim)

        # --- LLM input projections and semantic embeddings -------------------
        inc["anchor_to_llm"] = nn.Linear(config.anchor_dim, self._hidden_size)
        inc["query_to_llm"] = nn.Linear(config.anchor_dim, self._hidden_size)
        inc["llm_pos"] = nn.Embedding(config.max_time_steps, self._hidden_size)
        inc["llm_role"] = nn.Embedding(3, self._hidden_size)
        inc["llm_obj"] = nn.Embedding(3, self._hidden_size)
        inc["instruction_llm"] = nn.Embedding(config.num_instructions, self._hidden_size)
        inc["llm_norm"] = nn.LayerNorm(self._hidden_size)

        # --- heads ------------------------------------------------------------
        inc["router"] = nn.Sequential(
            nn.Linear(self._hidden_size, config.router_hidden),
            nn.GELU(),
            nn.Linear(config.router_hidden, 1),
        )
        inc["latent_predictor"] = nn.Sequential(
            nn.Linear(self._hidden_size, config.router_hidden),
            nn.GELU(),
            nn.Linear(config.router_hidden, config.latent_dim),
        )
        # Stable prior: causal domains are sparse; sigmoid(-2) ~= 0.119.
        nn.init.constant_(inc["router"][-1].bias, config.router_bias)
        nn.init.normal_(inc["latent_predictor"][-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(inc["latent_predictor"][-1].bias)
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)
        inc["anchor_pos"].weight.data.normal_(0.0, 0.02)
        inc["anchor_role"].weight.data.normal_(0.0, 0.02)
        inc["anchor_obj"].weight.data.normal_(0.0, 0.02)
        inc["instruction_anchor"].weight.data.normal_(0.0, 0.02)
        inc["instruction_llm"].weight.data.normal_(0.0, 0.02)
        self.inc = inc

        device = next(self.backbone.parameters()).device
        self.inc.to(device=device, dtype=torch.bfloat16)
        self.mask_token.data = self.mask_token.data.to(device=device, dtype=torch.bfloat16)
        self.mask_token.requires_grad_(True)
        self.latent_dim = config.latent_dim
        self.max_time_steps = config.max_time_steps

        for name, param in self.named_parameters():
            if name.startswith("inc."):
                param.requires_grad_(True)

    # ------------------------------------------------------------------ utils
    def _transformer(self):
        base = self.backbone.base_model.model
        # Qwen2ForCausalLM -> Qwen2Model (skip the huge 151k lm_head).
        return getattr(base, "model", base)

    def _embedding_device(self) -> torch.device:
        return self.mask_token.device

    def _llm_forward(
        self,
        embeds: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        cache_position: Optional[torch.Tensor] = None,
    ):
        if not torch.is_floating_point(embeds) or embeds.dtype != torch.bfloat16:
            embeds = embeds.to(torch.bfloat16)
        if self.config.freeze_llm_input_grad:
            embeds = embeds.detach()
        kwargs: Dict[str, Any] = {
            "inputs_embeds": embeds,
            "use_cache": use_cache,
            "return_dict": True,
        }
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        if past_key_values is not None:
            kwargs["past_key_values"] = past_key_values
        if cache_position is not None:
            kwargs["cache_position"] = cache_position
        out = self._transformer()(**kwargs)
        return out

    def _prepare_latents(self, clean_latents: torch.Tensor) -> torch.Tensor:
        """Normalize latent targets onto the unit sphere, then cast for bf16 IO."""
        if clean_latents.shape[0] != 1:
            raise ValueError("IncrementalJEPAWorldModel supports Batch Size = 1 only (project redline).")
        return F.normalize(clean_latents.float(), dim=-1, eps=1e-6).to(torch.bfloat16)

    def _normalize_instruction_ids(self, instruction_ids, numel: int) -> torch.Tensor:
        """Return a per-token instruction vector for the V2 branch instruction."""
        device = self.mask_token.device
        if instruction_ids is None:
            return torch.zeros(numel, dtype=torch.long, device=device)
        inst = torch.as_tensor(instruction_ids, device=device).long()
        if inst.ndim == 2:
            inst = inst[0]
        if inst.numel() == 1:
            inst = inst.expand(numel)
        if inst.numel() != numel:
            raise ValueError(f"instruction_ids has {inst.numel()} entries for {numel} tokens")
        return inst.clamp(0, self.config.num_instructions - 1)

    def _semantic_embeddings(self, time_ids, role_ids, object_ids, instruction_ids=None):
        t = time_ids.long().clamp(0, self.max_time_steps - 1)
        r = role_ids.long().clamp(0, 2)
        o = object_ids.long().clamp(0, 2)
        i = self._normalize_instruction_ids(instruction_ids, t.numel())
        a_t = self.inc["anchor_pos"](t)
        a_r = self.inc["anchor_role"](r)
        a_o = self.inc["anchor_obj"](o)
        a_i = self.inc["instruction_anchor"](i)
        l_t = self.inc["llm_pos"](t)
        l_r = self.inc["llm_role"](r)
        l_o = self.inc["llm_obj"](o)
        l_i = self.inc["instruction_llm"](i)
        return (a_t, a_r, a_o, a_i), (l_t, l_r, l_o, l_i)

    def _anchor_inputs(self, z, time_ids, role_ids, object_ids, instruction_ids=None):
        """Build anchor encoder inputs for a subset of tokens."""
        (a_t, a_r, a_o, a_i), (l_t, l_r, l_o, l_i) = self._semantic_embeddings(
            time_ids, role_ids, object_ids, instruction_ids
        )
        zn = self.inc["latent_norm"](z)
        x = self.inc["latent_to_anchor"](zn) + a_t + a_r + a_o + a_i
        return x, (l_t, l_r, l_o, l_i)

    def _query_inputs(self, time_ids, role_ids, object_ids, instruction_ids=None):
        (a_t, a_r, a_o, a_i), (l_t, l_r, l_o, l_i) = self._semantic_embeddings(
            time_ids, role_ids, object_ids, instruction_ids
        )
        m = self.mask_token.to(a_t.dtype).unsqueeze(0).expand(time_ids.numel(), -1)
        x = m + a_t + a_r + a_o + a_i
        return x, (l_t, l_r, l_o, l_i)

    def _encode_anchors(self, z_a, time_a, role_a, obj_a, instruction_a=None):
        x_a, llm_emb_a = self._anchor_inputs(z_a, time_a, role_a, obj_a, instruction_a)
        ctx_a = self.inc["anchor_encoder"](x_a.unsqueeze(0)).squeeze(0)
        ctx_a = self.inc["anchor_norm"](ctx_a)
        llm_a = self.inc["anchor_to_llm"](x_a + ctx_a)
        llm_a = self.inc["llm_norm"](llm_a + llm_emb_a[0] + llm_emb_a[1] + llm_emb_a[2] + llm_emb_a[3])
        return x_a, ctx_a, llm_a

    def _decode_queries(self, ctx_a, time_q, role_q, obj_q, instruction_q=None):
        x_q, llm_emb_q = self._query_inputs(time_q, role_q, obj_q, instruction_q)
        ctx_q = self.inc["query_decoder"](x_q.unsqueeze(0), ctx_a.unsqueeze(0)).squeeze(0)
        ctx_q = self.inc["query_norm"](ctx_q)
        llm_q = self.inc["query_to_llm"](x_q + ctx_q)
        llm_q = self.inc["llm_norm"](llm_q + llm_emb_q[0] + llm_emb_q[1] + llm_emb_q[2] + llm_emb_q[3])
        return x_q, ctx_q, llm_q

    def _heads(
        self,
        hidden: torch.Tensor,
        orig_norm: torch.Tensor,
        force_gate: Optional[float] = None,
    ):
        # PEFT's k-bit preparation keeps normalization layers in fp32, so the
        # transformer's last_hidden_state can be fp32 even though the backbone
        # compute dtype is bf16. Project the heads' weights accordingly.
        head_dtype = self.inc["router"][0].weight.dtype
        if hidden.dtype != head_dtype:
            hidden = hidden.to(dtype=head_dtype)
        logits = self.inc["router"](hidden).squeeze(-1)  # [N]
        delta = self.inc["latent_predictor"](hidden)  # [N, D] residual delta
        if force_gate is None:
            gate = torch.sigmoid(logits)
        else:
            gate = torch.full_like(logits, float(force_gate))
        pred = orig_norm.to(dtype=delta.dtype) + gate.unsqueeze(-1) * delta
        return logits, delta, pred, gate

    def _split_indices(self, edit_mask: torch.Tensor):
        if edit_mask.ndim != 2 or edit_mask.shape[0] != 1:
            raise ValueError("edit_mask must have shape [1, N].")
        q_idx = edit_mask[0].bool().nonzero(as_tuple=False).squeeze(-1)
        a_idx = (~edit_mask[0].bool()).nonzero(as_tuple=False).squeeze(-1)
        if q_idx.numel() == 0 or a_idx.numel() == 0:
            raise ValueError("A sample needs at least one anchor and one edited query token.")
        # Enforce [anchors, queries] order so cached prefill matches full causal pass.
        expected = torch.cat([a_idx, q_idx])
        if not torch.equal(expected, torch.arange(edit_mask.shape[1], device=edit_mask.device)):
            raise ValueError(
                "Inputs must be ordered [anchors (edit_mask=0), queries (edit_mask=1)]; "
                "got interleaved masks. Reorder samples during extraction."
            )
        return a_idx, q_idx

    # ------------------------------------------------------------- public API
    def prefill_anchors(
        self,
        clean_latents: torch.Tensor,
        edit_mask: torch.Tensor,
        time_ids: torch.Tensor,
        role_ids: torch.Tensor,
        object_ids: torch.Tensor,
        instruction_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Compute and cache all anchor-side representations once.

        The returned dict contains the bidirectional latent context, anchor LLM
        hidden states, past_key_values (if exposed by transformers), and the
        anchor router/dynamics outputs. Reuse it with ``forward_queries_cached``.
        """
        z = self._prepare_latents(clean_latents)
        a_idx, q_idx = self._split_indices(edit_mask)
        t = time_ids[0]
        r = role_ids[0]
        o = object_ids[0]
        inst = self._normalize_instruction_ids(instruction_ids, edit_mask.shape[1])
        x_a, ctx_a, llm_a = self._encode_anchors(z[0, a_idx], t[a_idx], r[a_idx], o[a_idx], inst[a_idx])

        attn = torch.ones((1, a_idx.numel()), dtype=torch.long, device=llm_a.device)
        pos = torch.arange(a_idx.numel(), device=llm_a.device).unsqueeze(0)
        out = self._llm_forward(llm_a.unsqueeze(0), attention_mask=attn, position_ids=pos, use_cache=True)
        hidden_a = out.last_hidden_state[0]
        orig_norm_a = z[0, a_idx]
        logits_a, delta_a, dyn_a, gate_a = self._heads(hidden_a, orig_norm_a)
        past = getattr(out, "past_key_values", None)
        # DynamicCache is mutated in-place by transformers on every forward
        # (even with use_cache=False). Keep an immutable snapshot of the anchor
        # K/V tensors; each warm query builds a fresh cache view from them so
        # repeated local edits cannot accumulate stale query K/V entries.
        past_layers = None
        if past is not None and hasattr(past, "layers"):
            past_layers = [
                (layer.keys, layer.values)
                for layer in past.layers
                if getattr(layer, "keys", None) is not None and getattr(layer, "values", None) is not None
            ]
        return {
            "x_a": x_a,
            "ctx_a": ctx_a,
            "llm_a": llm_a,
            "hidden_a": hidden_a,
            "logits_a": logits_a,
            "dyn_a": dyn_a,
            "delta_a": delta_a,
            "orig_norm_a": orig_norm_a,
            "gate_a": gate_a,
            "past_key_values": past,
            "past_layers": past_layers,
            "a_idx": a_idx,
            "q_idx": q_idx,
            "num_anchors": int(a_idx.numel()),
            "num_queries": int(q_idx.numel()),
            "attention_mask_a": attn,
        }

    def forward_queries_cached(
        self,
        clean_latents: torch.Tensor,
        anchor_cache: Dict[str, Any],
        edit_mask: torch.Tensor,
        time_ids: torch.Tensor,
        role_ids: torch.Tensor,
        object_ids: torch.Tensor,
        instruction_ids: Optional[torch.Tensor] = None,
        *,
        force_gate: Optional[float] = None,
        return_full: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Run only the query suffix using cached anchor context and KV cache."""
        z = self._prepare_latents(clean_latents)
        q_idx = anchor_cache["q_idx"]
        a_idx = anchor_cache["a_idx"]
        A = anchor_cache["num_anchors"]
        E = q_idx.numel()
        t = time_ids[0]
        r = role_ids[0]
        o = object_ids[0]
        inst = self._normalize_instruction_ids(instruction_ids, edit_mask.shape[1])
        _, _, llm_q = self._decode_queries(anchor_cache["ctx_a"], t[q_idx], r[q_idx], o[q_idx], inst[q_idx])

        past = anchor_cache["past_key_values"]
        if past is None:
            raise RuntimeError(
                "Anchor prefill did not expose past_key_values; cached incremental inference "
                "cannot run on this transformers build. Re-run the Stage 1 cache equivalence check."
            )
        # Build a fresh DynamicCache over the immutable anchor K/V snapshot.
        # transformers appends query K/V in-place to the cache object; reusing
        # the prefill cache object directly would mutate it after the first
        # query and make subsequent warm rollouts numerically unstable.
        if anchor_cache.get("past_layers") is not None:
            from transformers.cache_utils import DynamicCache

            pairs = anchor_cache["past_layers"]
            try:
                past_for_call = DynamicCache(ddp_cache_data=pairs, config=self._transformer().config)
            except TypeError:
                past_for_call = DynamicCache(ddp_cache_data=pairs)
        else:
            # Legacy tuple caches are immutable when passed with use_cache=False.
            past_for_call = past.to_legacy_cache() if hasattr(past, "to_legacy_cache") else past
        attn = torch.ones((1, A + E), dtype=torch.long, device=llm_q.device)
        pos = torch.arange(A, A + E, device=llm_q.device).unsqueeze(0)
        cache_position = torch.arange(A, A + E, device=llm_q.device)
        out = self._llm_forward(
            llm_q.unsqueeze(0),
            attention_mask=attn,
            position_ids=pos,
            past_key_values=past_for_call,
            use_cache=False,
            cache_position=cache_position,
        )
        hidden_q = out.last_hidden_state[0]
        logits_q, delta_q, pred_q, gate_q = self._heads(
            hidden_q, z[0, q_idx], force_gate=force_gate
        )
        if force_gate is None:
            pred_a = anchor_cache["dyn_a"]
            gate_a = anchor_cache["gate_a"]
        else:
            gate_a = torch.full_like(anchor_cache["logits_a"], float(force_gate))
            pred_a = anchor_cache["orig_norm_a"].to(dtype=anchor_cache["delta_a"].dtype) + gate_a.unsqueeze(-1) * anchor_cache["delta_a"]

        if not return_full:
            return {
                "causal_logits_query": logits_q,
                "pred_latents_query": pred_q,
                "hidden_query": hidden_q,
            }

        N = edit_mask.shape[1]
        logits = torch.full((N,), -6.0, dtype=logits_q.dtype, device=logits_q.device)
        pred = torch.zeros((N, self.latent_dim), dtype=pred_q.dtype, device=pred_q.device)
        logits[a_idx] = anchor_cache["logits_a"]
        logits[q_idx] = logits_q
        pred[a_idx] = pred_a
        pred[q_idx] = pred_q
        return {
            "causal_logits": logits.unsqueeze(0),
            "pred_latents": pred.unsqueeze(0),
            "causal_logits_anchor": anchor_cache["logits_a"],
            "causal_logits_query": logits_q,
            "pred_latents_anchor": pred_a,
            "pred_latents_query": pred_q,
            "hidden_anchor": anchor_cache["hidden_a"],
            "hidden_query": hidden_q,
            "gate_anchor": gate_a,
            "gate_query": gate_q,
            "num_anchors": A,
            "num_queries": E,
        }

    def forward(
        self,
        clean_latents: torch.Tensor,
        edit_mask: torch.Tensor,
        time_ids: torch.Tensor,
        role_ids: torch.Tensor,
        object_ids: torch.Tensor,
        instruction_ids: Optional[torch.Tensor] = None,
        *,
        return_hidden: bool = False,
        force_gate: Optional[float] = None,
    ):
        """Full forward used for QLoRA training and carbon-copy consistency checks.

        ``force_gate=None`` uses the learned causal router gate. ``force_gate=1``
        is the V2 no-router ablation (all future residuals applied).
        """
        z = self._prepare_latents(clean_latents)
        a_idx, q_idx = self._split_indices(edit_mask)
        t = time_ids[0]
        r = role_ids[0]
        o = object_ids[0]
        inst = self._normalize_instruction_ids(instruction_ids, edit_mask.shape[1])

        x_a, ctx_a, llm_a = self._encode_anchors(z[0, a_idx], t[a_idx], r[a_idx], o[a_idx], inst[a_idx])
        _, ctx_q, llm_q = self._decode_queries(ctx_a, t[q_idx], r[q_idx], o[q_idx], inst[q_idx])
        llm_all = torch.cat([llm_a, llm_q], dim=0)
        N = llm_all.shape[0]
        attn = torch.ones((1, N), dtype=torch.long, device=llm_all.device)
        pos = torch.arange(N, device=llm_all.device).unsqueeze(0)
        out = self._llm_forward(llm_all.unsqueeze(0), attention_mask=attn, position_ids=pos, use_cache=False)
        hidden_all = out.last_hidden_state[0]
        logits_all, delta_all, pred_all, gate_all = self._heads(hidden_all, z[0], force_gate=force_gate)

        A = a_idx.numel()
        result: Dict[str, Any] = {
            "causal_logits": logits_all.unsqueeze(0),
            "pred_latents": pred_all.unsqueeze(0),
            "hidden": hidden_all.unsqueeze(0) if return_hidden else None,
            "causal_logits_anchor": logits_all[:A],
            "causal_logits_query": logits_all[A:],
            "pred_latents_anchor": pred_all[:A],
            "pred_latents_query": pred_all[A:],
            "delta_latents": delta_all.unsqueeze(0),
            "gate": gate_all.unsqueeze(0),
            "ctx_anchor": ctx_a,
            "ctx_query": ctx_q,
            "num_anchors": A,
            "num_queries": int(q_idx.numel()),
        }
        return result

    def forward_global(
        self,
        clean_latents: torch.Tensor,
        edit_mask: torch.Tensor,
        time_ids: torch.Tensor,
        role_ids: torch.Tensor,
        object_ids: torch.Tensor,
        instruction_ids: Optional[torch.Tensor] = None,
        *,
        force_gate: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Baseline 1: global bidirectional encoding + full LLM recomputation.

        No local token cropping and no cache. Queries are masked, but the anchor
        encoder and the LLM see the complete sequence.
        """
        z = self._prepare_latents(clean_latents)
        a_idx, q_idx = self._split_indices(edit_mask)
        t, r, o = time_ids[0], role_ids[0], object_ids[0]
        inst = self._normalize_instruction_ids(instruction_ids, edit_mask.shape[1])
        x_a, llm_emb_a = self._anchor_inputs(z[0, a_idx], t[a_idx], r[a_idx], o[a_idx], inst[a_idx])
        x_q, llm_emb_q = self._query_inputs(t[q_idx], r[q_idx], o[q_idx], inst[q_idx])
        x_all = torch.cat([x_a, x_q], dim=0)

        ctx_all = self.inc["anchor_encoder"](x_all.unsqueeze(0)).squeeze(0)
        ctx_all = self.inc["anchor_norm"](ctx_all)
        A = a_idx.numel()
        ctx_a = ctx_all[:A]
        ctx_q = ctx_all[A:]

        llm_a = self.inc["anchor_to_llm"](x_a + ctx_a)
        llm_a = self.inc["llm_norm"](llm_a + llm_emb_a[0] + llm_emb_a[1] + llm_emb_a[2] + llm_emb_a[3])
        llm_q = self.inc["query_to_llm"](x_q + ctx_q)
        llm_q = self.inc["llm_norm"](llm_q + llm_emb_q[0] + llm_emb_q[1] + llm_emb_q[2] + llm_emb_q[3])
        llm_all = torch.cat([llm_a, llm_q], dim=0)
        N = llm_all.shape[0]
        attn = torch.ones((1, N), dtype=torch.long, device=llm_all.device)
        pos = torch.arange(N, device=llm_all.device).unsqueeze(0)
        out = self._llm_forward(llm_all.unsqueeze(0), attention_mask=attn, position_ids=pos, use_cache=False)
        hidden_all = out.last_hidden_state[0]
        logits_all, delta_all, pred_all, gate_all = self._heads(hidden_all, z[0], force_gate=force_gate)
        return {
            "causal_logits": logits_all.unsqueeze(0),
            "pred_latents": pred_all.unsqueeze(0),
            "hidden": hidden_all.unsqueeze(0),
            "causal_logits_anchor": logits_all[:A],
            "causal_logits_query": logits_all[A:],
            "pred_latents_anchor": pred_all[:A],
            "pred_latents_query": pred_all[A:],
            "gate": gate_all.unsqueeze(0),
            "num_anchors": A,
            "num_queries": int(q_idx.numel()),
        }

    def forward_unidirectional(
        self,
        clean_latents: torch.Tensor,
        edit_mask: torch.Tensor,
        time_ids: torch.Tensor,
        role_ids: torch.Tensor,
        object_ids: torch.Tensor,
        instruction_ids: Optional[torch.Tensor] = None,
        *,
        force_gate: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Baseline 2: prefix anchors only (no suffix/future anchors), no cache.

        Prefix anchors are those unedited tokens with role 0. All remaining
        unedited tokens (gap context + suffix) are excluded from the context.
        Missing token logits are filled with a low prior (-6) so full-sequence
        mask metrics honestly penalise the inability to predict future anchors.
        """
        z = self._prepare_latents(clean_latents)
        a_idx_all, q_idx = self._split_indices(edit_mask)
        t, r, o = time_ids[0], role_ids[0], object_ids[0]
        inst = self._normalize_instruction_ids(instruction_ids, edit_mask.shape[1])
        prefix_mask = (~edit_mask[0].bool()) & (r == 0)
        p_idx = prefix_mask.nonzero(as_tuple=False).squeeze(-1)
        if p_idx.numel() == 0:
            raise ValueError("Unidirectional baseline requires at least one prefix anchor (role 0).")
        x_p, ctx_p, llm_p = self._encode_anchors(z[0, p_idx], t[p_idx], r[p_idx], o[p_idx], inst[p_idx])
        _, ctx_q, llm_q = self._decode_queries(ctx_p, t[q_idx], r[q_idx], o[q_idx], inst[q_idx])
        llm_all = torch.cat([llm_p, llm_q], dim=0)
        M = llm_all.shape[0]
        attn = torch.ones((1, M), dtype=torch.long, device=llm_all.device)
        pos = torch.arange(M, device=llm_all.device).unsqueeze(0)
        out = self._llm_forward(llm_all.unsqueeze(0), attention_mask=attn, position_ids=pos, use_cache=False)
        hidden = out.last_hidden_state[0]
        orig_m = torch.cat([z[0, p_idx], z[0, q_idx]], dim=0)
        logits_m, delta_m, pred_m, gate_m = self._heads(hidden, orig_m, force_gate=force_gate)
        P = p_idx.numel()
        N = edit_mask.shape[1]
        logits = torch.full((N,), -6.0, dtype=logits_m.dtype, device=logits_m.device)
        # Missing suffix tokens are left at the no-edit baseline (no update).
        pred = z[0].to(dtype=pred_m.dtype).clone()
        valid = torch.zeros((N,), dtype=torch.bool, device=logits_m.device)
        logits[p_idx] = logits_m[:P]
        logits[q_idx] = logits_m[P:]
        pred[p_idx] = pred_m[:P]
        pred[q_idx] = pred_m[P:]
        valid[p_idx] = True
        valid[q_idx] = True
        return {
            "causal_logits": logits.unsqueeze(0),
            "pred_latents": pred.unsqueeze(0),
            "causal_logits_prefix": logits_m[:P],
            "causal_logits_query": logits_m[P:],
            "pred_latents_query": pred_m[P:],
            "valid_mask": valid.unsqueeze(0),
            "prefix_idx": p_idx,
            "num_prefix": P,
            "num_queries": int(q_idx.numel()),
        }

    # ---------------------------------------------------------------- losses
    def compute_loss(
        self,
        outputs: Dict[str, Any],
        clean_latents: torch.Tensor,
        causal_target: torch.Tensor,
        edit_mask: torch.Tensor,
        *,
        target_latents: Optional[torch.Tensor] = None,
        dynamics_mask: Optional[torch.Tensor] = None,
        pos_weight: Optional[float | torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        zero_drift_weight: Optional[float] = None,
        zero_drift_beta: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Two-sided V2 loss.

        * causal BCE over all tokens (or valid tokens for the unidirectional baseline)
        * Smooth-L1 latent dynamics over all tokens selected by ``dynamics_mask``
          (V2 uses the full causal counterfactual domain; V1 default is queries)
        * optional zero-drift Smooth-L1 on non-causal tokens, pulling the gated
          residual prediction back to the no-edit baseline latent
        """
        logits = outputs["causal_logits"].float()
        target = causal_target.float()
        if valid_mask is not None:
            valid = valid_mask.bool()
            logits_eval = logits[valid]
            target_eval = target[valid]
        else:
            logits_eval = logits
            target_eval = target
        if pos_weight is None:
            pos_weight = self.config.causal_pos_weight
        if isinstance(pos_weight, (int, float)):
            pw = torch.tensor(float(pos_weight), dtype=torch.float32, device=logits.device)
        else:
            pw = pos_weight.to(device=logits.device, dtype=torch.float32)
        loss_causal = F.binary_cross_entropy_with_logits(logits_eval, target_eval, pos_weight=pw)

        pred = outputs["pred_latents"].float()
        orig_z = F.normalize(clean_latents.float(), dim=-1, eps=1e-6)
        if target_latents is None:
            target_z = orig_z
        else:
            target_z = F.normalize(target_latents.float(), dim=-1, eps=1e-6)
        dyn_mask = edit_mask.bool() if dynamics_mask is None else dynamics_mask.bool()
        loss_dyn = F.smooth_l1_loss(pred[dyn_mask], target_z[dyn_mask], beta=0.1, reduction="mean")

        zdw = self.config.zero_drift_weight if zero_drift_weight is None else float(zero_drift_weight)
        zdb = self.config.zero_drift_beta if zero_drift_beta is None else float(zero_drift_beta)
        zero_loss = torch.zeros((), dtype=torch.float32, device=logits.device)
        if zdw > 0.0:
            bg = ~causal_target.bool()
            if valid_mask is not None:
                bg = bg & valid_mask.bool()
            if bg.any():
                zero_loss = F.smooth_l1_loss(pred[bg], orig_z[bg], beta=zdb, reduction="mean")

        total = (
            self.config.causal_loss_weight * loss_causal
            + self.config.dynamics_loss_weight * loss_dyn
            + zdw * zero_loss
        )
        # Keep all returned scalars detached for logging, but preserve total's graph.
        return {
            "loss": total,
            "causal_bce": loss_causal.detach(),
            "dynamics_smooth_l1": loss_dyn.detach(),
            "zero_drift": zero_loss.detach(),
        }

    # ------------------------------------------------------------ checkpoints
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lora = sum(
            p.numel()
            for n, p in self.named_parameters()
            if "lora_A" in n or "lora_B" in n
        )
        inc = sum(p.numel() for n, p in self.named_parameters() if n.startswith("inc.") or n == "mask_token")
        return {"total": total, "trainable": trainable, "lora": lora, "inc_modules": inc}

    def save_checkpoint(self, path: os.PathLike | str, metadata: Optional[Dict[str, Any]] = None) -> None:
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        adapter_sd = get_peft_model_state_dict(self.backbone)
        adapter_sd = {k: v.detach().cpu().contiguous() for k, v in adapter_sd.items() if v.is_floating_point()}
        save_file(adapter_sd, str(path / "adapter_model.safetensors"), metadata={"format": "pt"})
        self.backbone.peft_config["default"].save_pretrained(str(path))
        inc_sd = {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if k.startswith("inc.") or k == "mask_token"
        }
        torch.save(inc_sd, path / "inc_modules.pt")
        self.config.save(path / "config.json")
        meta = {
            "llm_path": self.config.llm_path,
            "parameter_summary": self.parameter_summary(),
            "metadata": metadata or {},
        }
        (path / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_checkpoint(self, path: os.PathLike | str) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        path = Path(path)
        adapter_path = path / "adapter_model.safetensors"
        if adapter_path.exists():
            sd = load_file(str(adapter_path))
            result = set_peft_model_state_dict(self.backbone, sd, adapter_name="default")
            missing_adapter = [
                k
                for k in getattr(result, "missing_keys", [])
                if "lora_" in k or "modules_to_save" in k or "mask_token" in k
            ]
            unexpected_adapter = list(getattr(result, "unexpected_keys", []))
            if missing_adapter or unexpected_adapter:
                print(f"[checkpoint] adapter load missing_adapter={missing_adapter[:4]} unexpected={unexpected_adapter[:4]}")
        inc_path = path / "inc_modules.pt"
        if inc_path.exists():
            inc_sd = torch.load(inc_path, map_location=self._embedding_device(), weights_only=True)
            missing, unexpected = self.load_state_dict(inc_sd, strict=False)
            missing = [k for k in missing if k.startswith("inc.") or k == "mask_token"]
            unexpected = [k for k in unexpected if k.startswith("inc.") or k == "mask_token"]
            if missing or unexpected:
                raise RuntimeError(f"inc module checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        self.inc.to(device=self._embedding_device(), dtype=torch.bfloat16)
        self.mask_token.data = self.mask_token.data.to(device=self._embedding_device(), dtype=torch.bfloat16)


__all__ = [
    "IncJEPAConfig",
    "IncrementalJEPAWorldModel",
    "cuda_memory_report",
    "set_cuda_memory_limit",
]
