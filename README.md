# Inc-JEPA

**Incremental Counterfactual World Modeling via LLM-Guided Causal Routing and Bidirectional Latent Anchoring**

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25837669.svg)](https://doi.org/10.5281/zenodo.25837669)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-research%20release-ee4c2c.svg)](https://pytorch.org/)

**Author:** Qi Wu, Independent Researcher  
**Contact:** 784859276@qq.com  
**Repository:** [wuqi8950093-lang/Inc-JEPA](https://github.com/wuqi8950093-lang/Inc-JEPA)

> The archival v4 preprint is published on Zenodo with the DOI
> [`10.5281/zenodo.25837669`](https://doi.org/10.5281/zenodo.25837669).

## Overview

**Inc-JEPA** is a research codebase for editable latent world models. Given a
no-edit baseline trajectory and a local counterfactual instruction, it predicts
which object-time tokens are causally affected and updates only the affected
latent state. Unchanged anchor representations are computed once and reused
through an immutable KV-cache view, so a local edit does not require rerolling
the complete future.

This public release documents three stages of the project:

- **V2.0** - instruction-conditioned causal routing, bidirectional Latent-FIM
  anchoring, gated residual latent dynamics, and immutable KV-cache reuse on a
  6,000-sample Push-T counterfactual benchmark.
- **V3.0** - cascading latent intervention, event-triggered sparse refresh, and
  Toonflow-style user-guided spatial locking.
- **V4.0-v2** - a reference-frame-conditioned residual pixel decoder,
  active-frame sparse decoding, and a pixel-level user-space lock for
  closed-loop video evaluation.

All experiments were developed under a single-GPU research budget (one NVIDIA
RTX 3080 Laptop GPU with 16 GB VRAM, Python 3.13, PyTorch). The release is a
controlled study on synthetic Push-T data, not a general-purpose video world
model.

## Headline results

| System | Setting | Measurement | Headline |
|---|---|---|---:|
| V2.0 causal latent cache | Seq=1024, batch=1, warm-cache query rollout | 106.19 ms vs. 706.42 ms Global Rollout | **6.65×** |
| V3.0 Toonflow User-Guided Lock | Seq=1024, K=8, warm latent rollout | 838.4 ms vs. 6,018.2 ms | **7.18×** |
| V3.0 Toonflow User-Guided Lock | Seq=2048, K=8, warm latent rollout | 850.9 ms vs. 13,811.6 ms | **16.23×** |
| V4.0-v2 pixel pipeline | Seq=1024, K=8, closed-loop steady state | 1,866 ms; cold start 2,802 ms | **3.95×** steady state |
| V4.0-v2 pixel pipeline | Seq=2048, K=8, closed-loop steady state | 3,021 ms; cold start 5,138 ms | **5.42×** steady state |

The V2.0 **6.65×** result is the warm-cache query-rollout speedup at Seq=1024.
The **16.23×** result is measured by the V3.0 latent-space Toonflow lock at
Seq=2048 with K=8. At Seq=1024, K=8, the same V3.0 lock reaches **7.18×**.
These latent-stage speedups are reported separately from the full pixel
pipeline below.

For the V4.0-v2 closed-loop pixel evaluation at K=8:

- **Seq=1024:** steady-state end-to-end speedup **3.95×** (cold-start **2.71×**);
  edit-region PSNR **23.26 dB** / SSIM **0.9505**.
- **Seq=2048:** steady-state end-to-end speedup **5.42×** (cold-start **3.27×**);
  edit-region PSNR **22.06 dB** / SSIM **0.9486**.
- Across all aggregated V4.0-v2 records, the user-locked background has
  **PSNR = ∞** and temporal flicker variance **0.000e+00** because
  background pixels outside the accumulated user region are copied directly
  from the unedited reference frame.

## V4.0-v2 reference-residual rollout

![V4.0-v2 reference-residual rollout comparison](assets/fig_pixel_rollout_comparison_v4_pixel_v2.png)

**Figure:** V4.0-v2 closed-loop pixel rollout at Seq=1024, base=19, after
K=1,2,4,8 cumulative edits. Columns from left to right show the ground-truth
edited branch, Global Recompute Oracle, Toonflow User-Guided Lock, and 10×
absolute-error maps over the background only. The background error map for
Toonflow is identically black because pixels outside the accumulated user
region are reused from the unedited original. The moving object still shows
visible residual lag and ghosting in the decoded edit region.

### What changed in V4.0-v2

- A **10.28M-parameter reference-frame-conditioned residual decoder**
  (10,276,307 parameters) uses the unedited frame as a conditioning signal
  instead of reconstructing the static scene from scratch.
- **Active-frame sparse decoding** compares low-resolution temporal features
  between successive K steps and invokes the 256×256 decoder only for frames
  whose features changed. At Seq=1024, K=8, this reduces decoded frames from
  256 to 156 (-39.1%); at Seq=2048, K=8, from 512 to 328 (-35.9%).
- The **Toonflow user-space pixel lock** writes the unedited original pixels
  back outside the accumulated user-selected region. This gives a
  constructive zero-error guarantee for the locked background; it is not a
  claim that the decoder learned statistically perfect background stability.
- On the held-out V4.0-v2 decoder validation set, the model reaches **39.344 dB**
  frame-averaged PSNR over K in {0,1,4,8}, **34.559 dB** global-MSE PSNR for
  K>0, and **0.97639** SSIM for K>0.

## Method at a glance

1. **Counterfactual forking data.** A no-edit baseline and locally edited
   branches share a prefix. The model receives the baseline as anchor context
   and predicts the edited future, with object-time causal domains derived from
   the simulator.
2. **Causal latent routing.** A QLoRA-tuned Qwen2.5-3B backbone, a
   bidirectional Latent-FIM encoder, and an object-time router predict a causal
   mask and a gated residual latent field:
   `z_hat = z_base + sigmoid(M_pred) * Delta_z`.
3. **Immutable anchor caching.** Anchor hidden states and KV states are
   prefetched once. Each local query recomputes only a small suffix while
   reusing an immutable view of the anchor cache.
4. **Spatial and temporal locking.** V3.0 pins unselected latent tokens to the
   no-edit baseline; V4.0-v2 extends the same user-intent idea to pixels and
   skips decoder calls for unchanged frames.

## Scope, metric definitions, and limitations

- **Warm cache excludes the one-time anchor prefill.** V2.0 and V3.0 latent
  speedups are conditional on anchors already being encoded. Cold-cache
  latency includes anchor prefill and has a smaller speedup.
- **Latent-stage speed is not end-to-end pixel speed.** The 6.65×, 7.18×, and
  16.23× figures measure the latent rollout under their stated conditions.
  V4.0-v2 additionally includes ViT encoding, cache construction, full-sequence
  frame decoding, and local blending. Its steady-state result is 3.95×-5.42×;
  cold-start end-to-end is 2.71×-3.27×.
- **PSNR = ∞ is constructive.** Toonflow copies the original pixels
  outside the accumulated user mask. It proves absolute stability of the
  unedited region with respect to the original video, not physical correctness
  of unselected regions and not learned decoder fidelity.
- **Edit regions remain the bottleneck.** Closed-loop V4.0-v2 edit PSNR is
  22-23 dB. Predicted latent errors are amplified by the pixel decoder, and
  moving objects still exhibit ghosting and positional lag.
- **Benchmark scope.** Results use synthetic Push-T (96×96), a small number of
  held-out states, and a single local GPU budget. They are not a comparison
  against internet-scale video generators or robot foundation models.
  Cross-physics or PDE generalization is a future research direction and is not
  empirically validated in this release.

## Repository map

| Path | Contents |
|---|---|
| `src/` | V2/V3/V4 model, training, evaluation, diagnostic, and plotting code |
| `results/` | Experiment reports, metrics, logs, figures, and manuscript source |
| `assets/` | Figures used by the repository homepage |

Key reports:

- [`results/REPORT_V4_PIXEL_v4_pixel_v2.md`](results/REPORT_V4_PIXEL_v4_pixel_v2.md) - V4.0-v2 reference-residual decoder and closed-loop pixel results.
- [`results/REPORT_V3_BENCHMARK_v3_bench.md`](results/REPORT_V3_BENCHMARK_v3_bench.md) - V3.0 benchmark including Toonflow lock and its negative results.
- [`results/EXPERIMENT_REPORT_V2.md`](results/EXPERIMENT_REPORT_V2.md) - V2.0 causal-routing and cache study.

## Getting started

```bash
git clone https://github.com/wuqi8950093-lang/Inc-JEPA.git
cd Inc-JEPA
```

The repository is research code. Training and evaluation scripts are under
`src/`; each report records the exact configuration, checkpoint assumptions,
and measurement protocol used for its numbers. Model weights and latent
datasets are intentionally not committed to the Git repository because of
their size.

## Citation

If you use this code or the reported measurements, please cite the archival
preprint:

```bibtex
@misc{wu2026incjepa,
  title        = {Inc-JEPA: Incremental Counterfactual World Modeling via
                  LLM-Guided Causal Routing and Bidirectional Latent Anchoring},
  author       = {Wu, Qi},
  year         = {2026},
  publisher    = {Zenodo},
  howpublished = {Preprint},
  version      = {v4},
  doi          = {10.5281/zenodo.25837669},
  url          = {https://github.com/wuqi8950093-lang/Inc-JEPA}
}
```

## License

The preprint and release documentation are distributed under the
**Creative Commons Attribution 4.0 International (CC BY 4.0)** license. The
source code in the public repository is distributed under the MIT License.

## Contact

**Qi Wu**  
Independent Researcher  
784859276@qq.com
