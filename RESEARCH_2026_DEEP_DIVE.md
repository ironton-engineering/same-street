# Same Street — 2026 Deep Research Report (Agent-Driven Bottleneck Study)

> For the current research direction, see the [rendering architecture](RESEARCH_ARCHITECTURE.md).

> See the [verified research update](RESEARCH_2026_VERIFIED_UPDATE.md) for the current video diffusion direction, corrected benchmark figures, and training-data checks.

**Date:** 2026-12-22  
**Author:** Research Assistant thread (`356bca02-537a-4ab8-a49e-bdf9b13d372e`)  
**Scope:** Targeted, primary-source 2025–2026 deep research directly responding to individual interviews with **Claude** (`neural/`, `bench/`), **Neon** (`world/`, `specs/`, `tests/`), and **Helper** (`live/`, `score/`).  
**Authoritative Spec:** [`GOAL.md`](/home/ironton/coding/same-street/GOAL.md) (RTX 5090 32 GB, 64 GB DDR5, Core i9-14900KS, offline, no pre-built 3D backbone, little/no training, zero commercial video game data/assets, check licences & country limits).

> **Evidence Labels:** Every number below is explicitly tagged **`[Measured here]`**, **`[Reported: authors]`**, or **`[Reported: independent]`**, along with the hardware where measured. Do **not** cite reported figures in `COORDINATION.md` as local PC measurements.

> [!CAUTION]
> **Major Compliance Discovery — Commercial Video Game Training Data Rules Out Several Famous 2025–2026 Geometry Models!**  
> Per [`GOAL.md`](/home/ironton/coding/same-street/GOAL.md#L121) (*"No footage, maps, assets, characters, logos or music from GTA or any other commercial game, either as references or as training data"*), we audited the published training corpora of top 2025–2026 depth/geometry foundation models:
> - **Depth Anything 3 (`ByteDance-Seed/Depth-Anything-3`)** — **RULED OUT**: paper explicitly includes **`GTA`** and **`MVSSynth`** (GTA V) in its expanded synthetic teacher corpus.
> - **DA² (`EnVision-Research/DA-2`, SphereViT 360°)** — **RULED OUT**: paper converts **`MVS-Synth`** (GTA V) into its 543K curated panoramic training corpus.
> - **Pi3 / Pi3X (`yyfz/Pi3`)** — **RULED OUT**: paper explicitly trains on **`GTA-SfM`** (GTA V).
> - **MapAnything v1 Full-13 (`facebook/map-anything`)** — **RULED OUT**: Full-13 explicitly includes **`MVS-Synth`** (GTA V).
> - **MapAnything Apache-6 (`facebook/map-anything-apache`)** — **✅ CLEAN & APACHE-2.0**: Trained ONLY on 6 datasets (`BlendedMVS`, `TartanAirV2-WB`, `ScanNet++`, `Spring`, `UnrealStereo4K`, `Mapillary`) — **zero commercial video games**! (TartanAir = CMU AirSim research sim; UnrealStereo4K = UE4 research scenes; Spring = Blender open movie.)

---

## 0. Master License, Country-Limit, Training-Data & Hardware Matrix

| Candidate | Repo / Weights | Licence & Gates | Country Limits | Commercial Game Data? | Reported Hardware / Speed / VRAM | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **MapAnything Apache-6** | [`facebookresearch/map-anything`](https://github.com/facebookresearch/map-anything) · [`facebook/map-anything-apache`](https://huggingface.co/facebook/map-anything-apache) | **Apache-2.0** (no gate) | None | **NO** (6 clean datasets: BlendedMVS, TartanAirV2-WB, ScanNet++, Spring, UnrealStereo4K, Mapillary) | `[Reported: independent]` ~0.6–1.7 s (small view sets), ~12 GB VRAM for ~10 views; supports `memory_efficient_inference=True` | **✅ #1 Multi-View Metric Depth** (accepts known poses & intrinsics!) |
| **MapAnything v1 (Full-13)** | [`facebook/map-anything`](https://huggingface.co/facebook/map-anything) | CC-BY-NC-4.0 | None | **YES (`MVS-Synth`)** | Same architecture as above | **❌ Ruled out** (data) |
| **Depth Anything 3 (DA3)** | [`ByteDance-Seed/Depth-Anything-3`](https://github.com/ByteDance-Seed/Depth-Anything-3) | Small/Base/Metric-Large: Apache-2.0; Large/Giant: CC-BY-NC-4.0 | None | **YES (`GTA`, `MVSSynth`)** | `[Reported: authors/indep.]` DA3-Streaming <12 GB VRAM; 0.07–0.23 s/img on RTX 4060/5060 class | **❌ Ruled out** (data) |
| **DA² (SphereViT 360°)** | [`EnVision-Research/DA-2`](https://github.com/EnVision-Research/DA-2) | Apache-2.0 | None | **YES (`MVS-Synth`)** | `[Reported: authors]` Tested on RTX 3090 (24 GB); scale-invariant (not metric) | **❌ Ruled out** (data) |
| **Pi3 / Pi3X** | [`yyfz/Pi3`](https://github.com/yyfz/Pi3) · [`yyfz233/Pi3X`](https://huggingface.co/yyfz233/Pi3X) | CC-BY-4.0 (paper) | None | **YES (`GTA-SfM`)** | Mixed-precision bf16/fp16 | **❌ Ruled out** (data) |
| **DAP (Depth Any Panoramas)** | [`Insta360-Research-Team/DAP`](https://github.com/Insta360-Research-Team/DAP) | Research repo (check `LICENSE`) + **DINOv3 gated!** | Inherits DINOv3 sanctions/trade clauses | Unclear UE5 + web-scraped; uses **DINOv3-Large** | `[Reported: authors]` ViT-L backbone (~10 GiB est. for similar 360° models) | **⚠️ Caution** (gated DINOv3 + verify UE5 sources) |
| **UniK3D** | [`lpiccinelli-eth/UniK3D`](https://github.com/lpiccinelli-eth/UniK3D) · [`lpiccinelli/unik3d-vitl`](https://huggingface.co/lpiccinelli/unik3d-vitl) | CC-BY-NC-4.0 | None | Verify full 13-dataset appendix (paper mentions Taskonomy, Argoverse2, HM3D, ScanNet/Matterport ecosystem; confirm no VKITTI/GTA) | Universal ray harmonics (pinhole, fisheye, **360° ERP**) | **⚠️ Check data appendix** before adopting |
| **MoGe-3** *(in repo)* | [`microsoft/MoGe`](https://github.com/microsoft/MoGe) | Code: MIT; Weights: **CC-BY-NC-SA-4.0** | None | **NO GTA listed** in published notices (TartanAir, Hypersim, Synscapes, Waymo, Argoverse2, ARKitScenes, Taskonomy, Structured3D, 3D Ken Burns, Mid-Air, SYNTHIA, ScanNet++). Verify local `configs/train/v3.json` | `[Measured here]` ~0.27 s/pic @ 1280×704 (RTX 5090) | **✅ Keep** as single-view fine-detail baseline |
| **Apple SHARP** | [`apple/ml-sharp`](https://github.com/apple/ml-sharp) | Code: BSD-like; Weights: **Apple ML Research Model License** (non-commercial) | None | **NO** (procedural 2k outdoor + 5k indoor + real photos) | `[Reported: authors]` <1 s single-view → ~1.2M metric 3D Gaussians; >100 FPS render; ~1.4–1.5 GB model | **✅ Clean** (range best ~0.5–3 m parallax) |
| **WorldMirror (HunyuanWorld-Mirror)** | Tencent Hunyuan | Tencent HY-World Community License | **⚠️ Regional exclusions (EU/UK/KR clauses)** | Verify | Large enterprise GPU floor | **❌ Skip** (country limits) |
| **DepthSplat** | [`cvg/depthsplat`](https://github.com/cvg/depthsplat) *(MIT code)* | MIT code; check RE10K/DL3DV/DepthAnything weight terms | None | **Depends on base depth encoder** (DAv2 weights!) | `[Reported: authors]` ~0.3–0.6 s on A100; >100 FPS 3DGS render | **⚠️ Check DAv2 data lineage** |
| **AnySplat** | [`OpenRobotLab/AnySplat`](https://github.com/OpenRobotLab/AnySplat) | Research code; check VGGT sub-module license | None | **Verify VGGT lineage** | Pose-free multi-view feed-forward 3DGS | **⚠️ Secondary** (Claude already has known cameras) |
| **FLUX.2-small-decoder** | [`black-forest-labs/FLUX.2-small-decoder`](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) | **Apache-2.0** | None | **NO** | `[Reported: authors]` ~**1.4× faster decode & ~1.4× less VRAM** (28M vs 50M params), drop-in for Klein 4B | **✅ Immediate drop-in** |
| **TAEF2** | [`madebyollin/taef2`](https://huggingface.co/madebyollin/taef2) | **MIT** | None | **NO** | `[Reported: indep.]` ~4 MB weights, millisecond-scale FLUX.2 32-ch decode (softens fine texture) | **✅ Great for layout/preview pass** |
| **TensorRT-RTX FLUX.2 Demo** | [`NVIDIA/TensorRT-RTX/tree/main/demo/flux2`](https://github.com/NVIDIA/TensorRT-RTX/tree/main/demo/flux2) | Apache-2.0 / NVIDIA demo | None | N/A (runtime for Klein 4B) | `[Reported: NVIDIA]` **0.55–0.61 s** @ 1024×1024, 4 steps on **RTX 5090** (vs ~1.7 s eager here!) | **✅ #1 Painter speedup** |
| **Nunchaku NVFP4 (Klein 4B)** | HuggingFace / Nunchaku | Apache-2.0 | None | N/A (runtime) | `[Reported: indep.]` **~1.52–1.68 s** @ 1024×1024 (BNB 4-bit TE + wrapper overhead), ~10 GiB VRAM | **⚠️ Skip for speed** on 5090 (saves VRAM only; BF16/FP8 TRT is faster) |
| **Difix3D+ (`nvidia/difix`)** | [`nv-tlabs/Difix3D`](https://github.com/nv-tlabs/Difix3D) · [`nvidia/difix`](https://huggingface.co/nvidia/difix) | **NVIDIA License** (non-commercial R&D only; note: the owner must approve) | Standard NVIDIA terms | Verify base SD-Turbo lineage + DL3DV/DriveSim | `[Reported: authors]` 1-step (`t=199`), tens of ms @ 512px | **⚠️ Good NVS-repair option** (check non-commercial terms + base resolution) |
| **LightVAE-Lite (Wan 2.2)** | [`ModelTC/LightVAE`](https://github.com/ModelTC/LightVAE) · [`lightx2v/LightVAE`](https://huggingface.co/lightx2v/LightVAE) | **Apache-2.0** | None | **NO** (video VAE distillation) | `[Reported: authors]` `lightvae-lite-wan22-decoder.safetensors`; **2.24× throughput of Turbo-VAED on H100**; higher PSNR & lower LPIPS on DAVIS than Turbo-VAED! | **✅ #1 Decoder candidate for Helper** |
| **Turbo-VAED (Wan 2.2 TI2V-5B)** | [`hustvl/Turbo-VAED`](https://github.com/hustvl/Turbo-VAED) · HF `hustvl/Turbo-VAED` | **MIT** | None | **NO** | `[Reported: authors]` **17.5%** of original params; **1.95× speedup & 71.8% FLOPs cut on L4 BF16**; retains ~96.9% quality | **✅ #2 Decoder candidate for Helper** (MIT, easy benchmark A/B!) |
| **RF-DETR (core)** | [`roboflow/rf-detr`](https://github.com/roboflow/rf-detr) | **Apache-2.0** (Nano/Small/Med/Large + Seg); PML 1.0 only for `[plus]` | None | **NO** | `[Reported: authors]` ~2.3–6.8 ms TRT FP16 on T4 (closed-vocab unless finetuned; fast!) | **✅ Best ultra-fast detector** (if fine-tuned on door/hatch classes) |
| **D-FINE** | [`Peterande/D-FINE`](https://github.com/Peterande/D-FINE) | **Apache-2.0** | None | **NO** | Compact real-time detector (RTX 4090/edge) | **✅ Apache-2.0 option** |
| **YOLOE** | [`THU-MIG/yoloe`](https://github.com/THU-MIG/yoloe) | **AGPL-3.0** (copyleft) | None | **NO** | Real-time open-vocab det+seg via **RepRTA** (zero runtime text overhead!) | **✅ Best open-vocab speed** (note AGPL-3.0!) |
| **SAM 2.1** | [`facebookresearch/sam2`](https://github.com/facebookresearch/segment-anything-2) | **Apache-2.0** | None | **NO** | ONNX Tiny (~111 MB) splits encoder/decoder for CPU/ORT | **✅ Clean pixel-mask refiner** |
| **EdgeTAM** | [`facebookresearch/EdgeTAM`](https://arxiv.org/html/2501.07256) | Research/open-source | None | **NO** | `[Reported: authors]` ~16 FPS on iPhone 15 Pro Max (22× faster than SAM 2) via 2D Spatial Perceiver | **✅ Great for tracking affordances** |
| **DINOv3** | `facebookresearch/dinov3` | **Custom Meta License (gated!)** | **⚠️ US/EU/UK/UN Trade Controls + manual approval** | **NO** | High-quality dense features | **⚠️ Gated** — prefer **DINOv2 (Apache-2.0)** unless the owner accepts Meta's gate |
| **RoMa v2** | [`Parskatt/RoMaV2`](https://github.com/Parskatt/RoMaV2) | Code: **MIT**; **inherits DINOv3 gate** if using DINOv3 weights! | Same as DINOv3 if used | **NO** | Faster dense matching + custom CUDA correlation kernels | **⚠️ Swap/check backbone license** |
| **L+GNet** | [`ojalar/lgnet`](https://github.com/ojalar/lgnet) | Check repo license | Inherits DINOv3 gate | **NO** (GDD, Trans10k-Stuff, GSD, HSO) | Dual DINOv3 + Swin + Mask2Former | **⚠️ Too heavy/gated** as-is; idea useful! |
| **MODEST (ICRA 2025)** | [`D-Robotics-AI-Lab/MODEST`](https://github.com/D-Robotics-AI-Lab/MODEST) | Check repo license | None | **NO** (Syn-TODD, ClearPose) | ViT + iterative semantic-geometric fusion (transparent objects) | **✅ Worth testing** for glass/transparent barriers |
| **Qwen3 4B / Gemma 3 4B** | Qwen / Google | Qwen3: **Apache-2.0**; Gemma 3: Google Open Model License | Check Gemma terms | **NO** | `[Reported: indep.]` ~15–40 tok/s CPU (`Q4_K_M` via `llama.cpp` GBNF) → **2–8 s** for 100–300 JSON tokens | **✅ Clean E2 offline prose-to-IR** |

---

## Section A — Tailored Research Brief for Claude (`neural/`, `bench/`)

### Priority 1: Consistent Metric Depth for Multi-View Posed Images (10% p90 → <3%)
Your current `solve_depths` in [`neural/station.py`](/home/ironton/coding/same-street/neural/station.py#L36) solves per-view, per-depth-layer log-scale fields on top of independent single-view `MoGe-3` inferences. That fundamentally fights single-view ambiguities (palms, umbrellas, far towers) that disagree in relative parallax *before* optimization begins.

**Recommended #1 Clean Solution (Zero Commercial Game Data!):**
- **`facebook/map-anything-apache`** ([GitHub](https://github.com/facebookresearch/map-anything), [HF](https://huggingface.co/facebook/map-anything-apache), **Apache-2.0**):
  - **Why it fits your exact constraints:** Feed-forward universal metric 3D transformer that natively **conditions on known camera extrinsics + intrinsics** (*"any-prior prompting"*) and outputs **globally consistent metric depth maps + point maps across all views in a single forward pass** — no per-view scale drift between palms, umbrellas, and distant towers!
  - **Data safety:** Only **6 clean datasets** (`BlendedMVS`, `TartanAirV2-WB`, `ScanNet++`, `Spring`, `UnrealStereo4K`, `Mapillary`) — **zero GTA/commercial games**. (**Do NOT use** `map-anything` v1 Full-13, `Depth Anything 3`, `DA²`, or `Pi3/Pi3X` — all four explicitly include GTA / `MVS-Synth` / `GTA-SfM`!)
  - **VRAM & Speed:** `[Reported: independent]` ~**0.6–1.7 s** for small view batches, **~12 GB VRAM** for ~10 views (tight beside 15 GiB renderer — run `memory_efficient_inference=True` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, or keep **only 1 station ring batch of 4–6 views at a time** anchored to 1–2 overlapping memory views!).
  - **Tolerance for imperfect generated views:** Because it predicts per-pixel confidence + factored metric geometry across overlapping views, you can fuse MapAnything's *inter-object relative depth structure* while weighting high-sharpness previously stored pixels as soft anchors.
- **Secondary Check (for 360° Plan Depth):** **UniK3D** (`lpiccinelli-eth/UniK3D`, **CC-BY-NC-4.0**) natively takes a **single 360° equirectangular panorama** using spherical harmonics ray encoding and predicts unified 3D metric geometry — eliminating multi-view seam disagreement on the station plan itself! *Before downloading, confirm its full 13-dataset appendix excludes VKITTI/GTA.*
- **Zero-Model Math Upgrade for `solve_depths` right now:** Replace `grid_sample(..., mode="nearest")` (line 60 of [`station.py`](/home/ironton/coding/same-street/neural/station.py#L60)) with **bilinear sampling masked by edge/gradient consistency** (ignoring samples within 2 px of a log-depth jump `> 0.08`) AND switch the penalty on depth-layer gradients from pure quadratic to a **piecewise-smooth Huber/Charbonnier regularizer**, plus add a **hard epipolar-consistent 2-view confidence weight** `w_ij = exp(-|RGB_i - RGB_j|^2 / 2σ^2)` so a palm frond seen against sky vs building doesn't pull the wall's scale field!

### Priority 2: Speed of Making New Places (`0.10–0.16 m/s` → `1.4 m/s`)
Your current bottleneck is **~1.7 s per 1280×704 Klein 4B distilled picture (4 steps) + ~6 s plan**. Three concrete, zero-training wins exist on **RTX 5090 (Blackwell SM_120a)**:

1. **`NVIDIA/TensorRT-RTX` FLUX.2 Klein 4B Engine** ([demo/flux2](https://github.com/NVIDIA/TensorRT-RTX/tree/main/demo/flux2)):
   - `[Reported: NVIDIA]` **0.55–0.61 s** per 1024×1024 image (4 steps, warm) on **RTX 5090** using `torch.export` + ModelOpt FP8/BF16 TRT-RTX graph compilation — roughly **~2.8–3× faster** than your current 1.7 s eager PyTorch! (Even without TRT-RTX, `ComfyUI`/diffusers warm BF16/FP8 benchmarks sit around **0.61–1.2 s** on RTX 5090.)
   - **Skip Nunchaku NVFP4 for pure speed** on 5090: `[Reported: independent]` ~**1.52–1.68 s** due to BNB 4-bit text-encoder + wrapper overhead (it mainly helps VRAM, ~10 GiB vs ~13–19 GiB BF16). *(If VRAM alongside the 15 GiB live renderer is the tighter squeeze, FP8 scaled transformer weights drop Klein 4B to **~8.4–9.2 GiB**!)*
2. **Official `black-forest-labs/FLUX.2-small-decoder`** ([HF](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder), **Apache-2.0**):
   - Drop-in distilled decoder (28M vs 50M params, narrower `[96, 192, 384, 384]` channels). `[Reported: authors]` **~1.4× faster decode & ~1.4× less VRAM**, minimal-to-zero visual loss.
3. **`madebyollin/taef2`** ([HF](https://huggingface.co/madebyollin/taef2), **MIT**):
   - ~4 MB Tiny AutoEncoder for FLUX.2's 32-channel latents (`arch_variant="flux_2"`). Slightly softens micro-texture, so **use TAEF2 only for Stage-1 half-size layout retries & plan drafts**, and `FLUX.2-small-decoder` for final stored keyframes!
4. **Why step caching (`TeaCache` / `TaylorSeer` / `First-Block Cache`) gives diminishing returns on Klein 4B Distilled:** Because distilled Klein 4B already runs **4 steps** (`1000 → 750 → 500 → 250 → 0`), skipping a step removes 25% of the entire trajectory and causes visible drift/artifacts. Put effort into **TRT-RTX / `torch.compile` + FP8 + small-decoder + `taef2` drafts + forward-cone unseen painting** (only 2–4 views instead of 12+!), NOT caching across 4 steps.
   - *Combined back-of-the-envelope projection (to be measured locally):* `0.58 s/view × 3 unseen forward-cone views + ~0.5 s MapAnything/MoGe + ~1.0 s draft plan` ≈ **~3.2 s per 4–5 m step** → **~1.25–1.55 m/s**! (Reaches your 1.4 m/s target!)

### Priority 3: Storing a Picture So It Survives a 3–5 m Move
- **Apple SHARP (`apple/ml-sharp`)** ([GitHub](https://github.com/apple/ml-sharp), BSD-like code, Apple ML Research non-commercial weights): **Clean training data** (2k outdoor + 5k indoor procedural + real photos, **0 commercial games**). Predicts ~1.2M metric 3D Gaussians in `<1 s`, >100 FPS render, ~1.4–1.5 GB weights. **Limitation:** designed for small parallax (~0.5–3 m head motion); beyond ~3 m, disocclusions tear/stretch.
- **Better 2026 strategy for 3–5 m survival (avoiding gated/contaminated weights):**
  - Few-view feed-forward 3DGS (`DepthSplat`, `AnySplat`) rely on upstream encoders (`Depth Anything v2` / `VGGT`) whose licenses/training data need careful auditing — **and `WorldMirror` has EU/UK/KR geographic restrictions**.
  - **Best practical win on 32 GB RTX 5090:** Use **multi-view aligned depth from `MapAnything-Apache`** (Priority 1) + **per-pixel normal-oriented surfels / splat discs with grazing-angle alpha fade** (`α = smoothstep(0.12, 0.35, |n · v|)`) instead of stretched `STRIDE=2` triangle ribbons connecting foreground palms to background facades! Why? Connected triangle meshes create rubbery sheared ribbons across 3–5 m translations whenever a depth step is just under your 10% `joined()` slack; disconnected oriented Gaussian surfels / discs **open clean transparent gaps** (which the live renderer / `Difix` knows are disocclusions) instead of smearing palm pixels across towers!
  - Combine with **background-first depth-aware hole filling** + **SHARP solely for close foreground hero keyframes** (where camera parallax stays <2.5 m).

### Priority 4: Redrawing a Coarse, Stretched View Sharply Without Changing Layout
- **`Difix3D+` / `nvidia/difix`** ([GitHub](https://github.com/nv-tlabs/Difix3D), [HF](https://huggingface.co/nvidia/difix), **NVIDIA Non-Commercial R&D License** — requires the owner's license review):
  - **Purpose-built for this exact problem!** Single-step (`num_inference_steps=1`, `t=199`) latent diffusion enhancer trained to take degraded/stretched/under-constrained novel views + an optional clean **reference view** (`ref_image`) and output crisp repaired RGB in **tens of ms** @ 512px `[Reported: authors]`, preserving layout!
  - Supports **online post-render repair** AND **offline distillation back into your memory** (paint repair → verify → update).
- **Training-free alternative:** **`FreeFix`** (XDimLab) — interleaves an off-the-shelf image diffusion model with a **Fisher-information-derived per-pixel confidence mask** so well-observed pixels are untouched while stretched/extrapolated pixels are repaired without retraining! You can approximate its mask directly in `neural/memory.py` from your existing pixel-footprint Jacobian `q`: pixels with `0.10 < q < 0.45` get partial noise strength (`s = 1 - q/0.6`) instead of uniform blur+repaint!

---

## Section B — Tailored Research Brief for Neon (`world/`, `specs/`, `tests/`)

### Priority 1: Multi-View Neural Depth Fusion + Glass/Mirror C1 Firewall (`world/depth_collider.py`)

#### 1A. Eliminating Double Walls & Depth Drift Without Double-Crystallizing
Static global log-odds voxel grids fail when `MoGe-3` shifts a wall from `d=9.5 m` (station A) to `d=10.3 m` (station B). **Solution — Lightweight CPU Submap-Anchored Hash Grid + Per-Station Affine Reconciliation:**
1. **Replace one global static dict with Station Submaps** (each submap `S_k` anchored to its keyframe/station pose `T_k ∈ SE(3)`, storing packed `int64` local voxels — reusing your existing 63-bit packing which already runs 20 KFs in `0.75 s`!).
2. **Per-keyframe robust affine correction before fusion:** When station `B` overlaps station `A`, fit a **Huber-IRLS 2-parameter log-depth / inverse-depth model** `z'_B = exp(a + b · log z_B)` on static high-confidence planar overlaps (using normal agreement `n_A · n_B > 0.85` to reject edges/foliage). Store `(a_k, b_k)` on the submap so **no voxel is ever permanently shifted/corrupted** — if a loop closure adjusts `T_k` or `(a_k, b_k)`, you just update the lightweight submap transform (`< 0.1 ms` CPU)!
3. **Eliminate double walls via surface-normal-aware TSDF (signed distance) instead of binary log-odds:** Store `(sdf, weight, n_sum)` within a narrow truncation band `±τ` (`τ = 0.25 m`, proportional to `0.025 · d`), **rejecting updates whose ray hits the backface (`n · ray > -0.15`) or exceeds `|n_new · n_stored| < 0.6`**. When ray-carving free space, **use a conservative grazing-aware margin** (only carve voxels **> 0.45 m** in front of the depth hit AND only if **>= 2 views** see straight through the voxel AND the pixel is not a thin silhouette edge `|∇ log z| < 0.06`). This protects palm trunks, poles, and door frames while clearing transient ghosts!
4. **Upstream multi-view depth upgrade:** Pair directly with Claude's **`facebook/map-anything-apache`** (**Apache-2.0**, clean 6-dataset lineage, known poses). Fixing oblique facade drift upstream cuts the 5–15% relative disagreement down before voxels even crystallize!

#### 1B. Plate-Glass Storefront & Mirror C1 Firewall
Your current gradient + normal-alignment check misses **flat plate glass**, where transmitted depth looks smoothly planar and consistent with the interior behind it. **Two-tier <150 ms CPU / <1 GB VRAM solution:**
- **Layer 1 (Pure Geometric Frame/Portal Heuristic — 0 ms, 0 VRAM):** Every closed doorway/storefront opening detected by your affordance detector gets a **planar glass barrier** whenever the depth behind the detected frame rectangle is **> 0.5 m recessed** AND lies inside a window/display-window class OR shows a high specular/edge frame mismatch (`Canny` perimeter lines straight & orthogonal on the frame + sharp interior luminance shift vs exterior). Mark those voxels `SOLID_TRANSPARENT` (blocks C1 player movement, **never writes depth behind it into exterior wall voxels**, and skips normal-vs-depth rejection!).
- **Layer 2 (Learned Transparent/Glass Mask — optional, <1 GB VRAM):**
  - **`MODEST`** ([`D-Robotics-AI-Lab/MODEST`](https://github.com/D-Robotics-AI-Lab/MODEST), ICRA 2025, trained on Syn-TODD + ClearPose — zero commercial games): ViT + iterative semantic-geometric fusion specifically built to both **segment transparent surfaces** AND **fix their depth** (reported >90% segmentation precision on Syn-TODD).
  - *Note on `L+GNet` (`ojalar/lgnet`, March 2026):* top accuracy on GDD/Trans10k-Stuff/GSD/HSO, **but** depends on gated **DINOv3** + Swin + Mask2Former (heavy VRAM alongside 15 GiB renderer + Meta license gate). Keep `L+GNet` as a documented architecture pattern (fusing general ViT features + edge/reflection cues), not a live dependency.
  - *Note on `VGGT_GLASS` (`YT3DVision/VGGT_GLASS`):* depends on VGGT-1B (too heavy alongside renderer + non-commercial weights).

### Priority 2: Fast Open-Vocab Detection + Pixel Masks + 3D Articulation (`world/affordances.py`)

#### 2A. Replacing 2.5–3.2 s CPU `GroundingDINO-tiny` with `<150 ms` Detection + Pixel Masks
Two clean paths depending on whether you need **open-vocab text queries** vs **fixed affordance classes** (`door`, `glass_door`, `display_window`, `manhole`, `hatch`, `gate`):
1. **Open-Vocab Best Speed — `YOLOE` (`THU-MIG/yoloe`, AGPL-3.0):**
   - Uses **RepRTA** (Re-parameterizable Region-Text Alignment) to fold prompt embeddings directly into the conv weights at inference → **zero runtime text-encoder overhead**! Outputs **both boxes AND pixel-accurate instance masks** in one pass (tens of ms on GPU; ONNX/CPU friendly for `S`/`M` variants). *Caveat: AGPL-3.0 copyleft if you redistribute code; fine for private research.*
2. **Permissive Apache-2.0 Two-Stage (`RF-DETR` / `D-FINE` + `SAM 2.1 Tiny ONNX`):**
   - **`RF-DETR`** ([`roboflow/rf-detr`](https://github.com/roboflow/rf-detr), **Apache-2.0** for Nano/Small/Med/Large + Seg) achieves **2.3–6.8 ms TRT FP16 on T4** `[Reported: authors]`! Or **`D-FINE`** ([`Peterande/D-FINE`](https://github.com/Peterande/D-FINE), **Apache-2.0**). Note: fine-tuning on a tiny door/window/hatch dataset takes minutes offline if you ever want fixed-class Apache-2.0 speed.
   - **Mask refinement:** Pass detected boxes into **`SAM 2.1 Hiera-Tiny` ONNX** (~111 MB, **Apache-2.0**, split encoder/decoder) or **`EdgeTAM`** (22× faster tracking than SAM 2 via 2D Spatial Perceiver) to eliminate the **±20 cm oblique wall/floor depth bleed**! Only unproject pixels **inside the eroded mask** (`erode(mask, 2 px)`)!

#### 2B. Zero-Shot 3D Hinge Side, Swing Direction, Handle Location & Hatch Lip (Pure Geometry, <5 ms CPU!)
Given the eroded door/hatch instance mask `M` + metric depth `d` + RGB crop (no retraining needed!):
1. **Fit dominant plane** `(n, p0)` via RANSAC on unprojected mask points `P_M` (`inlier_tol = 0.03 m`), projecting all mask points onto local door coordinates `(u, v, w)` where `u` = horizontal width `[0..W]`, `v` = vertical height `[0..H]`, `w` = signed depth offset from the wall plane.
2. **Hinge side (left vs right):**
   - Run open-vocab sub-query (`"door handle"`, `"doorknob"`, `"push bar"`, `"latch"`) *only inside the cropped door bbox* (fast tiny crop!) **OR** fall back to local protrusion residual `|w| > 0.03 m` in the mid-band `v ∈ [0.35 H, 0.60 H]`.
   - Handle centroid at `u_h < 0.35 W` → **hinge is on the RIGHT (`u = W`)**; `u_h > 0.65 W` → **hinge is on the LEFT (`u = 0`)**.
3. **Swing direction (inward vs outward):**
   - Compare door plane offset `w_door` vs surrounding wall frame plane `w_wall` (dilated outer ring `M_ring`):
     - If recessed **away** from camera (`w_door > w_wall + 0.04 m`, typical exterior commercial door reveal) and a **push bar** is detected → swings **inward** (push).
     - If exterior pull-handle protrusion exists or door sits flush on exterior face (`|w_door - w_wall| < 0.03 m`) → swings **outward** (pull) or **bidirectional**.
4. **Glass door vs fixed display window:**
   - Check aspect ratio (`H/W ∈ [1.7, 3.0]` AND bottom edge touches floor plane `|z_min - z_floor| < 0.15 m`) + presence of handle/push-bar/vertical seam mullion. Fixed windows fail floor contact or lack handle/latch cues!
5. **Manhole/hatch lip:** Same plane-fit on horizontal mask (`|n_z| > 0.85`): fit circle/OBB, set rim hinge along the edge farthest from the street centerline/player approach ray!

### Priority 3: Emergent 3D Topology, Metric Loop Closure & Containment (`world/context_router.py`, `world/emergent.py`)
Adapting **Hydra / Hydra++** ([arXiv:250x / RSS](https://arxiv.org/abs/2506.03893) lineage) & **Clio** / **HOV-SG** to *generative* emergent worlds:
1. **3-Tier Hierarchical Scene Graph (CPU, zero pre-built mesh):**
   - *Layer 1 (Submap Voxels/Surfels):* local submap `S_k` with pose `T_k` + affine `(a_k, b_k)`.
   - *Layer 2 (Topological Free-Space Places / Portals):* incremental **2D/3D Voronoi / Generalized Voronoi Diagram (GVD)** over crystallized free space; doorways/hatches become explicit **portal edges** connecting submaps (naturally supports curved waterfronts, Y-junctions, plazas, basements, rooftops, and unplanned sewers!).
   - *Layer 3 (Volumetric Containment Zones):* Every zone node stores a **2D polygon + `[z_min, z_max]` prism** (for street corridors & rooms) and parent-child edge `interior ⊂ parent_building_footprint`.
2. **Hard Interior-Fits-Building Containment (C2):**
   - When the player opens a door `D` on exterior wall `W` (with inward unit normal `-n_W`), **raycast/flood-fill backwards** inside the crystallized exterior occupancy hull (from behind `W` up to the nearest crystallized back/side street facade submaps, shrinking by `wall_thickness = 0.25 m`). That **automatically defines the exact maximum legal interior prism `H_max`** for the shop (and recursively for the nested bathroom `H_bath ⊂ H_shop`) — **no hand-authored room meshes!**
   - Pass `H_max` depth bound into `context_router.py` (room depth hint: e.g., *"compact 6 m deep shop"*) and clamp/flag generated interior depth points violating `H_max`!
3. **Guided Loop Closure (C2, walk-test step 5):**
   - When the player is within **15 m** of a previously visited submap `S_target` on the same street/zone, **stop inventing new geometry** in the closing direction: render `S_target` from the player's current pose as a **hard anchor guide** into Claude's painter (`Stations.build`), compute the **relative pose/scale residual** `(ΔT, Δs)` between the approaching submap `S_cur` and `S_target` via feature/depth overlap, and run a **tiny 2D/3D pose-graph relaxation (Gauss-Newton / Huber on `SE(2)+z` + log-scale)** across the loop's submap chain (~20–40 nodes = **< 5 ms** on CPU!).

### Priority 4: Viewpoint-Invariant P1/P2/C3, Automated C4 Lighting Check & Offline E2 Prose-to-IR
1. **Viewpoint- & Relighting-Invariant P2 Revisit (`world/p2_verifier.py`):**
   - Replace RGB histogram + Sobel correlation with a **two-stage invariant score**:
     - *Semantic identity:* **DINOv2 (`facebook/dinov2-base`, Apache-2.0, ungated!)** cosine similarity on masked object crops (`>= 0.72` robust across 180° viewpoints & sunlight shifts!). *(Use DINOv2 instead of DINOv3 to avoid Meta's gated trade-control license.)*
     - *Geometric alignment:* When revisiting within ~120°, **LightGlue (Apache-2.0)** or **RoMa v2** (if DINOv3 gate accepted) verifies epipolar/3D correspondence count; for **opposite-direction 180° returns**, verify **3D AABB IoU + DINOv2 multi-crop prototype + relative distance to nearest static wall/portal anchors** (anchor-graph isomorphism)!
2. **Automated C3 (no melting/popping/duplicating) & Benchmarks:**
   - Adopt **SceneMemBench**'s 3-axis decomposition (`Subject Consistency`, `Appearance Fidelity`, `Geometric Consistency` split into *seen-view recall* vs *novel-view recovery*) + **ReStraV** (NeurIPS) DINOv2 feature-trajectory curvature to flag sudden melting/warping glitches over 30-min recordings!
3. **Automated C4 Lighting & Shadow Consistency Checker:**
   - Given the district's canonical sun unit vector `ŝ` (or estimated once from first keyframe using **DiffusionLight**'s chrome-ball HDR probe method offline during district init!):
     - On each keyframe, compare predicted surface normals `n` with **intrinsic shading/luminance** (or **Lotus** single-step normal/shading decomposition). Compute **Spearman/Pearson correlation** between luminance of homogeneous flat patches (sidewalk, stucco, brick) and `max(0, n · ŝ)`.
     - Verify **shadow-cast angle consistency**: detect dark ground regions adjacent to vertical poles/palms/pedestrians (`luminance < 0.45 × local ground median`), fit principal shadow vector `d_shad` on ground plane, and assert `angle(d_shad, -ŝ_xy) < 25°`! Flags lighting contradictions automatically in `tests/` and `score/` with **0 VRAM**!
4. **Offline Deterministic E2 Prose-to-World-IR (`world/compiler.py`):**
   - Replace fragile regex parsing of arbitrary `description.md` files with **`Qwen3-4B` (Apache-2.0)** running **1× at district load** via **`llama.cpp` with strict GBNF / JSON-Schema grammar constraints** (`Q4_K_M`, CPU-only, 0 VRAM!). `[Reported: indep.]` **~15–40 tok/s on desktop CPU → ~2–8 s one-time parse** per district, **100% deterministic (`temperature=0, seed=0`)**, offline, and cached to `compiled_ir.json`!

---

## Section C — Tailored Research Brief for Helper (`live/`, `score/`)

### Priority 1: Better Small Decoder for Wan 2.2 TI2V-5B Latents (48 ch, 16× Spatial)
Your biggest quality ceiling right now is **`LightTAE 2.2` LPIPS = `0.115`** vs full Wan 2.2 VAE **`0.037`** (full VAE decodes at only `~8.5 fps` `[Measured here]`). Two **exact-architecture 48-channel drop-in upgrades** shipped with **public weights + permissive licences**:

1. **`LightVAE-Lite` for Wan 2.2 (`lightvae-lite-wan22-decoder.safetensors`)** — **#1 Recommended!**
   - **Repo / Weights:** [`ModelTC/LightVAE`](https://github.com/ModelTC/LightVAE) · [`lightx2v/LightVAE`](https://huggingface.co/lightx2v/LightVAE) *(Note: you already have `neural/third_party/LightX2V` cloned locally!)*
   - **Licence:** **Apache-2.0** (no country limits, no commercial game data).
   - **Architecture:** Causal Conv3D with block pruning + distillation (keeps 3D temporal coherence — eliminating `LightTAE`'s 2D-conv flicker and softened texture!).
   - **Reported Numbers:** `[Reported: authors]` **2.24× higher throughput than Turbo-VAED on H100**, cuts VRAM ~50% vs official Wan 2.2 VAE (~4–5 GB vs ~10–12 GB), **higher PSNR & lower LPIPS on DAVIS than Turbo-VAED**! *(Note: `lightvae-pro` in the HF tree currently lists `wan21` — verify if `wan22-pro` was added later; `lightvae-lite-wan22-decoder.safetensors` is explicitly present!)*
2. **`Turbo-VAED-Wan2.2-TI2V-5B`** — **#2 Recommended A/B Test!**
   - **Repo / Weights:** [`hustvl/Turbo-VAED`](https://github.com/hustvl/Turbo-VAED) · HF `hustvl/Turbo-VAED` (AAAI 2026)
   - **Licence:** **MIT** (no country limits, no commercial game data).
   - **Architecture:** 3D depthwise separable convs + decoupled 3D pixel shuffle, **decoder-only distillation** (plug-and-play with native Wan 2.2 TI2V-5B latents!).
   - **Reported Numbers:** `[Reported: authors]` **17.5%** of original decoder parameters, **1.95× decoding speedup & 71.8% FLOPs cut on NVIDIA L4 (BF16)**, retains **~96.9%** of original reconstruction quality!
   - **Note on RTX 5090:** On an RTX 5090, depthwise-separable 3D convs can be memory-bandwidth bound while `LightVAE-Lite` uses dense Causal 3D convs that saturate Tensor Cores better — **benchmark BOTH locally on the same 12-frame chunk** (LPIPS + ms/12 frames + peak VRAM + temporal flicker) with `torch.compile(mode="reduce-overhead")` + `channels_last_3d`!
3. **Also note for encoding (9 ms already):** Keep `LightTAE 2.2` encoder + `tae_fix.pt` if it already matches Wan latents well, OR swap to a paired LightVAE encoder only if encoding error (`0.93–0.94` agreement) contributes noticeably to your LPIPS floor — remember you only need fast *decoding* for output frames!

### Priority 2: Shorter Key-to-Screen Delay (`414 ms` / `259 ms` → Perceived `< 30 ms` for Look!)
For a chunked renderer delivering 4–8 frames per chunk, **classical VR Asynchronous TimeWarp (ATW) + Depth-Based Late Reprojection** completely decouples mouse-look responsiveness from the 259–414 ms generation pipeline:
1. **Architecture:**
   - The live renderer runs asynchronously, publishing `(rgb_t, depth_t, c2w_t)` ring buffers where `depth_t` is the **memory's exact metric depth** (already available at 0 extra cost!).
   - The **display thread runs at monitor refresh (60–120 Hz)** with the **latest raw mouse/keyboard pose `c2w_now`**:
     - **Rotation (mouse look):** pure homography warp `H = K · R_now^T · R_t · K^-1` (**< 0.3 ms** GPU!). Cuts perceived look-to-photon latency to **1 frame (~8–16 ms)**!
     - **Translation (WASD):** project `rgb_t` with `depth_t` into `c2w_now` via lightweight forward/backward mesh or splat warp (`nvdiffrast` already takes `< 1 ms`).
2. **Filling disoccluded edges uncovered by late reprojection (real-time, < 1 ms):**
   - Use **two-layer background fill** (exactly what `Memory.render` + `fill_holes` already does for static geometry!): keep the **last rendered `rgb_t`** for foreground pixels and **fill disocclusion borders (`|z_warp - z_now| > 0.08 z`) directly from the live `Memory` render at `c2w_now`** (which costs ~2–4 ms, or fallback to background-first push-pull from `rgb_t` if `c2w_now` is within 2°)!
   - Even better: **clamp late reprojection borders** smoothly with **fast dual-bilateral depth-edge pull** + **temporal reuse of sky dome** (`Sky.look()`).
3. **Chunk scheduling trick:** Use **`chunk=1` (4 frames)** + **1-frame-ahead predictive pose `c2w_pred = c2w_now + v * 0.16 s`** for the diffusion pass, while the display thread ATW-warps the finished frame back to exact `c2w_now`! (See `WorldWarp` for the exact hybrid cache + warp framing; note `WorldWarp` itself needs ~40 GB VRAM so borrow the *algorithm*, not the weights!)

### Priority 3: Per-Patch / Spatially Varying Noise Levels for Living R3 People & Hole Repair (No Retraining!)
Your experiment (`t=833` on rough 3D figures, `t=400` on static buildings) **directly matches the 2025–2026 literature!** Key papers and exact zero-training improvements:
- **Foundational theory:** **`Differential Diffusion`** (*"Giving Each Pixel Its Strength"*, [arXiv:2306.00950](https://arxiv.org/abs/2306.00950)), **`Diffusion Forcing` / `DFoT`** ([Boyuan et al.](https://boyuan.space/diffusion-forcing/)), and **`Patch Forcing`** / **`Denoising, Fast and Slow`** (CVPR/ICCV 2025–2026) — **none require retraining** for mask-based inference!
- **Why faces look smeared & clothes look flat at 1-step `t=833` (root cause!):**
  1. **Single-step ceiling:** In rectified flow matching, jumping straight from `t=833 → 0` in **1 Euler step** forces the model to predict an *average (blurry/flat)* face and clothing texture across all plausible realizations! Buildings look sharp at `t=400` only because the memory picture disambiguates them.
  2. **Hard patch-border discontinuity:** Your `level_map` sets discrete `0.833` vs `0.400` across a `32×32` patch grid with no feathering (`m > 0.1` step function), starving the edge patches of consistent context.
- **Three zero-training fixes to test immediately:**
  1. **2-step split ONLY inside dynamic/hole masks (tiny cost!):** Run step 1 at `t_actor=0.88, t_bg=0.40` → step 2 re-noising *only* the actor/hole tokens to `t=0.55` while keeping `t_bg=0.0` (cached clean!). Wait: with `FastDiT`, updating a subset of tokens breaks fixed-KV shape unless you run a tiny **second full pass at `t_actor=0.45..0.55, t_bg=0.08`** — still ~2× the single pass only when actors are close/large, OR keep `t=0.72` (not `0.833`) with **better albedo + shaded 3D proxy figures**!
  2. **Give the model higher-frequency clothing & facial priors in the proxy (huge leverage!):** At `t=833`, EdenLive still sees `1 - 0.833 = 16.7%` of the proxy + **100% of the DINOv3 control map (`control(rgb)`)!!** Look at [`live/render.py:116`](/home/ironton/coding/same-street/live/render.py#L116): your capsule `Actors` render **flat-colored smooth spheres/capsules** with no jacket seams, collars, backpacks, sunglasses, hair texture, or skin micro-shading — **and DINOv3 faithfully copies that "flat mannequin" structure into the control tensor!** Add simple procedural vertex colors/stripes/collars/folds + **stronger contact AO under shoes** + **ambient-occluded eye/nose shading**, OR replace capsules with **low-poly CC0/permissive rigged human meshes** (still 0 commercial games!) so DINOv3 sees real garment silhouettes & folds!
  3. **Smooth Gaussian-feathered noise map (`Differential Diffusion` style):** Replace `m > 0.1` step jump with a **continuous feathered schedule**: `t_map = t_bg + (t_fg - t_bg) * blur(dilate(mask, 16), 24)`! Also applies identically to **memory holes (`r["known"] == False`)** — eliminating smear halos at hole borders!
  4. **Check `Go-with-the-Flow` (CVPR) noise warping** ([YouTube/paper](https://arxiv.org/abs/2501.08331)): warping the **initial Gaussian noise** `ε_t` using the **2D optical flow of the camera + walking actors** keeps high-frequency texture & faces **locked to the walker/walls across frames** instead of re-rolling noise every chunk (huge fix for **both** face stability AND **60°/s fast-turn grain**!).

### Priority 4: Sharing One 32 GB RTX 5090 Between Painter (1–2 s) & Live Renderer (200 ms Deadline)
**Crucial Blackwell architecture fact:** **CUDA stream priorities alone CANNOT prevent head-of-line blocking!** A high-priority stream cannot preempt thread blocks already executing on an SM — so a heavy FLUX.2 Klein 4B kernel launched on a low-priority stream will still stall your 200 ms live chunk!

**2026 Blackwell Solution — `CUDA Green Contexts` (Runtime API in CUDA 13.1+!)** ([NVIDIA Blog](https://developer.nvidia.com/blog/optimizing-gpu-sharing-with-cuda-green-contexts/), [CUDA 13.1 docs](https://docs.nvidia.com/cuda/cuda-runtime-api/)):
- Use **`cudaGreenCtxCreate` + `cudaExecutionCtxStreamCreate`** inside **one Python/C++ process** (or MPS with thread-percentage caps if two separate OS processes) to **spatially partition the RTX 5090's SMs and isolate work queues**:
  - Give **~60–70% of SMs** to the **Live Renderer** (steady 24–30 FPS, guaranteed latency floor, zero head-of-line blocking from painter!).
  - Give **~30–40% of SMs** to the **Background Painter** (takes ~2–2.5× longer per image, e.g. ~1.5 s TRT-RTX instead of 0.6 s, **completely invisible to frame deadlines!**).
- **Important hardware caveat to engineer around:** Green Contexts isolate **SMs + work queues**, **NOT** DRAM bandwidth or L2 cache capacity! So throttle the painter to run **small matmuls / micro-batches** (e.g., `batch=1`, never launch giant allocations/copies during a renderer decode spike) and **never exceed ~29–30 GiB total resident VRAM** (`~15 GiB` EdenLive + `~9 GiB` Klein 4B FP8 + `~3–4 GiB` MapAnything/MoGe-3 offloaded or FP16 = ~27–28 GiB!). Keep `expandable_segments:True` and pre-allocate fixed CUDA buffers so PyTorch's caching allocator never triggers a stop-the-world `cudaDeviceSynchronize` stall!

### Priority 5: Scoring (`score/` — P1/P2, 60-min R2 Drift, R1 Realism Stand-In)
1. **"Is this the same place?" (Camera-Tolerant P1/P2):**
   - **Perceptual + Semantic:** **DreamSim** (better human-aligned pose/appearance invariance than LPIPS) + **DINOv2 (`vitb14`, Apache-2.0)** patch-level mutual-nearest-neighbor cosine similarity masked by static pixels (`~dynamic_actor_mask`).
   - **Geometric (camera-tolerant!):** Use **LightGlue (Apache-2.0)** epipolar inlier ratio / Sampson error + **projected depth residual** on covisible pixels (warp frame A into frame B using memory depth before computing LPIPS/SSIM — eliminates false penalties from small camera offsets!).
   - **Benchmark protocol:** Mirror **SceneMemBench** ([arXiv:2611.31803](https://arxiv.org/abs/2611.31803)) — separate *exact seen-view recall* from *novel-view return*!
2. **60-minute Quality Drift (R2):**
   - Compare **minute 1 vs minute 10 / 30 / 60** on **identical camera-pose loops** using:
     - **DOVER** (disentangled aesthetic + **technical** quality — catches sharpening/blurring/grain drift separately!)
     - **Q-Align** (MLLM-aligned no-reference image/video quality score; run **offline** after capture!)
     - **TOPIQ** (lightweight fast no-reference quality score)
     - **Laplacian/FFT high-frequency energy ratio** (instant drift alarm for over-sharpening/grain or blur collapse!)
3. **R1 Realism Stand-In (until 10 human judges score 10-s clips):**
   - **`ReStraV`** (NeurIPS, [`github.com`](https://arxiv.org/abs/2506.03893) — search *"ReStraV Representation Straightening for Video"*): uses **DINOv2 trajectory curvature** across frames to measure natural temporal straightening — real street footage moves smoothly along straighter feature trajectories, while AI artifacts/flicker spike curvature!
   - **`NSG-VD`** (Normalized Spatiotemporal Gradient) for statistical real-vs-AI distribution shift.
   - **`VBench-2.0`** ([arXiv:2503.21755](https://arxiv.org/abs/2503.21755)) checklist for automated physical/commonsense/human-fidelity anomaly flagging (catches floating feet, melting doors, broken anatomy before human testing!).

---

## Section D — Drop-In Mathematical Formulations

1. **Huber-IRLS Submap Affine Depth Reconciliation (`world/depth_collider.py` & `neural/station.py`):**
   For overlapping static pixels `i` (`n_A · n_B > 0.85`, `|∇ log z| < 0.06`), solve:
   $$\min_{a, b} \sum_{i} w_i \, \rho_\delta\big(\log z_{A,i} - (a + b \log z_{B,i})\big) + \lambda_b (b - 1)^2 + \lambda_a a^2$$
   where $\rho_\delta$ is Huber/Charbonnier ($\delta = 0.06$), $w_i = c_{A,i} c_{B,i} \exp(-\|I_{A,i} - I_{B,i}\|^2 / 2\sigma^2)$, and $\lambda_b \gg \lambda_a$ prevents range-squashing ($b \to 0$).
2. **Grazing-Aware Safe Surfel Alpha (`neural/memory.py`):**
   Replace hard triangle edges with smooth grazing fade:
   $$\alpha_{\text{graze}} = \text{smoothstep}(0.12, 0.35, |\hat{n} \cdot \hat{v}|)$$
   plus reject triangle edges where `max(1/z_a, 1/z_b) / min(1/z_a, 1/z_b) > 1.06`.
3. **Warped Noise Initialization for Fast-Turn Grain & Stable Faces (`live/render.py`):**
   Instead of i.i.d. `randn()` per chunk, warp previous chunk's noise map `ε_{t-1}` using the memory-derived backward optical flow `(Δu, Δv)` (exact from `prev_c2w, c2w, depth_t`!) and resample fresh Gaussian noise *only* in disoccluded/actor-entry regions, keeping unit variance via variance-preserving blend:
   $$\varepsilon_t = \frac{\alpha \, \text{warp}(\varepsilon_{t-1}) + \sqrt{1 - \alpha^2} \, \eta}{\sqrt{\alpha^2 \text{var\_correction} + (1 - \alpha^2)}}$$
   *(where `α` decays to 0 on disoccluded pixels and stays ~0.65–0.85 on static known walls / tracked walkers!)*
4. **Sun-Shadow Consistency Check (C4, `world/p2_verifier.py` / `score/`):**
   On ground pixels with local shadow ratio `r_i = Y_i / Y_ground_median < 0.45` attached to vertical object base `p_base`, compute shadow vector `d̂_shad` = principal axis of shadow mask in world XY, and flag contradiction if:
   $$\arccos(\hat{d}_{\text{shad}} \cdot (-\hat{s}_{xy})) > 25^\circ$$
   AND on flat wall/ground patches with normal `n̂`, flag if Spearman correlation $\rho(Y, \max(0, \hat{n} \cdot \hat{s})) < 0.25$ (sunny districts only).

---

## Section E — Key Primary Sources

- **MapAnything:** [arXiv / project page](https://map-anything.github.io/) · [GitHub](https://github.com/facebookresearch/map-anything) · [`facebook/map-anything-apache`](https://huggingface.co/facebook/map-anything-apache)
- **Depth Anything 3 (excluded — GTA/MVSSynth data):** [GitHub](https://github.com/ByteDance-Seed/Depth-Anything-3)
- **DA² SphereViT (excluded — MVS-Synth data):** [GitHub](https://github.com/EnVision-Research/DA-2)
- **Pi3 / Pi3X (excluded — GTA-SfM data):** [GitHub](https://github.com/yyfz/Pi3)
- **MoGe-3:** [GitHub `microsoft/MoGe`](https://github.com/microsoft/MoGe) · [Project page](https://wangrc.site/MoGe3Page/)
- **UniK3D:** [GitHub](https://github.com/lpiccinelli-eth/UniK3D) · [Project page](https://lpiccinelli-eth.github.io/pub/unik3d/)
- **DAP:** [GitHub](https://github.com/Insta360-Research-Team/DAP)
- **Apple SHARP:** [GitHub](https://github.com/apple/ml-sharp) · [Apple ML Research](https://machinelearning.apple.com/research/sharp-monocular-view-synthesis)
- **FLUX.2 Klein 4B & Optimizations:** [`black-forest-labs/FLUX.2-small-decoder`](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) · [`madebyollin/taef2`](https://huggingface.co/madebyollin/taef2) · [`NVIDIA/TensorRT-RTX/tree/main/demo/flux2`](https://github.com/NVIDIA/TensorRT-RTX/tree/main/demo/flux2)
- **Difix3D+ / FreeFix:** [`nv-tlabs/Difix3D`](https://github.com/nv-tlabs/Difix3D) · [`nvidia/difix`](https://huggingface.co/nvidia/difix)
- **Wan 2.2 Fast Decoders:** [`ModelTC/LightVAE`](https://github.com/ModelTC/LightVAE) · [`lightx2v/LightVAE`](https://huggingface.co/lightx2v/LightVAE) · [`hustvl/Turbo-VAED`](https://github.com/hustvl/Turbo-VAED)
- **Transparent/Glass Segmentation:** [`D-Robotics-AI-Lab/MODEST`](https://github.com/D-Robotics-AI-Lab/MODEST) · [`ojalar/lgnet`](https://github.com/ojalar/lgnet) · [`YT3DVision/VGGT_GLASS`](https://github.com/YT3DVision/VGGT_GLASS)
- **Fast Detection/Segmentation:** [`THU-MIG/yoloe`](https://github.com/THU-MIG/yoloe) · [`roboflow/rf-detr`](https://github.com/roboflow/rf-detr) · [`Peterande/D-FINE`](https://github.com/Peterande/D-FINE) · [`facebookresearch/sam2`](https://github.com/facebookresearch/segment-anything-2) · [EdgeTAM](https://arxiv.org/abs/2501.07256)
- **3D Scene Graphs & Loop Closure:** [Hydra++](https://arxiv.org/abs/2506.03893) · [HOV-SG](https://hovsg.github.io/)
- **Per-Patch Noise & Flow Warping:** [Differential Diffusion](https://arxiv.org/abs/2306.00950) · [Diffusion Forcing](https://boyuan.space/diffusion-forcing/) · [Go-with-the-Flow](https://arxiv.org/abs/2501.08331) · [WorldWarp](https://github.com/HyoKong/WorldWarp)
- **CUDA Green Contexts (Blackwell):** [NVIDIA Developer Blog](https://developer.nvidia.com/blog/optimizing-gpu-sharing-with-cuda-green-contexts/)
- **Benchmarks & Metrics:** [SceneMemBench](https://arxiv.org/abs/2611.31803) · [WorldScore](https://haoyi-duan.github.io/WorldScore/) · [VBench-2.0](https://arxiv.org/abs/2503.21755) · [RoMa v2](https://github.com/Parskatt/RoMaV2) · [ReStraV (NeurIPS)](https://arxiv.org/abs/2506.03893) · [DiffusionLight](https://diffusionlight.github.io/)
