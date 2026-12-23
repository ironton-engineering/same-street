# Techniques for building Same Street

22 December 2026

This study reviews **66 distinct online sources**. The source register gives one application to Same Street for every entry. This report expands the [rendering architecture](RESEARCH_ARCHITECTURE.md). Paper results and proposed local tests are identified separately. No local GPU results were collected for this study.

## 1. Start with measured projection error

A visible sample can still be too stretched to preserve a sign or a palm frond. PanoTrek measures local deformation with the Jacobian of the target-to-source projection. It also accounts for depth edges and missing nearby support. The same method can work on perspective guides. The project already computes visibility and projected sharpness. Use those as the first comparison before adding Jacobians to the normal render path. [PanoTrek, Sections 3.2 and A.1](https://arxiv.org/html/2611.39370) · [Current memory renderer](neural/memory.py)

For a source depth `z` at pixel `p`, use `X = R_s (z K_s^-1 p) + C_s` in world coordinates. At the target use `x = R_t^T (X - C_t)` and project with `K_t`. Here `z` is camera-axis depth, `p` has a final coordinate of one, and both rotations map camera coordinates to world coordinates. First test this convention with a plane and two known camera poses. For a lateral move with parallel cameras, disparity is `f B / z`. Its first-order error magnitude is approximately `f B |delta_z| / z²`. At a focal length of 800 pixels and a 1 m move, a 0.1 m depth error at 2 m moves the guide by about 20 pixels. At 10 m the same absolute error moves it by about 0.8 pixels. This is why one shared depth tolerance is a poor proxy for visible error.

Use the target view's nearest valid depth to resolve occlusion. Compare the two best sources only if they support the same surface. Where their projected depths disagree, prefer a consistent front surface if there is evidence for it. Otherwise reduce confidence. Do not average a disputed foreground and background. Keep `valid`, `detail_quality`, and `source_id` available before hole fill. Test view-selection changes separately with the same RGB decoder. [Layered Depth Images](https://www.microsoft.com/en-us/research/publication/layered-depth-images/) · [Free View Synthesis](https://arxiv.org/abs/2008.05511) · [Stable View Synthesis](https://arxiv.org/abs/2011.07233)

## 2. Keep two types of memory and allow no match

Use recent video history for motion continuity. Use independent accepted photos with known poses for place recall. Query a short list by zone, shared visible area, and expected projected detail. A useful first pair is the highest-scoring recent view and the highest-scoring older view that adds coverage. Permit both to contribute zero when the geometry, state, or coverage checks fail. Require a sufficient score change to switch sources across adjacent frames. Reset that preference at a visibility or world-state change. [Context as Memory](https://arxiv.org/abs/2506.03141) · [PersistentMem](https://arxiv.org/html/2612.16990)

Nostos gives evidence for a reject path. In the authors' ablation, forcing a match improved static first-person PSNR from 13.66 to 14.39 dB, but reduced their dynamic subject consistency from 0.878 to 0.852. This supports separate static and actor tests. Start with deterministic gates from known world state. A small learned memory reader with a zero-evidence option is an escalation if those gates are insufficient. A recurrent memory can help temporal continuity, but a reset test is required to show whether accepted photographs supply place recall on their own. [Nostos, Table 4](https://arxiv.org/html/2612.04759) · [Beyond-the-Window](https://arxiv.org/abs/2612.25314)

If guide rendering and encoding dominate, test a cheaper branch at latent resolution. Project cached source features as an additional input. Keep a pixel-space reference for detailed surfaces. Latent Spatial Memory demonstrates the architecture. The Nostos ablation found that pooling source views before alignment worsened detail and motion measures. Compare the two stages on fixed poses before putting latent projection in the normal path. [Latent Spatial Memory](https://microsoft.github.io/LatentSpatialMemory/) · [Nostos, Table 4](https://arxiv.org/html/2612.04759)

## 3. Separate edit strength, guide strength, and time

For a patch with sound coarse structure but stretched texture, keep a weak structure guide and allow strong redraw. For an uncovered patch, pass no source detail. For a high-confidence static patch, begin close to the stored image. The current renderer can vary the start noise by patch. Its guide cutoff is linked to a noise threshold. A useful change is to make visual-guide gain an independent input to the test. Compare a hard cutoff with scaled feature strength. Zero features and intermediate gains can be outside the training distribution. Validate both against the same held-out views. [SDEdit](https://arxiv.org/abs/2108.01073) · [Differential Diffusion](https://arxiv.org/abs/2306.00950) · [Current patch path](live/render.py)

Use the backbone's native time and latent conventions. In the existing flow-form start, `x_t = (1 - t) z_guide + t epsilon`. Raising `t` reduces the guide in the initial latent even if the visual conditioning stays strong. Video diffusion papers that learn mixed noise schedules do not validate arbitrary schedules on this frozen model. First compare uniform noise, graded noise with unchanged visual gain, then graded noise with independent guide gain. Keep the seed, pose, codec, and pass count fixed. Test a second denoising pass only after the single-pass comparison. [Flow Matching](https://arxiv.org/abs/2210.02747) · [Patch Forcing](https://arxiv.org/abs/2604.19141) · [Diffusion Forcing](https://arxiv.org/abs/2407.01392)

If the output flickers on well-aligned static patches, test warping noise only across verified correspondences. A bilinear mixture of independent unit-variance samples has variance equal to the sum of squared weights. Repeated resampling also correlates those samples, so the first-step variance formula cannot certify a long sequence. Log per-channel variance and check motion trails. Keep fresh noise at occlusions or scene changes. If a learned reader is needed, first use a zero-initialized residual branch with the backbone frozen. Train on our own or permitted posed sequences, with causal source selection and fresh samples of bad depth, stale state, and weak overlap. Evaluate held-out routes, and include generated history during training only if clean-history results fail during rollout. [Go-with-the-Flow](https://arxiv.org/abs/2501.08331) · [ControlNet](https://arxiv.org/abs/2302.05543) · [Self Forcing](https://arxiv.org/abs/2506.08009)

## 4. Keep response time independent from video generation

For rotation, test display reprojection using `K_now R_now^T R_frame K_frame^-1` as a forward warp. Compare it against the latest input on each refresh. Translation exposes hidden background and can shift dynamic bodies incorrectly. Test it only with a coverage mask and a depth agreement check. Log the current display pose separately from the pose of the completed diffusion frame. [Meta asynchronous timewarp engineering note](https://developers.meta.com/horizon/blog/asynchronous-timewarp-on-oculus-rift/)

Swerve reports that later steps in its tested few-step samplers make weaker changes to the chosen trajectory. It can replace a first-step prediction and reuse part of later refinement when input changes. That method is relevant only if the project retains multiple steps. In a single-pass chunk, compare dropping obsolete queued work with completing it. In both cases, commit only accepted rendered latents and record what the player saw. Guidance based on the camera also changes the current model's initial latent, so the paper's same-initial-noise result does not establish an exact rewrite of this renderer. [Swerve, Sections 3.2–3.4](https://arxiv.org/html/2611.40351)

Profile the existing decoder, guide encoder, attention, and painter together. LiveVAE is a useful causal-window design reference. Its authors report about 255 ms decode for 21 Wan 2.2 frames at 720p on an H100, with 36.24 dB PSNR. Their LightTAE comparison decodes in about 23 ms at 28.88 dB on the same test. Before any local codec swap, test identical native latents, a warm cache, and output across chunk boundaries. Check peak VRAM and p95 wall time when the painter is active. Select kernels and CUDA resource partitioning only when timing identifies the actual contention. [LiveVAE author benchmark](https://github.com/MeiGen-AI/LiveVAE#speed) · [LightVAE](https://arxiv.org/html/2610.14726) · [CUDA Green Contexts](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)

## 5. Run the smallest tests that distinguish the failure

| Experiment | Compare | Decision |
| --- | --- | --- |
| Projection | Fixed poses, current source choice vs. a second depth-tested source. Log coverage, edge alignment, and source switches without diffusion. | If the guide moves the same sign before diffusion, correct evidence selection and depth first. |
| Rendering | Use the same guide with uniform noise, graded noise, independent guide gain, and one original source photo in fixed context. Include a known-pose reference supplied only to a diagnostic arm. | If a good guide loses detail, test the codec and guidance before changing the geometry. |
| Memory | Return to the same place with a normal cache, with the video cache reset, and with persistent evidence disabled. Keep photo availability explicit. | A gain that survives a cache reset establishes a contribution from the photo archive. |
| Motion and state | Change a door, cross a zone, and move an actor across an older view. | Score stale pixels and collision independently. Confirm that rejecting one source does not remove valid nearby evidence. |
| Performance | Replay a quick turn and a translation with a painter active. Compare 4 and 8 output frames per chunk. | Record first frame affected by input, missed deadlines, native render time, and frame gaps. |

For recall, include exact-pose returns, nearby novel views, and an opposite approach. Report visible coverage with PSNR, LPIPS, or DISTS. Include time-gap-matched examples from a different place. Use the project's human tests for realism and hour-scale drift. Keep all target reference photos out of the archive for held-out comparisons. [SceneMemBench](https://arxiv.org/html/2611.31803) · [R2M-Bench](https://arxiv.org/html/2608.27328) · [WorldMemBench](https://arxiv.org/abs/2610.19063) · [Project goal](GOAL.md)

## Source register

Each numbered entry identifies a separate paper, project, or official reference page. The note records a technique or test for this project. A paper with a completed model can supply a useful procedure without supplying its weights or training data.

### Projection

1. Keep foreground and background evidence separate when a camera move exposes an occluded surface. [Layered Depth Images](https://www.microsoft.com/en-us/research/publication/layered-depth-images/)
2. Select image evidence by view direction. Use the projected result as a guide. [View-dependent projective texture mapping](https://www.cs.princeton.edu/courses/archive/spring01/cs598b/papers/debevec98.pdf#page=1)
3. Project source features before a learned synthesis stage. Keep source visibility explicit. [Free View Synthesis](https://arxiv.org/abs/2008.05511)
4. Use surface-aligned evidence to reduce texture changes when the viewpoint moves. [Stable View Synthesis](https://arxiv.org/abs/2011.07233)
5. Learn how to select and combine evidence from imperfect geometry. Compare against a single-source baseline. [Deep Blending](https://www-sop.inria.fr/reves/publis/2018/HPPFDB18/)
6. Aggregate source evidence along a target ray with visibility cues. Use a simpler depth test for the first prototype. [IBRNet](https://arxiv.org/abs/2102.13090)
7. Query source image features at projected positions. The selector can reuse this pattern without volume rendering. [pixelNeRF](https://arxiv.org/abs/2012.02190)
8. Resolve collisions in forward warping by giving projected samples a priority. Test depth ties at edges. [Softmax Splatting](https://arxiv.org/abs/2003.05534)
9. Separate coarse view construction from learned repair. Use an offline repair run to identify missing detail. [Difix3D+](https://research.nvidia.com/labs/toronto-ai/difix3d/)
10. Limit repair to uncertain pixels. Compute uncertainty before the guide fills gaps. [FreeFix](https://arxiv.org/abs/2601.20857)
11. Give a learned adapter target rays when global pose tokens give weak local camera control. [Free3D](https://physicalvision.github.io/research/~free3d)

### Memory

12. Retrieve frames by view overlap. Compare this with selection by time since capture. [Context as Memory](https://arxiv.org/abs/2506.03141)
13. Align history to the new view before conditioning. Include a zero-evidence option for moving or invalid regions. [Nostos](https://arxiv.org/html/2612.04759)
14. Keep observations independent and index them spatially. Avoid fusing disagreeing evidence into one texture. [PersistentMem](https://arxiv.org/html/2612.16990)
15. Test a latent-resolution query if producing and encoding RGB guides dominates runtime. [Latent Spatial Memory](https://microsoft.github.io/LatentSpatialMemory/)
16. A compact recurrent state can retain temporal context. An archive-only reset tests the independent value of posed memory. [Beyond-the-Window](https://arxiv.org/abs/2612.25314)
17. Keep spatial history distinct from the recent video context. Verify identity on a return after the cache window expires. [Video World Models with Long-term Spatial Memory](https://proceedings.neurips.cc/paper_files/paper/2025/hash/467655d26fcc207bca08915dc91964c6-Abstract-Conference.html)
18. Use coverage-aware conditioning when new views expose gaps. Cut guide geometry at depth discontinuities. [PanoTrek](https://arxiv.org/abs/2611.39370)
19. Train on self-generated context if an adapter tested on clean history fails during rollout. [Self Forcing](https://arxiv.org/abs/2506.08009)
20. Test a bounded attention cache with sink tokens. Track quality across the cache boundary. [LongLive](https://arxiv.org/abs/2509.22622)
21. Distinguish the attention sink's role from a recall mechanism. Replacing sink tokens needs its own test. [StreamingLLM](https://arxiv.org/abs/2309.17453)
22. Use long rollout training as a reference for temporal drift. An hour of output does not establish pose-matched recall. [LoL](https://arxiv.org/abs/2601.16914)

### Guidance

23. Add noise to a guide and denoise it. Starting noise controls the trade between retaining the guide and making new detail. [SDEdit](https://arxiv.org/abs/2108.01073)
24. Use different edit strengths across the frame. Separate that test from changes in guide features. [Differential Diffusion](https://arxiv.org/abs/2306.00950)
25. Use known regions during sampling. Treat repeated resampling as an offline comparison for hard boundaries. [RePaint](https://arxiv.org/abs/2201.09865)
26. Check seam behavior when preserved and edited regions meet. [Blended Diffusion](https://arxiv.org/abs/2111.14818)
27. Use a trainable conditioning branch with a zero-initialized connection. Reuse the existing visual branch before adding one. [ControlNet](https://arxiv.org/abs/2302.05543)
28. Adapt a frozen backbone with a small spatial feature network if the inputs need a learned mapping. [T2I-Adapter](https://arxiv.org/abs/2302.08453)
29. Model training matters when tokens see different noise levels. Measure artifacts before treating arbitrary schedules as supported. [Patch Forcing](https://arxiv.org/abs/2604.19141)
30. Train with a mix of clean history and noisy targets. This supports temporal schedules and does not prove patch-level support. [Diffusion Forcing](https://arxiv.org/abs/2407.01392)
31. Track the exact time variable and path used by the backbone. Calibrate noise in the native schedule. [Flow Matching](https://arxiv.org/abs/2210.02747)
32. Use training to achieve consistent few-step predictions. A shorter schedule by itself may lose quality. [Consistency Models](https://arxiv.org/abs/2303.01469)
33. Few-step distillation is a later option if extra refinement passes overload the current GPU budget. [DMD2](https://arxiv.org/abs/2405.14867)
34. Carry feature correspondence across frames where geometry supports it. Reset correspondence at disocclusions. [TokenFlow](https://diffusion-tokenflow.github.io/)
35. Make anchor frames agree and use them to guide in-between frames. Compare short segments before long routes. [Rerender A Video](https://arxiv.org/abs/2306.07954)
36. Warp noise along reliable motion. Use new noise where no previous surface is visible and check variance. [Go-with-the-Flow](https://arxiv.org/abs/2501.08331)
37. For multi-step rendering, test cancellation or reuse after a large input change. Later steps may retain the old trajectory. [Swerve, Don't Wait](https://arxiv.org/abs/2611.40351)

### Geometry

38. Reuse per-image geometry as a noisy guide. Keep scale and camera convention explicit. [MoGe](https://github.com/microsoft/MoGe)
39. Use known poses and intrinsics when testing multi-view refinement. A same-origin rotation supplies no triangulation baseline. [MapAnything](https://github.com/facebookresearch/map-anything)
40. Compare joint camera and depth inference as a diagnostic on posed photos. Keep its runtime outside the frame loop. [VGGT](https://arxiv.org/abs/2503.11651)
41. Keep occupancy and distance queries separate from image rendering. Bound uncertain integration. [Voxblox](https://arxiv.org/abs/1611.03631)
42. Group updates by submap so a loop closure can move recent evidence without integrating the same wall twice. [Voxgraph](https://arxiv.org/abs/2004.13177)
43. Correct accumulated pose drift and revisit affected map contributions after a verified closure. [BundleFusion](https://arxiv.org/abs/1604.01093)
44. Study dense map correction under loop closure. Keep image anchors fixed when the player revisits known places. [ElasticFusion](https://www.roboticsproceedings.org/rss11/p01.html)
45. Use a hierarchy for rooms, objects, and routes. Verify a place match before applying metric closure. [Hydra](https://arxiv.org/abs/2201.13360)
46. Use glass evidence to identify where transmitted depth is unreliable. Fit collision planes from surrounding structure. [VGGT-GLASS](https://arxiv.org/abs/2608.26752)
47. Match selected static anchors under viewpoint change. Reject weak geometric matches. [LightGlue](https://arxiv.org/abs/2306.13643)
48. Use dense matches when sparse features miss repeated or weakly textured surfaces. Check confidence and occlusion. [RoMa](https://arxiv.org/abs/2305.15404)
49. Use image features for candidate retrieval. Verify pose and geometry before merging views. [DINOv2](https://arxiv.org/abs/2304.07193)

### Runtime

50. Use the newest rotation to display a warped completed frame. Measure response separately from generation. [Asynchronous Time Warp](https://developers.meta.com/horizon/blog/asynchronous-timewarp-on-oculus-rift/)
51. Test SM partitioning under contention. Measure delays due to resources that remain shared. [CUDA Green Contexts](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)
52. Measure what priority changes do with long kernels and pending work. Keep queue depth observable. [CUDA streams](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html)
53. Reuse efficient attention backends. Profile memory traffic and actual sequence shapes before further changes. [FlashAttention-2](https://arxiv.org/abs/2307.08691)
54. Use the overlap of compute and memory as an engineering reference. Its Hopper results do not measure the RTX 5090. [FlashAttention-3](https://arxiv.org/abs/2407.08608)
55. Borrow bounded allocation and paging concepts if multiple active histories create memory pressure. [PagedAttention](https://arxiv.org/abs/2309.06180)
56. Test removal of expensive temporal blocks with matched latent inputs and quality checks. [LightVAE](https://arxiv.org/abs/2610.14726)
57. Test decoder-only transfer and efficient upsampling. Measure short chunks with the cache warm. [Turbo-VAED](https://arxiv.org/abs/2508.09136)
58. Use causal local windows as a codec option. Test latent conventions and chunk equality on the native runtime. [LiveVAE](https://github.com/MeiGen-AI/LiveVAE)

### Evaluation

59. Separate seen-view return, novel-view recovery, and rollout errors. Use identical start histories to isolate memory reads. [SceneMemBench](https://arxiv.org/abs/2611.31803)
60. Compare returns with gap-matched pairs from other places so generic similarity cannot look like recall. [R2M-Bench](https://arxiv.org/abs/2608.27328)
61. Score stable structure and evolving world state separately. Use multiple visits. [WorldMemBench](https://arxiv.org/abs/2610.19063)
62. Score camera and object control independently from image quality. [WorldScore](https://haoyi-duan.github.io/WorldScore/)
63. Measure appearance on aligned static overlap. Report coverage and pose error with it. [LPIPS](https://arxiv.org/abs/1801.03924)
64. Separate structural and texture similarity as a second score. Inspect the surfaces that moved. [DISTS](https://arxiv.org/abs/2004.07728)
65. Add a human-aligned appearance signal. Match it against human judgments for this project. [DreamSim](https://arxiv.org/abs/2306.09344)
66. Use separate checks for some motion and physical errors. Preserve the project's human realism test. [VBench-2.0](https://arxiv.org/abs/2503.21755)
