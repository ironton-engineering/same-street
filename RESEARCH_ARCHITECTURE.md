# Same Street rendering architecture

> See the [66-source study](RESEARCH_TECHNIQUES.md) for the evidence, implementation details, and experiment design.

22 December 2026

Build the persistent world around our own photo archive, pose queries, and rules for adding new views. Use the current video model and its reusable components to draw each displayed frame. Use approximate geometry to locate evidence and resolve visibility. The video model remains responsible for detail, including detail in areas where the guide is weak.

This is the active research brief. The [earlier review](RESEARCH_2026_VERIFIED_UPDATE.md) has background on publications and component measurements.

## 1. Keep world state, image memory, and video history separate

| Store | Contents | Lifetime |
| --- | --- | --- |
| World state | Camera pose, zone, collision, doors, lighting state, and dynamic actors | Persists independently of video |
| Image memory | Accepted RGB keyframes, intrinsics, camera-to-world pose, optional depth, validity, zone, and relevant world state | Persists across walks and renderer restarts |
| Video history | Recent rendered latents and any fixed context frames used by the video model | Bounded by the renderer window |

Reuse the [current keyframe store](neural/memory.py) and [world state bridge](world/live_bridge.py). Preserve the first accepted photo for an established viewpoint. Store new views with their own poses. Use the painter to propose permanent content when the player approaches uncovered space. Check static overlap, layout, and actor exclusion before adding it. Live video and hole filling can supply temporary pixels. Give those pixels no standing as persistent observations.

Publish accepted views at a chunk boundary from a single version of the archive. If a door changes state, use the existing state-aware visibility checks for that door and preserve adjacent evidence. Keep collision and walkable space on the world side. A plausible video frame alone gives no evidence that an opening is traversable. Separate observations and sparse queries are supported by the method in [PersistentMem](https://arxiv.org/html/2612.16990).

## 2. Generate two kinds of evidence for each camera pose

**Aligned guide.** Start with the existing view selection and projection in [Memory](neural/memory.py). Return a guide RGB image, valid coverage, projected sharpness, and visible source IDs. Where a second view covers the same surface, add a depth-agreement value. Use the nearest visible surface for each candidate and select the best valid source per patch. Where two views disagree across a depth edge, use one source or lower trust. Averaging them can duplicate edges. Make source selection stable across consecutive frames when two scores are close. Restrict source views by zone and relevant state before projection.

**Original detail reference.** Retain the unwarped source image for signs, shop fronts, and textures. First test the existing [fixed context insertion method](live/render.py) independently from the aligned guide. This path puts clean photo latents into the fixed part of the attention cache. The model does not get the photo's source pose through that path. A wrong-pose context image can move details or reintroduce obsolete content. Start with one close, state-compatible anchor and replace it only after the camera moves out of its coverage. Measure a reset and a context replacement separately.

The aligned guide answers where a feature belongs. A source photo can supply the texture lost during projection. Keep these inputs separate in the experiment. The relevant research methods are projected memory with a null candidate and independent RGB-D keyframes with sparse retrieval. [Nostos, Sections 3 and A.3](https://arxiv.org/html/2612.04759) · [PersistentMem](https://arxiv.org/html/2612.16990) · [Layered Depth Images](https://dash.harvard.edu/entities/publication/73120378-7e84-6bd4-e053-0100007fdf3b)

## 3. Use separate controls for how a patch starts and what it can see

The [current renderer](live/render.py) can encode a guide, set different starting noise levels by patch, and pass a separate visual feature map. Its current cutoff can suppress the visual features of high-noise patches. Use that as the first comparison.

- **Clear static evidence.** Use low starting noise and visual features from the aligned guide. Watch for blur from the decoder even at low noise. Keep the same renderer and decoder for each arm of the comparison.
- **Coarse or disputed evidence.** Increase starting noise. Try the soft guide for broad layout and reduce its influence around stretched edges. Lower guide influence independently from the starting noise. Otherwise it is hard to tell which change helped.
- **Unseen and dynamic areas.** Start with high noise. Use zero or weak static guidance in uncovered patches. Supply actor position and motion from the live state, including a separate mask and contact point. Never use a stored background feature as evidence that an actor should stay still.

Try the existing patch thresholds with one denoising pass first. Export a trust map and the actual noise and control maps after pooling. The controls use a 32-pixel patch and one latent per four subsequent frames. Preserve the special handling of the first frame. Check that a thin object or fast actor does not remove guidance for an entire broad area during pooling. A sign, palm trunk, or door edge needs separate review because a mean over many pixels hides its errors.

The [current redraw experiment](bench/exp25_redraw.py) already compares uniform noise, graded noise, guide suppression, and several pass counts. Its error against the guide reports how much the output changed. For quality, also compare with a held-out photo or a known original view. Its first-frame latent is handled specially. Exclude that first frame from comparisons that claim to test pure-noise starts.

Differential Diffusion supports spatial edit strength. Patch Forcing shows that training with mixed patch times affects the result. The current frozen video model already accepts a patch schedule in code. Its response on a long route still needs measurement. Test noise transport only if independent noise is the remaining source of flicker. Transfer it across valid static correspondences, and use fresh noise at disocclusions. [Differential Diffusion](https://arxiv.org/abs/2306.00950) · [Patch Forcing](https://compvis.github.io/patch-forcing/) · [Go-with-the-Flow](https://arxiv.org/abs/2501.08331)

## 4. Add a small memory reader only if the frozen paths fail

Use the failures to choose the smallest change.

| Observed failure | Change to evaluate |
| --- | --- |
| The guide is sharp at the correct pose, but the render changes location or loses signs | Add a small learned projection from local photo features into the existing conditioning path. Keep the backbone frozen. |
| A detail source keeps reappearing in the wrong position | Give the reader aligned candidate features and validity, relative viewing angle, and baseline-to-depth ratio. Include a candidate that contributes zero evidence. |
| A moving person returns in an old position | Gate on static evidence and current world state. Include stale actors and invalid doors as negative cases during training. |
| The guide itself has the wrong position or becomes torn | Improve view selection, the depth-edge checks, or the painter's reference coverage. A learned reader cannot recover evidence that the system did not collect. |

If needed, train on original or permitted posed photos and project-generated clips. Use only observations available before the target time. Corrupt conditioning inputs with small pose errors, blur, occlusion, and invalid regions. Keep the target photo out of the conditioning archive. Train the reader with the backbone frozen, at the same noise levels and chunk lengths used in testing. Compare aligned-only and aligned-plus-original references before extending the attention cache. The published projective reader and its early conditioning provide an implementation reference. Its training results do not establish that this smaller local design will succeed. [Nostos, Sections 3 and 4](https://arxiv.org/html/2612.04759)

## 5. Run one experiment that identifies the source of the error

Use one saved daytime street, fixed poses and seeds, and a set of original held-out views. Include an exact return, a 5 m move with one held-out nearby image, a look-away and return, a thin foreground object, and an actor crossing. Add a reverse approach with known covisible anchors when the short routes work. Ask [the evaluation code](eval/) to record each result by pose, region, and elapsed video time.

| Run | Inputs and purpose |
| --- | --- |
| A | Current aligned guide with fixed starting noise. Establish the baseline. |
| B | Same guide and compute, with patch trust. Measure the effect of noise alone. |
| C | Same patch trust, with independent reduction of visual guidance where evidence is poor. Measure whether hard guide features cause smears. |
| D | Same setup as C, with a close original photo in fixed context. Measure whether the extra detail helps or moves to the wrong location. |
| E | Exact-pose reference guide for a short diagnostic. Use the target photo only in this run. It estimates how much error remains when alignment is good. Exclude it from the held-out results. |

Hold the decoder, chunk length, guidance, and pass count fixed for A through E. Then compare one and two passes on the best variant. Report guide coverage and pose error, LPIPS on aligned visible static regions, sign legibility, edge stability, actor ghosts, and p95 chunk time. Include a reset between visits as an archive-only diagnostic. Use the same guide generation for ordinary continuity runs. Record p99 display delay and missed deadlines when testing the painter in parallel. At 24 fps, 4 displayed frames cover about 167 ms and 8 cover about 333 ms. Those intervals are throughput budgets. They do not give the user's actual response time.

Use [SceneMemBench](https://arxiv.org/html/2611.31803) for the distinction between exact and novel returns, and [R2M-Bench](https://arxiv.org/html/2608.27328) for gap-matched controls. Use the project's human judging for final R1 and R2.

## Work by component

- **Neural and bench.** Add diagnostics for the selected source and uncertainty, then run the paired guide tests. Test smaller painter jobs on known coverage before changing the depth model or adding a trained reader.
- **Live.** Keep guide strength and initial noise separate. Test original photos in fixed context as a separate input. Measure each renderer stage and record cache behavior during resets and context replacement.
- **World.** Supply pose, zone, door state, and actor masks at the same time stamp. Verify visibility invalidation and route closure with known anchors. Keep collision checks independent of video quality.
- **Evaluation.** Use exact-pose and novel-view tests with original references. Publish pose tolerances, valid coverage, and any seeded first frames along with scores.
