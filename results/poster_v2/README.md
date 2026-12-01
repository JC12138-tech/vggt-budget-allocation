# Research poster v2

**Archived; do not use for the next presentation.** The user withdrew the old
detail/resize mechanism experiment from the poster on 2026-12-01. Poster work is
paused; the subsequent additional-image diagnostic is also excluded. See
[current hypotheses and evidence limits](../../docs/BUDGET_MECHANISM_HYPOTHESES_ZH.md).

**More Images or Higher Resolution?**  
Compute allocation and the role of image detail in frozen VGGT

- [Print PDF](vggt_research_poster_v2.pdf): **36 x 27 inches**, landscape, one page. Print at actual size; no shrink-to-fit is needed for the course's 36-inch maximum dimension.
- [Editable SVG](vggt_research_poster_v2.svg): native text, diagrams and data marks; Arial font. Open in an SVG-capable vector editor.
- [PNG preview](vggt_research_poster_v2.png).
- [Build source](../../scripts/build_research_poster_v2.py), [provenance](provenance.json), [validation](validation.json).
- [Chinese issue log and layout sources](../../docs/POSTER_V2_REVIEW_ZH.md).

The poster follows four questions: what should the inference budget buy, how were inputs controlled, what did the budget comparisons show, and how can source-detail effects be separated from input-size sensitivity? The main figures are the full six-budget comparison, the equal-image-token comparison, and the three-condition source-detail intervention.

The previous [v1 poster](../poster_v1/README.md) is retained as an archive. Use v2 for the current course poster: it removes computer specifications and reproduction-audit details from the visible poster, restores the time-budget results, and uses the corrected image-count terminology. The v1 PDF is larger than the course's stated size limit.

## Evidence and limits

- Budget curves: `results/chamfer_v1/policy_summary.csv`, expanded grid, image-count versus resolution priority. Each policy maximizes its named variable, then the other, among configurations feasible under the same measured median-forward-time limit. Neither is an optimized learned allocator. The lowest-budget ranking is timing-sensitive.
- Detail intervention: `results/mechanism_v1/condition_summary.csv` and `scene_means.csv`. Native detail at fixed 504 input reduces six-scene mean Chamfer by 37.1%, with all six scene means improving. Pure upsampling from 336 detail to 504 gives +0.3% mean error compared with 336 input. These are separate contrasts.
- Equal image tokens: 9 images at 336 versus 4 at 504; 5,184 patch tokens each. The latter reduces mean Chamfer by 27.4%, wins in five of six scenes, and takes 3.3% longer. This does not establish equal compute. Relief favors more images.
- Stage interventions retain low source detail. The table reports relative mean Chamfer changes versus 4 images at 336; negative is better. Encoder/fusion/decoder sampling and interpolation interventions do not isolate a unique internal cause.
- Evaluation: predicted depth and cameras produce query point clouds, aligned with one pooled positive-scale Sim(3). The score is the mean of unsquared bidirectional nearest-point distances on a fixed visible target, not full-scene surface completeness. Average subset seeds within each scene, then weight scenes equally. The mechanism study is post hoc on previously examined scenes.

The real office illustration reuses the saved four-image native-504 point cloud and RGB image from v1, with the [original rendering provenance](../poster_v1/provenance.json). It is illustrative, unmeshed, and not a quantitative proof by itself. ETH3D imagery and derived assets retain [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) attribution.

Scientific context and additional primary literature are documented in the [mechanism rationale](../../docs/MECHANISM_RATIONALE_ZH.md) and [frozen protocol](../../docs/MECHANISM_PROTOCOL.md). Layout references are documented separately from scientific evidence; no example poster graphics or institutional logos were copied.

No experiments were rerun. [Next-step research](../../docs/NEXT_MECHANISM_STEP_ZH.md) remains a separate, unexecuted proposal and is not on the poster. This version is a team-review draft, not a merge to main.
