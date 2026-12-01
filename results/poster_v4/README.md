# Results-first research poster

**Archived after the user-approved common-start redesign.** Use the
[v5 poster](../poster_v5/README.md). The time-cap policy graph below is preserved
as a historical result and is not the new same-baseline, equal-token comparison.

`configuration_detail_inventory.json` is an abandoned exploratory inventory,
not a final result table. Its unique-record candidate means must not be substituted
for the original three-seed-slot aggregation used in the published experiments.

2026-12-01. Current draft for review, superseding withdrawn v2/v3 posters.

- [Print PDF](vggt_research_poster_v4.pdf): one page, **36 × 27 inches**, landscape.
- [Editable SVG](vggt_research_poster_v4.svg).
- [Preview](vggt_research_poster_v4.png).

The poster leads with the conclusion: **higher resolution yields lower 3D error
under the same budget**, explicitly scoped to the tested allocation policies.
The prominent 54.3% banner was removed at the user's request; the measured values
remain in the original data. The Result panel uses **one grouped bar chart**
at **1, 2, 4 and 8 seconds**, with two bars at every cap: image-count priority
and resolution priority. All eight bars use the same zero-baseline Chamfer axis
and lower-is-better labels. For example, the 4-second means are **0.869** and
**0.397**. These are measured budget selections; no 6-second result is interpolated.
All six original budgets remain in the source results and provenance.
The office example uses the same 4-second cap. Its point clouds are now coloured
by **predicted-to-GT nearest-neighbour distance**, using one fixed 0-0.5 GT-unit
colour scale (blue = lower, red = higher). Values above 0.5 saturate only in colour;
scores are not clipped. The plotted geometry, camera, display scale and bounds
are handled identically for both policies. Colours show the predicted-to-GT term
for the first query, not the full bidirectional Chamfer or the six-scene average.
Metric recomputation matches both stored scores exactly within tolerance; see
[error visual provenance](assets/error_provenance.json) and
[standalone comparison](assets/error_comparison.png).

Each error view now has a **matching RGB reconstruction immediately to its right**.
Both use the same saved prediction, pooled alignment, camera, scale and display
bounds. RGB uses the complete first-query sampling grid to illustrate the actual
reconstructed structure; error colours retain only the frozen GT-supported samples.
The RGB geometry at those GT-supported pixels is checked to match the error-cloud
geometry numerically. Colours come from the native photograph; no generative image
editing, mesh fabrication or hole filling is used. See the
[paired error/RGB figure](assets/error_rgb_comparison.png).

Quantitative results and the error-coloured point-cloud illustration are one **Results**
section. The separately numbered 3D example and its redundant error bar chart
were removed. The poster has three sections: question/experiment, results,
and open hypotheses.
All six scene means favor resolution priority at 4 seconds. The scope is common
visible geometry, not whole-scene completeness. A common budget cap does not imply
identical measured runtime. Resolution priority has lower mean error at all four
displayed caps, but not in every individual scene at every cap (2 seconds has a
counterexample); the full 0.5-second ranking is timing-sensitive.

Only three brief, explicitly unconfirmed explanations appear at the end:
VGGT-specific behavior, geometric precision limits, and correlated observations.
The poster states that mechanism experiments have been conducted but the cause
has not yet been established. It contains no retired mechanism figures or
hardware specifications. Mechanism analysis is reserved for further development
in the [final report](../../docs/FINAL_REPORT_PLAN_ZH.md).

All numbers and displayed predictions come from existing artifacts;
**no new inference or training was run**. To regenerate error visuals, run
`bash scripts/run_poster_error_visuals.sh` in the existing Linux environment;
then rebuild the poster with `python scripts/build_research_poster_v4.py`.
Sources and hashes are recorded
in [provenance.json](provenance.json); display crops affect only illustrations,
not the metric. Delivery copies are in `output/pdf/`.
