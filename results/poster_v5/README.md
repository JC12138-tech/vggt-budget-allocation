# Common-start research poster

Current poster, 36 × 27 inches, landscape. Generated from 108 fresh evaluation
settings plus 6 development checks. No model training was performed.

- [Print PDF](vggt_research_poster_v5.pdf)
- [Editable SVG](vggt_research_poster_v5.svg)
- [Preview](vggt_research_poster_v5.png)
- [Standalone gains chart](../common_start_v1/common_start_comparison.png)
- [Three-condition real geometry comparison](assets/common_start_geometry.png)

The poster has three sections: the common-start design, measured reconstruction
gains, and three explicitly unconfirmed mechanism hypotheses. The old time-cap
policy graph has been removed. Measured forward times appear only as a small
supplement below the main gains chart. Hardware details are excluded.

The two starting points are 4×336 and 8×336. Additional-image endpoints are
9×336 and 18×336; resolution endpoints retain the original images at 504.
The paired token increments are 2,880 and 5,760. Error reductions from the
respective shared baseline means are 13.1% vs 36.9% and 34.4% vs 58.0%.
Resolution has lower endpoint Chamfer in 5/6 and 6/6 scene means, respectively;
relief is the 4-image-start exception. Actual runtime is approximately 1.09/1.10 s
and 2.35/2.41 s for images/resolution; there is no claimed speedup.

The qualitative example was fixed before inference: office, seed 0, 8-image
starting point. All three conditions are newly rendered using the same
GT-defined camera, scale, bounds and 0–0.5 colour scale. Error colours show the
predicted-to-GT term for the first query, not full bidirectional Chamfer.
Each row now gives the configuration's absolute pooled-three-query Chamfer:
**0.2096** (8×336), **0.1631** (18×336), and **0.0575** (8×504), in GT units.
These are office seed-0 values, not six-scene means or relative reductions.
The central **58.0%** bar is the reduction of the six-scene mean from the 8×336
baseline (0.71052 → 0.29876), not a percentage calculated from these example values.
The paired RGB point clouds use the same predictions and alignment, with native
photograph colours. Error plots use GT-supported pixels; RGB uses the full query
grid. No generative image editing, mesh fabrication, smoothing or hole filling.

See [experiment protocol](../../docs/COMMON_START_PROTOCOL.md),
[complete results](../common_start_v1/README.md), [poster provenance](provenance.json),
[geometry provenance](assets/provenance.json) and [validation](validation.json).

The checked-in PDF, SVG and preview can be viewed without installing anything.
To rebuild the poster from the checked-in assets, install the project evaluation
dependencies plus `reportlab==4.4.9` and `pypdf==6.21.4` (versions used for this
document). The builder uses Arial on Windows or DejaVu Sans on Linux; a different
font environment can change PDF layout and hashes.

Regenerate geometry on CPU in the author's existing Linux environment (requires
the local saved predictions and source photographs):
`bash scripts/common_start_cpu.sh scripts/build_common_start_visuals.py`.
Build the document: `python scripts/build_research_poster_v5.py`.
Check it: `python scripts/check_common_start_poster.py`.
Final PDFs must also be rendered and visually inspected. Delivery copies are in
`output/pdf/`; previous poster versions remain archived.
