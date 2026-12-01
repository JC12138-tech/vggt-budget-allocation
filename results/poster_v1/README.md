# Research poster, version 1

**More Views or More Pixels?**
Disentangling Visual Detail and Token-Grid Sensitivity in VGGT

- [Print-ready PDF](vggt_detail_poster_v1.pdf): one page, 48 x 36 inches, landscape, English.
- [Editable SVG](vggt_detail_poster_v1.svg): native text, chart marks and method diagram, with embedded real images. Uses Arial; edit in an SVG-capable vector editor.
- [PNG preview](vggt_detail_poster_v1.png).
- [Source](../../scripts/build_research_poster.py): ReportLab PDF and matching SVG generated from audited CSV measurements.
- [Evidence and limits](../../docs/MECHANISM_RESULTS_ZH.md).

The poster focuses on the fixed-504 detail control, the image-token-matched
comparison, internal stage interventions and the relief counterexample. It keeps
actual timing, previously examined scene scope and common-query geometry limits
visible. It contains no future-work section.

The office illustration is a new CPU rendering of the saved mechanism run
`native_HH`, seed 0, four views at 504. It is an unmeshed predicted colored point
cloud with no GT alignment or geometric cleanup. Source prediction hash and
display parameters are in [provenance](provenance.json). This qualitative example
does not independently establish reconstruction accuracy.
ETH3D imagery and derived image assets retain the dataset's
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) attribution;
the source dataset is acknowledged in the poster footer.

48 x 36 inches is a draft layout choice: the local course project slides did not
specify a print size. Confirm the printer's required paper size before printing;
the SVG and source can be re-laid out if needed. Scaling to a smaller sheet also
reduces text size.

The proposed next study is separate: [query/context detail allocation](../../docs/NEXT_MECHANISM_STEP_ZH.md).
It has not been run and is not part of this poster.

The poster is a draft for team review. The existing experiment branch and draft
PR remain the shared working location; no merge to main is implied.
