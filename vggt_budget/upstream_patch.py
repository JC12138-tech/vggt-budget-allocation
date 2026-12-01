"""Auditable, opt-in cache patch for the pinned RobustVGGT aggregator.

The same four-layer cache idea is used by official VGGT. Computation and
weights are unchanged; uncached concatenations are replaced with None.
"""
import hashlib
from pathlib import Path
import subprocess

UPSTREAM_COMMIT = "a1dd6310c9447ca6d25cf4efbd5c46fb625d8a58"
TARGET = "vggt/models/aggregator.py"
ANCHOR = "            for i in range(len(frame_intermediates)):\n"
INSERTION = (
    "                if (getattr(self, '_budget_head_taps', None) is not None\n"
    "                        and len(output_list) not in self._budget_head_taps):\n"
    "                    output_list.append(None)\n"
    "                    continue\n"
)


def prepare_upstream(upstream, apply=False):
    upstream = Path(upstream)
    commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError("Upstream revision is not the pinned implementation")
    # Windows checkout + WSL: normalize CRLF and executable bits for this read;
    # do not change repository settings or suppress actual content edits.
    changed = subprocess.check_output(["git", "-C", str(upstream), "-c", "core.autocrlf=true",
                                       "-c", "core.filemode=false", "diff", "HEAD", "--name-only"], text=True).splitlines()
    if set(changed) - {TARGET}:
        raise ValueError(f"Unexpected upstream changes: {changed}")
    original = subprocess.check_output(["git", "-C", str(upstream), "show", f"{UPSTREAM_COMMIT}:{TARGET}"], text=True)
    if original.count(ANCHOR) != 1:
        raise ValueError("Pinned aggregator cache insertion point changed")
    patched = original.replace(ANCHOR, ANCHOR+INSERTION)
    current = (upstream/TARGET).read_text()
    if current not in (original, patched):
        raise ValueError("Aggregator has unrecognized changes; refusing to overwrite")
    if apply and current == original:
        (upstream/TARGET).write_text(patched, newline="\n")
        current = patched
    return {"upstream_commit": commit, "aggregator_original_sha256": hashlib.sha256(original.encode()).hexdigest(),
            "aggregator_actual_sha256": hashlib.sha256(current.encode()).hexdigest(),
            "patch_id": "head_taps_v1" if current == patched else "unmodified"}


def configure_head_cache(model, enabled):
    if enabled:
        taps = set(model.depth_head.intermediate_layer_idx) | {model.aggregator.depth-1}
        model.aggregator._budget_head_taps = taps
        return sorted(taps)
    model.aggregator._budget_head_taps = None
    return "all"
