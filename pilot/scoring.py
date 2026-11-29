"""Algorithm 1 of arXiv:2512.04012, with an exact memory-saving reduction."""
import torch
import torch.nn.functional as F


def feature_scores(features: torch.Tensor, anchor: int = 0) -> torch.Tensor:
    """Mean of ALL patch-pair cosine similarities, not cosine of mean features.

    features: [views, patches, channels], global branch, no special tokens.
    E_uv[normalize(f_i[u]) dot normalize(f_j[v])] equals the dot product
    of the two means of normalized tokens. Do NOT renormalize those means.
    """
    if features.ndim != 3 or min(features.shape) == 0:
        raise ValueError("Expected nonempty [views, patches, channels]")
    if not 0 <= anchor < features.shape[0]:
        raise ValueError("Anchor index out of range")
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite features")
    pooled = F.normalize(features.float(), dim=-1).mean(dim=1)
    return pooled @ pooled[anchor]


def retained_indices(scores: torch.Tensor, threshold: float, anchor: int = 0):
    if scores.ndim != 1 or not torch.isfinite(scores).all():
        raise ValueError("Expected a finite score vector")
    if not 0 <= anchor < len(scores) or not -1 <= threshold <= 1:
        raise ValueError("Invalid anchor or threshold")
    mask = scores >= threshold
    mask[anchor] = True  # Eq. 4: retain anchor even if its score is low.
    return torch.nonzero(mask, as_tuple=False).flatten().tolist()
