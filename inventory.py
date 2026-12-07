"""Find the Perfect Projector in the inventory."""

from logging import getLogger
from time import monotonic

import numpy as np

from vision import Match, decode_template, find


LOG = getLogger("starrail_farm.inventory")


# The gold artwork above the stack count; the blue Employee Projector has
# a similar shape, so retain the template's colors.
_PROJECTOR = decode_template(
    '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'
    'QwkNCvk/TERyhSRAzVQAAAAASUVORK5CYII='
)


def find_projector(frame: np.ndarray, *, previous: Match | None = None, local_only: bool = False) -> Match | None:
    started = monotonic()
    match = None
    if previous is not None:
        pad = round(4 * previous.scale)
        region = (previous.x - pad, previous.y - pad, previous.x + previous.w + pad, previous.y + previous.h + pad)
        match = find(frame, _PROJECTOR, region, scales=(previous.scale,), threshold=0.95)
    if match is None and not local_only:
        height, width = frame.shape[:2]
        region = (width * 2 // 3, height // 14, width, height * 2 // 3)
        match = find(frame, _PROJECTOR, region)
    LOG.debug("背包投影仪：%s，识别 %.0f ms", match.center if match else "未找到", (monotonic() - started) * 1000)
    return match


def projector_count_region(icon: Match) -> tuple[int, int, int, int]:
    """Return the quantity crop relative to the matched artwork."""
    x, y, scale = icon.x, icon.y, icon.scale
    # The badge is right-aligned inside the slot; keep the left bound clear of the
    # adjacent slot's quantity badge (<= -20 * scale) while covering up to 6 digits.
    return (
        x - round(17 * scale),
        y + round(35 * scale),
        x + round(50 * scale),
        y + round(56 * scale),
    )
