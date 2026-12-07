from __future__ import annotations

from base64 import b64decode
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from threading import Lock

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class Match:
    x: int
    y: int
    w: int
    h: int
    score: float
    scale: float

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


_CACHE_LOCK = Lock()
# Cache the proven UI scale per (template_id, frame_width, frame_height), storing
# the template object reference to prevent id() reuse collisions on transient arrays.
_SCALE_CACHE: OrderedDict[tuple[int, int, int], tuple[np.ndarray, float]] = OrderedDict()
# Viewport-wide proven UI scale per (frame_width, frame_height) for fast rejection of absent elements.
_VIEWPORT_SCALE: OrderedDict[tuple[int, int], float] = OrderedDict()
# Cache resized template rasters per (template_id, target_w, target_h).
_RESIZED_CACHE: OrderedDict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()
_MAX_SCALE_CACHE = 128
_MAX_RESIZED_CACHE = 256


def clear_scale_cache() -> None:
    with _CACHE_LOCK:
        _SCALE_CACHE.clear()
        _VIEWPORT_SCALE.clear()
        _RESIZED_CACHE.clear()


def clamp_rect(frame: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Clamp (left, top, right, bottom) safely within frame bounds."""
    height, width = frame.shape[:2]
    left, top, right, bottom = rect
    left = max(0, min(width, left))
    top = max(0, min(height, top))
    right = max(left, min(width, right))
    bottom = max(top, min(height, bottom))
    return left, top, right, bottom


def decode_template(encoded_base64: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(b64decode(encoded_base64), np.uint8), cv2.IMREAD_COLOR)


def _resized_template(template: np.ndarray, w: int, h: int, scale: float) -> np.ndarray:
    template_height, template_width = template.shape[:2]
    if (w, h) == (template_width, template_height):
        return template
    key = (id(template), w, h)
    with _CACHE_LOCK:
        cached = _RESIZED_CACHE.get(key)
        if cached is not None and cached[0] is template:
            _RESIZED_CACHE.move_to_end(key)
            return cached[1]
    sample = cv2.resize(
        template, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    with _CACHE_LOCK:
        _RESIZED_CACHE[key] = (template, sample)
        if len(_RESIZED_CACHE) > _MAX_RESIZED_CACHE:
            _RESIZED_CACHE.popitem(last=False)
    return sample


def _eval_scale(
    area: np.ndarray,
    template: np.ndarray,
    left: int,
    top: int,
    scale: float,
) -> tuple[float, Match | None]:
    template_height, template_width = template.shape[:2]
    w, h = round(scale * template_width), round(scale * template_height)
    if not (3 <= w <= area.shape[1] and 3 <= h <= area.shape[0]):
        return -1.0, None
    sample = _resized_template(template, w, h, scale)
    scores = cv2.matchTemplate(area, sample, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    return float(score), Match(left + x, top + y, w, h, float(score), scale)


def find(
    frame: np.ndarray,
    template: np.ndarray,
    region: tuple[int, int, int, int] | None = None,
    *,
    scales: Iterable[float] | None = None,
    threshold: float = 0.8,
    cache_scale: bool = True,
) -> Match | None:
    height, width = frame.shape[:2]
    left, top, right, bottom = clamp_rect(frame, region or (0, 0, width, height))
    area = frame[top:bottom, left:right]
    if area.size == 0:
        return None

    scale_key = (id(template), width, height)
    vp_key = (width, height)
    if scales is None and cache_scale:
        with _CACHE_LOCK:
            cached = _SCALE_CACHE.get(scale_key)
            vp_scale = _VIEWPORT_SCALE.get(vp_key)
        if cached is not None and cached[0] is template:
            cached_scale = cached[1]
            score, cand = _eval_scale(area, template, left, top, cached_scale)
            if cand is not None and score >= threshold:
                return cand
            # If the template's own proven scale isn't even close to matching, the UI element is genuinely
            # absent on this fixed-resolution frame — avoid wasting 8 redundant multi-scale searches.
            if score < threshold - 0.15:
                return None
        elif vp_scale is not None:
            score, cand = _eval_scale(area, template, left, top, vp_scale)
            if cand is not None and score >= threshold:
                with _CACHE_LOCK:
                    _SCALE_CACHE[scale_key] = (template, vp_scale)
                    _SCALE_CACHE.move_to_end(scale_key)
                return cand
            # Do not prune multi-scale search on an unproven cross-template viewport scale:
            # text/badge templates can scale slightly differently (e.g. 0.975x) or vary on non-16:9 screens.

    if scales is None:
        # The viewport size suggests the template scale. The match supplies the position.
        base = min(width / 1600, height / 900)
        scale_list = tuple(base * factor for factor in (1, 0.95, 1.05, 0.89, 1.11, 0.82, 1.18, 0.75, 1.25))
    else:
        scale_list = tuple(scales)

    best: Match | None = None
    for scale in scale_list:
        score, cand = _eval_scale(area, template, left, top, scale)
        if cand is not None and score >= threshold and (best is None or score > best.score):
            best = cand
            if score >= 0.97:
                break

    if best is not None and scales is None and cache_scale:
        with _CACHE_LOCK:
            _SCALE_CACHE[scale_key] = (template, best.scale)
            _SCALE_CACHE.move_to_end(scale_key)
            if len(_SCALE_CACHE) > _MAX_SCALE_CACHE:
                _SCALE_CACHE.popitem(last=False)
            if best.score >= 0.88:
                _VIEWPORT_SCALE[vp_key] = best.scale
                _VIEWPORT_SCALE.move_to_end(vp_key)
                if len(_VIEWPORT_SCALE) > 16:
                    _VIEWPORT_SCALE.popitem(last=False)
    return best
