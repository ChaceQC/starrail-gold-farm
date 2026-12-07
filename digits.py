from __future__ import annotations

from base64 import b64decode
from collections.abc import Iterable

import cv2
import numpy as np

from vision import clamp_rect, decode_template, find


# The shop label stays visible when the shop opens and avoids the coin artwork.
_SHOP_LABEL = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAC4AAAAdCAIAAABaNcljAAAElUlEQVRIx+2Wa2xTZRjH157Tc9rTy9pdsraL20yZczhgayRzIwoq"
    "ToyLl6jxA6KgMHHeE0Ki8zMScTGoS/SDiSQYEqIgyBwsKHF2m8DGRtzWOuGDkqHFdeuV9vTq/+zFs7PTyzZkCTG+OWnOefpefu/z"
    "/J/nfRXeqUjezdGUeTdN+x/lP4KSSCRisdh1LJBKpZLJ5A1DufLXlffbd39z7OvFcgwPn/vo4w96e39cSGda9o0deL3eeCIus097"
    "p7u7u2pX2XV6/ZzxFG00GpVKYUuRSDgenzMwHA6PjPwcjUZralaoVCrRrlAoNBqOjJo1yuqKz+f95NMOj2dShhIMBaN8VKfTMQwj"
    "tRcWFm1/8eX8fCPevzp0cHR0RPovINzuPymaspitWF60g37TM5tNpoJcXmFZtr6+IRQM4j0Wj/X39yopquGuRkpJCYpJJvp/6mMZ"
    "tq7ODn/AotXpMISMnZycnJi4ZDZbRQtFUSaTCTPQNC1FgV36mRlFrdasW3ufuKfLlydGx0bKbimvrbXDcv780Inurtsqqx7a0Cxz"
    "D1Eoy6pfeL6lrKycWHieb3tnZ3l5Rcu2VmmAFqQV0rCe3+/DC8dpEZfvT5389cI4Pvv6HHyEB+6Ro4fwqVFrmpsfFTkyThUMBvx+"
    "/9T0FPEiaQyj0usNC0JxOHq83umCgkK8WyxWCNnnE8gMhnw8cBUedIDbRZQc7eLFC21tO6WW6urlb7y+A2GaHwVt5crabVu3IyN+"
    "6Dk1/ourpaUVgj9wYL/BYFj/wINqVr3/i31DQ4OyCClmmmwqxOupJ5+GXkSLltPK0icXCon04cNfOnp7mh9+hFjMFgvS5PdLvz27"
    "aUuGUpZKgkO2VyGOGo3NVpmurYWi8Hzk832fDQ6eraq63WotdTpHYSwuKq5ZvmJo+FwwGDQaTbKCBBcKKDQNdSOCMMKSTKY8Ux7U"
    "JBGxouLW6uo7FoEyIy7Gbr9zYOCM0zkmta9eXc9xXCQSkZ0MyDigQJ5nB86cPt3PsIIbVIwqEPB3negknkMSrL+/aXEoSMstm7ee"
    "/K57fNz16itvlpSUwOh2u1HIbbZlmA5akXkxEAhAyBynIUF5d9ce2ZxXr4bfentHlrMqp1dmizScwGmFBTguXZXXlgmHUanNZgtS"
    "/Zo2tbr0qbJxxIKK+VGw1/b23UT/iXgcn2JEpN1crrFQKISAZl0v69ktcFBsah6UZbbKxx97QnZYorSgVDhdY8RVM7j+48c71Wp1"
    "Y8MaMV7v7dmVftamc0QDClotFEg6FlCo9PJCiaQnm4Pa8Ui1uffDdkdfD/5lVEzDvY1EjJ3fHsMB1NS0QafTS9N7Xn+AA/4gHWkl"
    "kxf1KxjDnGE4R5h/jjRpQ0Ju3PgcDkug4MwrKiomClh7zzr8rmm8m3QrtZZGV9W1vvSabHiEj3R07EVxknLMKsnzh5CTCV5Oc30X"
    "NuJLBALv6bWO+BV9lAqljGP2FgcrfPMvUUTBIr4ZOYhfCQf0kfVCeUNoFpgvRKe57rYUmwcVLzWHqNPc1+wUVLxUNOAIZeXIeONf"
    "GprkDAeTK8H/BsUvAwwE9Af/AAAAAElFTkSuQmCC"
)

# (digit, width, height, bit-packed mask), sampled from the balance, nearby
# labels, and smaller outlined badges.
_GLYPH_DATA = (
    (0, 10, 20, "HwB/gHPA4cDgwMDAwMDAwMDAwMDAwMDAwMDAwMDA4MDhwHPAf4AfAA=="),
    (1, 6, 18, "PHz83JwcHBwcHBwcHBwcHBwc"),
    (2, 12, 21, "DwA/wH/gcPBgcABwAHAAcADgAeABwAOABwAPAB4AHAA4AHAA//D/8H/w"),
    (3, 13, 22, "D8A/4H/wePBweAB4AHgAeADwA+AH4AfwAPAAeAA4ADgAOPA48Hh/8D/gH8A="),
    (4, 13, 20, "A4ADAAcABgAOAA4AHAAcADgAOOAw4HDgYODg4P/w//D/8ADgAOAAwA=="),
    (5, 12, 21, "/+D/4P/g4ADgAOAA4ADvgP/A/+Dw4ADwAHAAcABwAHDg4PHgf8A/gAQA"),
    (5, 9, 16, "fwD/AMAAwADAAMAA/gDnAEMAAYABgAGAAQBjAH4AGAA="),
    (5, 9, 15, "/4D/AMAAwADAAP4A/wDjgAOAAYABgAOA44B/AD4A"),
    (6, 12, 20, "A4ADAAcABgAOABwAHAA4AD+Af8B/4PDw4HDgcOBw4HDw4HngP8AfgA=="),
    (6, 12, 19, "A4ADAAcABgAOABwAHAA4AD+Af8Bw4GBg4HDgcGBwcOB54D/ADwA="),
    (6, 8, 14, "DAwYMDBgfv7Dw8PDfjw="),
    (7, 10, 18, "/8D/wOHA4cDhgAOAA4AHAAcABgAOAA4ADAAcABwAGAA4ADAA"),
    (8, 9, 15, "HAB+AGMAwwDDAOMAfgB+AOMAw4DBgMOA4wB+ABwA"),
    (8, 10, 17, "DgA/AHOAYcBhwGHAccA/gD8Ac4DhwODA4MDhwHPAP4AeAA=="),
    (9, 14, 22, "D8A/8H/weHjwPPA88DzwPPA8eHh/+D/wD/AA4AHgAcADwAOABwAPAA4ADgA="),
    (0, 10, 17, "HgA/gHOA4cDhwOHA4cDhwOHA4cDhwOHA4cDhwHOAP4AeAA=="),
    (0, 9, 15, "HAA/AGMAYYDBgMGAwYDBgMGAwYDBgGGAYwA/ABwA"),
    (1, 5, 13, "OPjYGBgYGBgYGBgYGA=="),
    (2, 8, 13, "fubDAwYODBgwYOD+/g=="),
    (3, 8, 15, "OP7GAwMGHB4GAwODxv44"),
    (4, 9, 13, "DAAMABgAGAAwADAAYgBiAMIA/wD/gAMAAgA="),
    (7, 8, 13, "/8fDBgYMDAgYGDAwIA=="),
    (9, 9, 14, "HAB/AGOAwYDBgOGAc4A/AAcABgAMAAwAGAAYAA=="),
)


def _resize_glyph(mask: np.ndarray) -> np.ndarray:
    return cv2.resize(mask.astype(np.float32), (12, 20))


_GLYPHS = tuple(
    (digit, width / height, _resize_glyph(np.unpackbits(
        np.frombuffer(b64decode(bits), np.uint8).reshape(height, -1),
        axis=1, count=width,
    )))
    for digit, width, height, bits in _GLYPH_DATA
)


def _read_number(mask: np.ndarray, *, badge: bool = False) -> int | None:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    height, width = mask.shape
    glyphs = sorted(
        (x, y, w, h, index)
        for index, (x, y, w, h, area) in enumerate(stats[1:], 1)
        if height * 0.43 <= h <= height * 0.86 and 2 <= w <= h * 0.86
        and 0 < x < x + w < width and 0 < y < y + h < height
        and area >= w * h * 0.22
    )
    if not glyphs:
        return None

    # The white badge shares its crop with the item. Start at the rightmost
    # numeral and follow only glyphs on its baseline with digit-sized gaps.
    if badge:
        x, y, w, h, _ = glyphs[-1]
        if width - (x + w) > height * 0.40 or y + h < height * 0.69:
            return None

    first = len(glyphs) - 1
    while first:
        x, y, _, h, _ = glyphs[first]
        px, py, pw, ph, _ = glyphs[first - 1]
        if x - px - pw > height * 0.30 or abs(y + h - py - ph) > height * 0.14:
            break
        first -= 1
    if first and not badge:
        return None

    return _match_number(labels[y:y + h, x:x + w] == index for x, y, w, h, index in glyphs[first:])


def _match_number(glyphs: Iterable[np.ndarray], *, gold: bool = False) -> int | None:
    number = 0
    for glyph in glyphs:
        h, w = glyph.shape
        raster = _resize_glyph(glyph)
        scores = []
        for digit, aspect, sample in _GLYPHS:
            delta = raster - sample
            pixel_error = np.abs(delta).mean() + 0.30 * abs(w / h - aspect)
            score = pixel_error
            if gold:
                score += 0.25 * (np.abs(delta.mean(axis=0)).mean() + np.abs(delta.mean(axis=1)).mean())
            scores.append((score, digit, pixel_error))
        score, digit, pixel_error = min(scores)
        next_score = min(other_score for other_score, other, _ in scores if other != digit)
        # The stroke profile separates similar digits; the pixel error still gates the fit.
        if pixel_error > 0.26 or next_score - score < 0.06:
            return None
        number = number * 10 + digit
    return number


def read_gold(frame: np.ndarray) -> int | None:
    """Read the balance from the number above the shop label."""
    height, width = frame.shape[:2]
    region = (width * 79 // 100, height * 86 // 100, width * 89 // 100, height * 95 // 100)
    label = find(frame, _SHOP_LABEL, region)
    if label is None:
        label = find(frame, _SHOP_LABEL, (width // 2, height * 2 // 3, width, height))
    if label is None:
        return None

    # Cover the centered number up to the shop panel's right edge, using
    # offsets measured in template pixels. The colored coin is excluded by saturation filtering.
    scale = label.scale
    left, top, right, bottom = clamp_rect(
        frame,
        (
            label.x + round(14 * scale),
            label.y + round(-60 * scale),
            label.x + round(77 * scale),
            label.y + round(-16 * scale),
        ),
    )
    crop = frame[top:bottom, left:right]
    if not crop.size:
        return None
    crop_height, crop_width = crop.shape[:2]
    peak = crop.max(axis=2)
    ink = (peak < 115) & (peak - crop.min(axis=2) <= 18)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    min_component_area = max(1, 2 * scale ** 2)  # Filter specks from the coin edge.
    ink &= stats[labels, cv2.CC_STAT_AREA] > min_component_area
    line_edges = np.flatnonzero(np.diff(ink.any(axis=1), prepend=False, append=False))
    if not line_edges.size:
        return None

    # The balance can wrap. Split lines before separating digits at native pixel boundaries.
    glyphs = []
    for line_top, line_bottom in zip(line_edges[::2], line_edges[1::2]):
        if line_top == 0 or line_bottom == crop_height:
            return None
        line = ink[line_top:line_bottom]
        edges = np.flatnonzero(np.diff(line.any(axis=0), prepend=False, append=False))
        boxes = []
        for left, right in zip(edges[::2], edges[1::2]):
            rows = np.flatnonzero(line[:, left:right].any(axis=1))
            boxes.append((left, right, rows[0], rows[-1] + 1))

        line_height = max(bottom - top for _, _, top, bottom in boxes)
        baseline = max(bottom for _, _, _, bottom in boxes)
        if line_height < 7 * scale:
            return None
        previous_end = boxes[0][0]
        for left, right, top, bottom in boxes:
            h = bottom - top
            if (
                h < line_height * 0.72 or not 2 <= right - left <= h * 0.9
                or not (0 < left and right < crop_width)
                or baseline - bottom > line_height * 0.22
                or left - previous_end > line_height * 0.50
            ):
                return None
            previous_end = right
            glyphs.append(line[top:bottom, left:right])
    return _match_number(glyphs, gold=True)


def read_quantity(frame: np.ndarray, region: tuple[int, int, int, int]) -> int | None:
    """Read a white number inside an item badge crop, or return None."""
    left, top, right, bottom = clamp_rect(frame, region)
    crop = frame[top:bottom, left:right]
    if not crop.size or crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    height, width = crop.shape[:2]
    target_w = max(4, round(width * 21 / height))
    return _read_number(cv2.resize(crop, (target_w, 21)).min(axis=2) > 170, badge=True)


def read_offer_price(crop: np.ndarray) -> int | None:
    """Read the white price numerals at the right end of a card's nameplate."""
    return _read_number(crop.min(axis=2) > 155)
