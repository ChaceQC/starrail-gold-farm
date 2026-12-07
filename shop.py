"""Locate the rotating offers and refresh button in the 黑市主理人 shop."""

from __future__ import annotations

from dataclasses import replace
from enum import IntEnum

import cv2
import numpy as np

from digits import read_offer_price
from vision import Match, clamp_rect, decode_template, find


# Offsets for the rotating item names and full 3-card area, scaled by the title match at runtime.
_NAMES_FROM_TITLE = (-409, 245, 194, 300)
_CARDS_FROM_TITLE = (-415, 70, 200, 305)
_OFFER_CENTER_X = (-319, -109, 101)
_OFFER_CENTER_Y = 171
# At 1920×1080, these text crops match slightly below the title's layout scale.
_TEXT_SCALE_FACTOR = 0.975
_INK_MIN = (155, 155, 155)
_INK_MAX = (255, 255, 255)
_PREFIX_WIDTH = 37
PERFECT_PROJECTOR_PRICE = 9


class OfferReview(IntEnum):
    NONE = 0
    NEEDS_REVIEW = 1
    PRICE_OBSCURED = 2


def find_shop_title(frame: np.ndarray) -> Match | None:
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # In the usual layout the title begins just right of the horizontal midpoint.
    region = (15 * width // 32, height // 32, 19 * width // 32, height // 8)
    title = find(gray, _TITLE, region, threshold=0.84)
    if title is not None:
        return title
    return find(gray, _TITLE, (width // 4, 0, 3 * width // 4, height // 4), threshold=0.84)


def is_shop_title_visible(frame: np.ndarray, title: Match) -> bool:
    """Fast local check (~0.1 ms) that the cached shop title anchor is still on screen."""
    pad = 4
    left, top, right, bottom = clamp_rect(
        frame, (title.x - pad, title.y - pad, title.x + title.w + pad, title.y + title.h + pad)
    )
    if right - left < title.w or bottom - top < title.h:
        return False
    gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    return find(gray, _TITLE, scales=(title.scale,), threshold=0.80, cache_scale=False) is not None


def _relative_rect(anchor: Match, offsets: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y = anchor.center
    left, top, right, bottom = (round(offset * anchor.scale) for offset in offsets)
    return x + left, y + top, x + right, y + bottom


def refresh_flash_ratio(frame: np.ndarray, title: Match) -> float:
    """Measure the fraction of bright purple-pink refresh wash pixels in the 3 rotating cards."""
    left, top, right, bottom = clamp_rect(frame, _relative_rect(title, _CARDS_FROM_TITLE))
    cards = frame[top:bottom, left:right]
    if cards.size == 0:
        return 0.0
    b, g, r = cards[:, :, 0], cards[:, :, 1], cards[:, :, 2]
    flash = (b >= 195) & (r >= 175) & (b.astype(np.int16) - g.astype(np.int16) >= 10)
    return float(flash.mean())


def offers_fingerprint(frame: np.ndarray, title: Match) -> np.ndarray | None:
    """Return a compact grayscale thumbnail of the 3 rotating offer cards for change detection."""
    left, top, right, bottom = clamp_rect(frame, _relative_rect(title, _CARDS_FROM_TITLE))
    cards = frame[top:bottom, left:right]
    if cards.shape[0] < 16 or cards.shape[1] < 32:
        return None
    gray = cv2.cvtColor(cards, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (96, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def offers_diff(fp_a: np.ndarray | None, fp_b: np.ndarray | None) -> float:
    """Mean absolute pixel difference between two offer fingerprints."""
    if fp_a is None or fp_b is None or fp_a.shape != fp_b.shape:
        return float("inf")
    return float(np.abs(fp_a - fp_b).mean())


def find_offer(frame: np.ndarray, title: Match) -> tuple[int, int] | None:
    return inspect_offer(frame, title)[0]


def inspect_offer(frame: np.ndarray, title: Match) -> tuple[tuple[int, int] | None, OfferReview]:
    """Return a confirmed purchase point, or why the frame merits a second look."""
    review = OfferReview.NONE
    label = find(frame, _PROJECTOR_LABEL, _relative_rect(title, _NAMES_FROM_TITLE),
                 scales=(title.scale, title.scale * _TEXT_SCALE_FACTOR), threshold=0.84)
    if label is not None:
        # Match the lower part of the icon above the corresponding item label.
        icon = find(frame, _PROJECTOR_ICON, _relative_rect(replace(label, scale=title.scale), (-8, -124, 79, -79)),
                    scales=(title.scale,), threshold=0.82)
        if icon is not None:
            blue, _, red, _ = cv2.mean(frame[icon.y:icon.y + icon.h, icon.x:icon.x + icon.w])
            if red - blue > 35:
                price = _read_projector_price(frame, icon.center, title.scale)
                if price == PERFECT_PROJECTOR_PRICE:
                    return icon.center, OfferReview.NONE
                if price is None:
                    review = OfferReview.PRICE_OBSCURED
    offer, effect_review = _find_offer_under_effect(frame, title)
    return offer, OfferReview.NONE if offer is not None else max(review, effect_review)


def _find_offer_under_effect(frame: np.ndarray, title: Match) -> tuple[tuple[int, int] | None, OfferReview]:
    """Match the visible parts of the name and icon, ignoring the moving purple triangles."""
    left, top, right, bottom = clamp_rect(frame, _relative_rect(title, _NAMES_FROM_TITLE))
    names = frame[top:bottom, left:right]
    if names.size == 0:
        return None, OfferReview.NONE
    uncovered = _uncovered_pixels(names)
    ink = ((cv2.inRange(names, _INK_MIN, _INK_MAX) != 0) & uncovered).astype(np.float32)
    scale = title.scale
    suffix = cv2.resize(_PROJECTOR_SUFFIX, None, fx=scale, fy=scale)
    height, width = suffix.shape
    if height > names.shape[0] or width > names.shape[1]:
        return None, OfferReview.NONE
    # Score only the strokes that could actually appear outside the triangles.
    matched = cv2.matchTemplate(ink, suffix, cv2.TM_CCORR)
    expected = cv2.matchTemplate(uncovered.astype(np.float32), suffix, cv2.TM_CCORR)
    observed = cv2.matchTemplate(ink, np.ones_like(suffix), cv2.TM_CCORR)
    scores = matched / np.sqrt(np.maximum(expected * observed, 1))
    suffix_weight = suffix.sum()
    scores[(expected < suffix_weight * 0.35) | (matched < suffix_weight * 0.27)] = 0

    section = (right - left) // 3
    prefix_width = round(_PREFIX_WIDTH * scale)
    title_x, title_y = title.center
    icon_offset = round(33 * scale)
    review = OfferReview.NONE
    for index, offset_x in enumerate(_OFFER_CENTER_X):
        start = index * section + prefix_width
        end = min(scores.shape[1], (index + 1) * section - width + 1)
        if start >= end:
            continue
        _, score, _, (column, y) = cv2.minMaxLoc(scores[:, start:end])
        has_suffix = score >= 0.70
        perfect = employee = 0.0
        if has_suffix:
            x = start + column
            prefix_rect = np.s_[y:y + height, x - prefix_width:x]
            brightness = names[prefix_rect].min(axis=2).astype(np.float32)
            strokes = np.clip((brightness - 145) / 60, 0, 1) * uncovered[prefix_rect]
            strokes = cv2.resize(strokes, (_PREFIX_WIDTH, _PROJECTOR_LABEL.shape[0]))
            perfect = strokes[_PERFECT_ONLY_STROKES].mean()
            employee = strokes[_EMPLOYEE_ONLY_STROKES].mean()
            if employee > perfect + 0.035:
                continue
        perfect_prefix = perfect >= 0.055 and perfect - employee >= 0.02

        # Anchor the icon to the card so triangles cannot shift its crop by hiding the name.
        point = title_x + round(offset_x * scale), title_y + round(_OFFER_CENTER_Y * scale)
        icon_x, icon_y = point[0] - icon_offset, point[1] - icon_offset
        tint_h, tint_w = _ICON_TINT_MASK.shape
        ix1, iy1, ix2, iy2 = clamp_rect(
            frame, (icon_x, icon_y, icon_x + round(tint_w * scale), icon_y + round(tint_h * scale))
        )
        if ix2 - ix1 < 4 or iy2 - iy1 < 4:
            continue
        icon = cv2.resize(frame[iy1:iy2, ix1:ix2], (tint_w, tint_h))

        # The device can already be visible when the effect still hides the name.
        # Its shape and non-blue swatch may request a review, but cannot confirm the item alone.
        swatch = icon[7:29, 34:56]
        early_match = False
        if np.median(swatch[:, :, 2].astype(np.int16) - swatch[:, :, 0]) > -40:
            device = cv2.cvtColor(icon[41:66, 29:59], cv2.COLOR_BGR2GRAY)
            early_match = cv2.matchTemplate(device, _DEVICE_FIRST_FRAME, cv2.TM_CCOEFF_NORMED).max() >= 0.88
        if early_match:
            price = _read_projector_price(frame, point, scale)
            if price is None:
                review = OfferReview.PRICE_OBSCURED
                continue
            if price != PERFECT_PROJECTOR_PRICE:
                continue
            if perfect_prefix:
                return point, OfferReview.NONE
            review = max(review, OfferReview.NEEDS_REVIEW)
        if not has_suffix:
            continue

        # With more of the card visible, the warmer tint can confirm a partial prefix.
        visible_tint = _ICON_TINT_MASK & _uncovered_pixels(icon)
        if np.count_nonzero(visible_tint) < np.count_nonzero(_ICON_TINT_MASK) * 0.30:
            continue
        pixels = icon[visible_tint].astype(np.int16)
        blue, green, red = pixels.T
        warm = (red - blue >= 30) & (red >= 160) & (green >= 70)
        lit = (pixels.min(axis=1) >= 235) & (blue - red <= 8)
        if (blue - red >= 12).mean() > 0.14:
            continue
        warm_ratio = warm.mean()
        # A visible patch of gold resolves a weak prefix once the early shape and price match.
        if early_match and perfect > employee and warm_ratio >= 0.10:
            return point, OfferReview.NONE
        if (warm | lit).mean() < 0.75:
            continue
        # A washed-out icon alone cannot distinguish the two products.
        if warm_ratio < 0.42 and not perfect_prefix:
            continue
        if early_match:
            return point, OfferReview.NONE  # The price has already been checked.
        if not _matches_projector_device(icon):
            continue
        price = _read_projector_price(frame, point, scale)
        if price == PERFECT_PROJECTOR_PRICE:
            return point, OfferReview.NONE
        if price is None:
            review = OfferReview.PRICE_OBSCURED
    return None, review


def _read_projector_price(frame: np.ndarray, point: tuple[int, int], scale: float) -> int | None:
    x, y = point
    left, top, right, bottom = (round(offset * scale) for offset in (48, 85, 89, 119))
    cx1, cy1, cx2, cy2 = clamp_rect(frame, (x + left, y + top, x + right, y + bottom))
    if cx2 - cx1 < 8 or cy2 - cy1 < 8:
        return None
    crop = cv2.resize(frame[cy1:cy2, cx1:cx2], (41, 34))
    price = read_offer_price(crop[2:-2, 1:-2])
    if price is not None:
        return price

    # A triangle can hide part of the 9. Compare the remaining strokes against
    # both prices, and require positive evidence for the 9 rather than guessing.
    area = crop[:, 8:]
    visible = _uncovered_pixels(area).astype(np.float32)
    ink = (area.min(axis=2) > 155).astype(np.float32) * visible
    observed = cv2.matchTemplate(ink, np.ones_like(_PRICE_NINE), cv2.TM_CCORR)
    scores = []
    for template, minimum_hits in ((_PRICE_NINE, 14), (_PRICE_FIVE, 9)):
        expected = cv2.matchTemplate(visible, template, cv2.TM_CCORR)
        hits = cv2.matchTemplate(ink, template, cv2.TM_CCORR)
        similarity = hits / np.sqrt(np.maximum(expected * observed, 1))
        similarity[hits < minimum_hits - 0.01] = 0
        scores.append(float(similarity.max()))
    nine, five = scores
    return PERFECT_PROJECTOR_PRICE if nine >= 0.82 and nine - five >= 0.09 else None


def _matches_projector_device(icon: np.ndarray) -> bool:
    gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Exclude the triangle boundary as well as its interior from the comparison.
    visible = cv2.erode(_uncovered_pixels(icon).astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            rect = np.s_[39 + dy:67 + dy, 19 + dx:65 + dx]
            for template, template_visible in _DEVICE_TEMPLATES:
                known = visible[rect] & template_visible
                if known.mean() < 0.28:
                    continue
                sample = gray[rect][known]
                reference = template[known]
                sample -= sample.mean()
                reference -= reference.mean()
                energy = np.linalg.norm(sample) * np.linalg.norm(reference)
                if energy > 0 and np.dot(sample, reference) >= 0.72 * energy:
                    return True
    return False


def _uncovered_pixels(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (120, 65, 140), (168, 255, 255)) == 0


def find_refresh(frame: np.ndarray, title: Match) -> tuple[int, int] | None:
    label = find(frame, _REFRESH, _relative_rect(title, (-212, 336, 4, 385)),
                 scales=(title.scale, title.scale * _TEXT_SCALE_FACTOR), threshold=0.84)
    return label.center if label is not None else None


# Small PNG crops containing only shop UI. The icon crop and refresh text
# omit the screenshot annotations; the icon crop also omits the quantity.
_TITLE = cv2.cvtColor(decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAHQAAAAYCAAAAAAOx4baAAAC20lEQVRIx8VWu3ncMAzmJWpcok2JFbgCVuAKzAjx"
    "CL4RwhW4AtuUXAFtSrQuAz6PPPlsN0n0fSIlkMLjxw9QFzD//vqyvf0tD2BX/PWpSZ/qBaaM38zT67KF3G8563lL"
    "Cq9QvxzzlHv7a913dOnuioRVIfrnsme3gUjhFAq4KeG4rOL+7TFw5TJZk6tCWLFmAcvtffk2oqU03zzWKUBxbdwP"
    "r2PEll1K5sUEQxSb311RfezzVY0XadGYLcD0N4uxwirnYDxEhh/vUeWYcIjjEo8l4S6ZSN4eSybmk7XdFTHJoFV7"
    "WPwRvd7n1XHDy7tQszKSMZPyU65rvqcrb6nWEGHJ7NiqsC+AHyN+UIjKlOH9wpErmKIANBU6dstTY9V0r0DfbZJz"
    "pOjbqi8J7CrAjo+o532EKvvDwjCO4vEupyX3eIa3qzMW8laLw+WGV84P4yesfqfChFNOq1E4RSo9f1bijmVqJosU"
    "7aJG5tgey6ICkwrPsANzS2nJBuZ7o5YG+B2WlFejdRpcxdlIXnojUW7HBD6nThr1fSMZqTOOTkZvvfGOAyAfN9ay"
    "RQRrjSnLjMMgax8h0OwRLq2kGU1p+P78oQ1uW5S9399woJgT4dVvDVS0ICnLZtShuYN3a52P4jvDgK7CVnk3atsB"
    "K7LM6MJmdKIrE95zrYL56BQEqIp6nXaXvDWxhB9/WB9Wo6ESVLuGKNPULZJ86ikPOtCyQxkWr7VnRx6lC6QFUcHm"
    "4KyLG5H0eGEPSgCvTRhJh12lnwcRrK1n4uNsi630qlanbVHlvRBMRiIIddfRcc9smJBNchSZbcP/VuRZ4+S85f92"
    "9nBQW5lFHFFF2VdCR0GHkidpo1adTyWcapRqU8hkkw5aynpWqn2twIloPDf8DYvrmujJDMRZF1WJuJbgS11vSbTF"
    "i2JtP8xOhQSy0EgekktXHO/ksFR/SS6f+BcD84kW8ck/tKrp8j9+Qf8AX7I6j8CEjf0AAAAASUVORK5CYII="
), cv2.COLOR_BGR2GRAY)
_REFRESH = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAGwAAAATCAAAAABQebcFAAADkklEQVRIx6VVi43jOAzlHKYBXglsQVuCUoJcgl2C"
    "XYJdglWCVYJVQlTCqoSwBB9J2Uk2uF0ccMJMgkji7/Hx6euAf10M+LmD8H/XXx+/a2meh/iKwvqZhnYSu/YNeal6"
    "f8gfDm7TLyk+l/z4luPFvAGOJL7yRlIWcwwIWCV4LuOovotVxgvj2oJFrzkkEivUs3q6V0tdsg9LeoYdgwaDbPtc"
    "+5Q22+80Wge4azUYnDjgzFHS4Y5dLu6VeIQoGLgVBYx6NqBrsTZUp65F5sJWmQUFKJ3sNBc+I0EBD9X1jqwMOYng"
    "xlj8+mPYxXVluUEdS9WlIRnEXUR1lUA+zxav1HCwDI7jJ813WSveVzpG9/M4HsE/Ht49DhqPtu49rtv9vhHejxX7"
    "h3zo6nEWe6c2th4B9+PYMTzOjRHPox3X47DKluWDJmHIVLa3DZd95j0NsDsIKcHs15THkqSHkGpIoG1dlMIxS2G4"
    "COTNMrYKDWILNnsoAhydKKZohot4yIPBTIl9VseUHOA6JZzlsu+HnHRIMpvrJNNBtQpdiuy2YHgxRDlkwZA40vos"
    "Q+Nm9sYwzQh7SOiS0lWJXrp96C3b6vPqp3jHqbn0q7IZJoH33Jnnd8C+lT55EcMfcIXzwukhrxqsH/OwE8qY3AD+"
    "9oJsjQnqbmkMF1Qvci5RtmgqzZVQWL/6YpCh/zaych/JPce4SAsLC4Ar2wDJv9BfKCbE4hs7JdggmfuxfMSaknMy"
    "SD53xsE6NAZk4wTuVhlhn2l804znx8lfARIqKyTsgs0sOijjpNUx3GQqb43ivlE8XJ76oLBJmxGWYgryKYNunXzO"
    "ocwM9JIhrje+26iKRtCoxioeIgl43cI1FhGg2rn+1CxyjYcy2o0g2V8O6ZSGIqyGmvwzWDVhrFKF2vAiDLCB1VgJ"
    "aH7LFhF+q9jf0sXGmNyYYW32QvBeWkdPO+8SbnDNzMtdGigs8GIy39CUm88sM1hfM4LJVURXxbhOpBt6KXIo4nBb"
    "LkkF2pUyNgsJhSrUbnJJCcdQU+19u+nG9hqVJtsmnPaIWP8FRkeKvWBBZQAVzoB1Uh7WV6Of7TSCyX15YLCK9PqZ"
    "YHbT4BpBnDWii0YpaWbvjSC06XuCX8dJWmm5zBCT8htKVK0fFJ6yzK1xE8yneKMkVCZhfgehpVMXkL6Viyki0the"
    "HVRQSf70ZaOv4w8v6y+P88fbrWdv5//pHf8Hc5LyJ7Yy9dcAAAAASUVORK5CYII="
)
_PROJECTOR_LABEL = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAFwAAAAVCAAAAADu09YgAAADkklEQVQ4y5VVMZYkJwzVPk8yoa6AQ4fsEbgCfQQq"
    "3JA6QnXosAgdFkdo0s2aIwzpZqN0svYX0D09fnbgejMFpRbSR/ofvhmajxDT0zM//2H9f8/LIxiP/8/PaZlGoZ4G"
    "Az0M/eEvUHR8APpNPz7w0I9Yf+nk41W9zF/8U61/up/SDfzH669X+dA13eceG18wG1IvOH0gWP8Q+Lw88Ir1bYIW"
    "zR5rIY4+TyR8WZMY331LQfZtBi9JyO75rH4hron4qIv0OC8wbWZsz1sdG36JRs2V2BFtVNOjBLHvXArmrlU1ORjs"
    "bjouuIuTKj4Xs8kqWnNrZBRMk7Bis1YTexIhNyppmNhij2Ult83S8yy52+nUExnkOM417aGybbOh9fTZ4Yu+lj4N"
    "8ZynFespxlSoNWrT1tqAFCKtpc88w8NSaYaZi4zgwg+aSN+E2waoGHUErLpyzLUFKj2rqyuRmWTxbUW0isoHSlIc"
    "y4LqwBM1x1x2ew9eO+jWEVtbJzhqycSaNpex/ZqtUiwhvM1Uq3b3It+JO6LkwhnN8toRRd5o4QezNBy3cwdoyyjL"
    "/NVkKgo3qZcfjEejXDYHr+re0dWYGzmGE30zg4ryrKzN3+UxzKiLMQdKdpdzOdHxqGTLO62ZzJWa+V04xHSmw5wq"
    "A7nw9atov0uuI7hpMndzGIMgdVOE5FQQS7wncjsvhUVQLgNAOfhsbWnMsyyoLwEdz2B16Cr4tc0mi6SQEpXAGfIR"
    "VYwn9QblnADllssiSmCS02VnOasUtaFKxCveoN6gFF3mnrd7EeAbtNo+tgagQxfaEJD/RI13lydFWeo50lLnwaXt"
    "skrLjtFuS6PeTwsRdW0qW8ZZ1JZ9FwMyY00F86C+Jvhtcx3WoDXWUagiPE9F3pUCvYVsBx/IO8reDwgPMrVmuWXR"
    "fGk/0372At7tDiWbPhwDrSYc6xARckUzemgseV1o2Dona2rhkitAQGVWG+wD+uEuOeN91GqxtS3mzab1fsr6aAR6"
    "lXCk1DTO2+22G5we/nZ7f79dmQ8Mt93CZg+1BXYwePhdvTH+gpHfrtvb+82xxzvC00Dyx83rOmjf+Ct8XnSrgoqx"
    "Nk7bjeJl20rux58sq3eMI6VQqcUkiBwTE6C7BuKVSmXZxmp4t9oSjmPVVqlBuoiMCH0RErMIPd0tcr9z7n78eQ9J"
    "//u8vZ6uR0Hwf7knv1hmxOdrUP7jfpWvhr8BWqsfzAwWmP4AAAAASUVORK5CYII="
)
_PROJECTOR_ICON = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAADkAAAAVCAIAAABzFNGfAAACPklEQVRIx5VWy7HDIAzkzbiUPbgUDq8UH1KKDy4l"
    "B4rZUt7hYbD5SgYzyYwTg1iW1Uo/f19r0oD/wPSD/sM8x38R/ozv4oOVFuYIYZoYPwW/I6VNytV+LNUyKPvFPdwV"
    "sYpqEtBHrPdKYRpCtC5kP5Z6v8eRuTTSCTle3kwj1XV4wDokJWIiZcrHaxNvqA9JIabCzWJegNVI5eDeeT+ec52g"
    "i8Fd8D2v/RjLFEXwgBK2PQw1qfJayYZXvocLkRmqnLFAPCFvkxO5z623QFuGejk2r1xgxBZqfCD1Ibf8mmGKOLYH"
    "hpFJpW5ZUa80s+xS9KxnGTCkEQrQ1/EgkAolRFqC8NNxCJSyv5J3FKXqJAO+vCaAbtByRFFyqPiAyiqma0GuhAXi"
    "VAAvhaDKqvzWzvlJoTSKvqQ6LOXckvXO1pwTu1S2aop6vjT0p4pHYFUX0FjBtA+ImZeqK9kVMP9s9ZagT2WGeKh0"
    "Ule9RZYa3pgXC7XkpgJSIGgbrOvqSd02ay1sLjFEQfbP326FpgS1MwBj9CmpbWQUr6qLc47OHe64swMRN3JucJF1"
    "zXHXI9Rbl674HVDP3NkXwWzb7gH6nx7653NcgS32/UQdeB0W0slmKgO1U555y50hmz/H8f3udCzew93DI5axVl0x"
    "umSCSDgLRjENNMqRnsV934yRm24vwfV3XUp7E5sNUOnxhPx5AEpFVAxipb96vZk/8fsJy+12ag9BralCMhcEkmyH"
    "kvUZ+hCR01Oeu7998jn5/gGTVBxIPCDt2gAAAABJRU5ErkJggg=="
)

# The two name prefixes are aligned to the same baseline. Shared strokes do
# not help distinguish 完美 from 员工 when a triangle covers part of the name.
_NAME_INK = cv2.inRange(_PROJECTOR_LABEL, _INK_MIN, _INK_MAX)
_PROJECTOR_SUFFIX = _NAME_INK[:, _PREFIX_WIDTH:].astype(np.float32) / 255
_PERFECT_PREFIX = _NAME_INK[:, :_PREFIX_WIDTH] != 0
_EMPLOYEE_PREFIX = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAACUAAAAVCAAAAADkj3hyAAAAgUlEQVQoFY3BAWrjUABEMb37H3rWzi9OykKJlG/kG/lGbvPIbT4kt3nkNh+S2+Rl8rYcuU1eJm/"
    "Lkds88rYc+cNy5DIf8liOXOZDHsuRy4SFyWM5cpmwMHksRy4TEyaP5chlYsLksRz5Mbe8zC/lZcSQy/xSGHKM/CdM/pZv5Bv/AKM7KRZSDeo4AAAAAElFTkSuQmCC"
)[:, :, 0] != 0
_PERFECT_ONLY_STROKES = _PERFECT_PREFIX & ~_EMPLOYEE_PREFIX
_EMPLOYEE_ONLY_STROKES = _EMPLOYEE_PREFIX & ~_PERFECT_PREFIX

# Areas whose original colors differ between the blue and gold projectors.
# Omits their identical projector illustration, bevel and quantity overlay.
_ICON_TINT_MASK = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAEUAAABGCAAAAAC/cgZbAAABQklEQVRYCa3BCSIkAQBFsbz7H/oPY2v0opQkfyF/IX8hl+bn8iEX5oi8y4c5Jm/ybo7Kq7yZ4/"
    "Iir+Y38l9ezO/kWf6b38qTPJvfC3kyZ0SYcxLmnIQ5J2HOSZhzEuachDknYc5JmHMS5pyEOSdhzkmYcxLmnIQ5J2HOSZhzEuachDknYc5JmHMS5pyEuS9v5pqEuSvfzYWEuSc3zKuEuSe3zbOEuSN3DQlzW+4bEuamPDIS5oY8NhLmhjw2EuaGPDYS5ro8NiTMVfmBI"
    "WGuyg8MCXNNfmJImGvyA/MkYa7IT8yThPkuR4T5LkeE+SaHhPkmh4T5KseE+SrH5Ml8kWPybD7LMflvPskxeTGf5KHlXV7NpTwy8iZv5pPcNfIu7+az3DH5kA/zRW6ZXMiF+S7XTC7k0tySC0Mu5C/kL+Qv/AP901dHx4UF/wAAAABJRU5ErkJggg=="
)[:, :, 0] != 0

_PRICE_NINE = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAB0AAAAeCAAAAAD1bEp9AAAAWElEQVQoz91Syw4AEAxbxf//ct3QMYub2GlLH9KG2W+DsV"
    "JPRbnQx8Gdm1UlUp2LaqCE4o0D7QHFNuOkJdcXYD4SrtvojBj1YJIIJ6nTIu6KSZOIUT70YxuCKhAgNaQF2AAAAABJRU5ErkJggg=="
)[:, :, 0].astype(np.float32) / 255
_PRICE_FIVE = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAB0AAAAeCAAAAAD1bEp9AAAATUlEQVQoz2NgGG6AEUr/xxABASa8elmw6iFOL9Vk/xP0ESPx"
    "JiPpZURQ6P5lJMbNjDQLjf9YY+E/dnchhwYjhiJGdDOxy0KkGQdHigUAl1cLKOgBYHoAAAAASUVORK5CYII="
)[:, :, 0].astype(np.float32) / 255

# Right side of the device (without its quantity), averaged from four live
# 300 ms first frames with enough gold. Normalize contrast before averaging.
_DEVICE_FIRST_FRAME = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAABoAAAAVCAAAAAB9d6HHAAABtElEQVQoFTXBT0tUURgH4N/7nnPunZuzyNAwnFV/CIQi"
    "cJPRB2hhbiX6An0NlwUpRX2Ydi2DIArExjIqm8zGoWYaHcd7znl/jQufR9YuFkhUR+baBc3pZ38hZqMlWW+6SPpsarlS"
    "i6OdGzmZ0bqyMQUzIKEkAuLJdmu6zmY8+ijrTWeEGaFBU31Qt7KZZf5oy8aUx5lcD7utIjHTjt8P5GnTAyBO1fH7+QvZ"
    "zGg7nSiPp7xigoTkzuh6zDTy34c7u/LQOVXnvap31ZdFS5xIm70lL08aakamHHP2MzIGSexvxaqQjYYDBCAA+uMxAY63"
    "uwKV5wVAgATBc3ZUQ2zvc3QW5FnABEEQKF08NLHODl2CvMQpggAYSo7GxLj9l2koLyAgiAmKVJqHCdjd7SeTtbLwgjMN"
    "j3pIGb0d9hdk1c/NfvMhFFVTBb4EjkcYvBm6FbnPW/OvoOrClRmBKwV2mNqffi/dlWW93XgNEXVzVz2kVCB23u2fPCpk"
    "2S5xT9SpNq7NCkJA7G1+7d+7OZLVHGMmRAXzrSoEN+h1D35NP8CRLKoPwYM0ig9Vo0pj+7O/crlr/wGupP1zf8yg+wAA"
    "AABJRU5ErkJggg=="
)[:, :, 0].copy()

# The device under normal lighting and under the refresh effect. Each crop
# packs grayscale artwork on the left and its unoccluded mask on the right.
_DEVICE_CLEAR = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAFwAAAAcCAAAAADJ3IfoAAAEr0lEQVRIx5WW+2sUVxTHz71zZ3Z3dmOy2djEYIzNxgfWx6pFbUGs"
    "gvlB/UEKRVuo0ie2/cFSaS2ttFgo+FNftj9IESpYQQULkqKiVqmtpNrWpGlEE2Oy2dW4mnWf876P3kn/gnvmAcPA5575nu85d9BD"
    "QAhkcODDeEFDBKZDCCrkBWPWJX3LRO+pqWjPO4vLZ+y9oBLE00K4CI+0HiXAcYi2LC/QnkB16g59Poa2bI3fOrq55/D8flCDDydS"
    "cYQ0SeRxrGOGw2UEc13eBuwxPvRxQX6VY8/ca2z69ZlxRbhtT2nYnBFD2NSI7nPiR4BTavCIIcr40lo9gFA25tjrDvzUoQbHHvU9"
    "t5TL18wk0TmHilXGHEfqAcG2f39we4ULDtRJaP5QmrQoZm7hCAKMBe6kEcFx1Wf6I9ug9lwjqDgnPsoJwYV4cG12+lxxEwFFOOeU"
    "6AJI2iCcgU19hkq6GSdRXmWXVxMmCwD+tfGJvry3aMpXlIVz5ttU62rCPGBCj8WboDFmVZKi5tzJbi3TgHFxJ4uJ35xq/WdSNXPp"
    "ExQ0z5S2BsFAN8AMKyj8knXm7XwgF+TOdYHBevicUSgpZj5DFwLFugd2Fuu25wcBZZSG94fu2VWmE0jjiP4SxvazhW3OVE0xc2ya"
    "NOiKftjmBRhjDYUup0wgGCy/OcqYT3nlxqc//wlltCJLA0U4QyjSMu/8YGYf8gRooJNIXNf1WMfFT+66siAM+up/vXh9+aF3jQE3"
    "rgZHx0CLPNWwcetuIFroOiaYY9lOoHXVHwhpJVE46Rl6kPjl9ujp6vI3FDPXcEPr987OSY2EfpfVFSIeky2ZqlK5FhK/+RqqLjvy"
    "2e8SfFwRPhUxl1kH9/jSFQhDOFnC9KX/kp3FunzK3QPMGodmfleCWExZc9aYPJDaXEJy6KLpASkjbJ1qa7pfAGgCa7XkpVklc9f6"
    "uKcIF7C0ePQL2ZfSIPKE0C48NL0lknOyALNaijR6u7NgHtng1ROKPofW5P7MWksSpRYypM9DUQS4Acw1ZeorSS0YycDLGyZffeF1"
    "1cxT7MwPEkQe5xOxmKHj/3ciedZSWuYqwIL+0ujK9eeufj18FgYU4ZTi9pFOBOhgwDmOd5TbW5tmxBulQPUWiHWPgJi0y/ua8eAg"
    "KAeh/y597eCKePQiFVLvJdvfKyCswfY0gMs06My5f5fubVx15flbtyjSI4qaB86DV7o27tx/Xlqa8zkFOt2VvQyA1qU4a/gFp77H"
    "RYmFGVh8pE8RLtrvlE/0WudEAtxK5dg3jMuDVUakLpZ8P/xjvbBjUVasXuJDa0+bGlxbUwpssWhH29HCwrlNjdhy7brrMXg0x8A8"
    "eePb89ak/SXJen+M09zjvpvr1GbL+4A6ElZmfuGr43JcmWbUFDTwGCVGc3OiKHeSy7s+ON0wODQwPW6LavA9sqhx15j9dHt2LD+R"
    "HbvnBBGiEQ1rQiNPktIou1A7ad68Mt1einC5SSI/QMFobv7sdCYaQVYxn5vI5u8XGddJlds9u2O9bnWMvLTt1GFlK8puR1qAqD8w"
    "BDEca2pItnebhvxnmbw7PlqY91Zr/tQEJRbrXjPPv5tSg/8HTSia/RvTZ1UAAAAASUVORK5CYII="
)
_DEVICE_EFFECT = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAFwAAAAcCAAAAADJ3IfoAAADS0lEQVRIx5VWS08TURj97tyZvigFrIFCeChgQUIkGkUWmPiKC7si"
    "mpgYNy4kQTeuXOnKuHXlH3ChLkzckSgL8YWykAVoeIZKaylgWqAP+pjeuddbmJYO7dDOt5mv7ZkzZ873uEXPYC88fVAyUqII/8a2"
    "zJdOANC0Lf89A71AeYAIZSLQCVB/B2By7PJJAQwEYlAOv9ipJgMPxgGslbAyxtQ3KENO3Pt5/3jFqlX6MuSBgny+DQzG4eSBY2ri"
    "jcD8VnulbvPYreihBaXNarIcCApBuVLuypSH1Ku8irBcU2eUG0Sm/awxJSd8nmIW3xwEGjfoOdpj9hQPRTzHHYkKQuJMyA2xlAHh"
    "bNeWXfoELYIlcsncYK9CIxxMiLZqauV0I1fQdNMvlM4+S8JmC8ZYsi90qT8Fd8gR1vNmmHObjTjOyT0wmrXAUdTEOW5YohMSDZpr"
    "IJxqMTL+nPzUjGcUGMW6oLkMRtHudw/hhWYGKxAO4k63CUZj1foLYI0hYl88+mobLBZirFtESlGfkvx8yHJDQrz6u2vLessBcBeQ"
    "EfLs+03et+sCcO12Rlpu3bDeU/1ARvrcCr97oE8f0YVjmT+9MAQwPTYDhpQLXPmHi5Bl16mRvQb8p3vZVMo7PvuxqM0PPEvLISoA"
    "jfGsK18UqghVzZsNDqv2jvXk1gig2dlCCqTtDx1dohJ13HzJ/dxRKEPM7VwKIQHDhYLtFVm7wteDd54gyVSq4faOtJKtqGTAdPxJ"
    "RycfT0bBCQQhxvDPs3nE11T8PHCMaar7ermCIm3RBcY36dWnyU+KjSYjkfcTRCGKQqL5F/0R37jNL62NMnWWY0UHjBdJ0MH7dyT9"
    "3H6uJZGWo2mZCILZNLUn3RtKJSj/UwG+ZBWbRh1OreElR3MfgHyAnJY0P9YX3kqS1WI1WRkhMiWiVFtni1KSmRh2yVLQNx3Lwh/p"
    "mK7pGFQwRCxsSUtOsesxyCH/ijeVMUlYFDAKCWIbjqxUuSAo+b8VVE1PfdGUiXyPsx2g61IDr1pT00B2nWz6V4NhhUpilCav9UNY"
    "Ti7jofa/rw80NCp7zGUPCawoQsaHQRLMNr7gxfr6Xcc3/etufuKHQxTFMi5oueGrKzUxSFf/fxSvP8Rg4fA3AAAAAElFTkSuQmCC"
)
_DEVICE_TEMPLATES = tuple(
    (crop[:, :46, 0].astype(np.float32), crop[:, 46:, 0] != 0)
    for crop in (_DEVICE_CLEAR, _DEVICE_EFFECT)
)
