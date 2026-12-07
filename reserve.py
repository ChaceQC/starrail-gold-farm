from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vision import clamp_rect, decode_template, find


@dataclass(frozen=True, slots=True)
class Slot:
    point: tuple[int, int]
    occupied: bool


@dataclass(frozen=True, slots=True)
class ReserveLayout:
    points: tuple[tuple[int, int], ...]
    half_width: int
    half_height: int
    frame_shape: tuple[int, int]


def _classify_slots(
    frame_or_gray: np.ndarray, layout: ReserveLayout, *, is_gray: bool = False,
) -> tuple[Slot, ...] | None:
    if frame_or_gray.shape[:2] != layout.frame_shape:
        return None
    half_width, half_height = layout.half_width, layout.half_height
    slots = []
    for x, row_y in layout.points:
        x1, y1, x2, y2 = clamp_rect(
            frame_or_gray, (x - half_width, row_y - half_height, x + half_width, row_y + half_height),
        )
        if x2 - x1 < max(10, half_width) or y2 - y1 < max(10, half_height):
            return None
        crop = frame_or_gray[y1:y2, x1:x2]
        interior = crop if is_gray else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        tile = cv2.resize(interior, (68, 88), interpolation=cv2.INTER_LINEAR)
        motif = float(cv2.matchTemplate(tile[5:83, 15:53], _EMPTY, cv2.TM_CCOEFF_NORMED).max())
        tile_std = float(tile.std())
        # Empty slots have flat dark background (std ~1.8) + hexagon motif (>=0.72), whereas
        # real character portraits have high contrast (std ~50-75). Reject transient sparkle
        # / fade frames (low motif + moderate std 12-22) as unreadable instead of false-occupied.
        if motif >= 0.72 or (motif >= 0.62 and tile_std < 12.0):
            occupied = False
        elif tile_std >= 22.0:
            occupied = True
        else:
            return None
        slots.append(Slot((x, row_y), occupied))
    return tuple(slots)


def locate_reserve_layout(frame: np.ndarray) -> tuple[ReserveLayout, tuple[Slot, ...]] | None:
    """Find Lv.11 and shop anchors once, returning both the reusable 9-slot layout and current occupancy."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    top = 2 * height // 3
    level = find(gray, _LEVEL, (0, top, width // 2, height), threshold=0.85)
    if level is None:
        return None
    shop = find(gray, _SHOP, (width // 2, top, width, height), threshold=0.85)
    if shop is None:
        return None

    left_x, row_y = level.center
    right_x, shop_y = shop.center
    # Calibrate slot spacing from both anchors; a template scale alone drifts over nine slots.
    scale = (right_x - left_x) / 1103
    if scale <= 0.2 or abs(scale / level.scale - 1) > 0.12 or abs(shop_y - row_y - 58 * scale) > 8 * scale:
        return None

    points = tuple((left_x + round((118 + 104 * i) * scale), row_y) for i in range(9))
    layout = ReserveLayout(
        points=points,
        half_width=round(34 * scale),
        half_height=round(44 * scale),
        frame_shape=(height, width),
    )
    slots = _classify_slots(gray, layout, is_gray=True)
    if slots is None:
        return None
    return layout, slots


def read_reserve_slots(frame: np.ndarray, layout: ReserveLayout) -> tuple[Slot, ...] | None:
    """Fast local occupancy read using a previously located ReserveLayout (no full-frame search)."""
    return _classify_slots(frame, layout, is_gray=False)


def read_reserve(frame: np.ndarray) -> tuple[Slot, ...] | None:
    found = locate_reserve_layout(frame)
    return found[1] if found is not None else None


# Grayscale crops of the Lv.11 digits, the shop label (no price), and the empty slot motif.
_LEVEL = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAFoAAAA8CAAAAADDbvKZAAAEFUlEQVRYw61Yq3bcMBBVfXwGDRIyCloUFLQoKCio"
    "qCgoqCifkFNQVFRUVFQU1A8ICgpatChokZGRkNCgWu+HJdm7pwabrFe6Hl3N3Lnypz1jAKx5YeGebE9hBNTNyLgy"
    "bO3RxTkEPTCk1aBnbMqnrmGzfhW5OG3xqMLVrSJbOiB8h20kdbQlxOhv9rUFzbZCm3+A/T9oTB4C7ZRMrn496LBp"
    "UFzNpdBuE8mjkWedFk+ic6DtsvUc/jCoOvwtDDaKMIx/1T/9mrZD26A18s3joEscBZkd9WHDzZP9aXvUVgMUBD7s"
    "MVIIHbYkG/K+tKc9tIN2e7h73C1T0szdPe2Ke9uv80Hzxn2+T+PSe6kZgS+f8ZK8titm/K40nZSy8nu8rGREIhcy"
    "XY7InnJmNQrPODt9f68hn57fzi8ZIjQ1Qn/fxT5Glr4+6OVV3l5Q6AK0dIwvH0H01C1HAdDpz/EyDWGSq5CPkpWJ"
    "li8HeaE8zZQAkwtkcnSIt8v12qwcs2qRq/M2QNsAMe2M680J+g1GQHJQ5UeJDYFVW9E7vW+skDJxgLWgUXpovHrg"
    "fw4tK5QpP63ppfRcwzC0Wp2MWtkGW2Zp6bZYL6JUMNt8AN+cIYYAAP/8FVPG85Jx8zhIafkKCBIhMjnU5AMhh0bb"
    "tB9vxmfVCJ/Ej6lmdrbQETUwMBnDDrfXu5GxOzwJqNIDNY8FKkQwA7rcFhwEu5u/7Nlb1alTyw+hz6RusZJXdo0z"
    "+nSsorV2kUOmIab3m7iPchhgDjpDCwnSgo6Q46jB3J9GuB0GeWx41kYdQkjSzocx14EOm97Z7Q2OU/VYRC0bR+oy"
    "QzpfEog4cPXEN4kP7F1r0m4HvgDJ1SBt8OJqmFM+dqd7Konfgr1+YVI376tv8HxazNp49oFQMugRDvfoNpEuONel"
    "ei1efAOfSZ1+gol1/A7jmaFGY23Uo6sydZs+HN7p3EhjZe8S7ZzBh/UNWlNfO9hpCOmA50/gsoLtpKMp7grHVnof"
    "yk1zMRdOUeiVhaJprPYBMRqvRkG8+nQtqqD5VCPkcMBa9/o4MVMqlBZ6ukTkda6pQvuQmpOEEHccwkqiYRDq4usR"
    "TI5NgZD0dFzqT2YaVHujJEhwyGUIJOuWUHI44E+8pA6MUPCz4ZHguwx4tiFaVoyMNhQfHNUdFtjkM6IaRBZKrizl"
    "F7D4qsUjIESiKoUdDxVkf3yMoqNl4ltXRkKGQhcTBf9QQOYlE0PFupqRJxkXOonB+suIE3KzAT3P+oMLskWdvXlR"
    "vNIUJ5/OOPTYkRvzhghYnLR+ZK7nEJ35+nDSQmbOcTZFKH8JEDMiWYZttwqYoGVHl+7siQsmwRbSMFgFgUU7s68x"
    "4nrrEq0FryGUm4v5BmoXLrN9NW9hcJm5/wACKG5BiyN4xQAAAABJRU5ErkJggg=="
)[:, :, 0].copy()
_SHOP = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAADQAAAAiCAAAAAA1nKWxAAAB2ElEQVQ4y+2ULXPbQBCG1x3PixYdEjISMhIKKjIK"
    "MioqChIKKvYPyBQUCQUZFRkFGQUZGQkJGRlpCm4KDi3qfUj2nSQn6UxhDSxpd5/9uN3b2W/6+98n+g/9S0jkXdEI"
    "an+8DEV1dUgF86s7E/zpfcHuCQYZLzGNFPAiBNPZZSL0sw4mwl6nSkW7xrtrKXMiflDDSLgzJEf6bF8PsJ4d2p6d"
    "NRSFQOP0eOV8NouCapOvOwOUCxt7k5eYrolor4nltaGjYEe8tj46hdE+c6gJ6KAVZVbP3LYa60hz3rj//BvGEBWl"
    "vJ5K+qlWvK1jxeKLL2AqPZvHy+HemuzOD/3pdI/8Zk0k2zpfNKSWdRXSF0J99r1z2S17s7nEPlDUlc+TpR+f4xEE"
    "YyFZLfuhSiCU+9NjRm2V32/DkIAJ30Pmm8sgYg7DSVnM14LFuN7yYHhha0op8wRr2300psBo4OEPIqZy3x2tTg27"
    "8mGHSp6GjD+9iMpzp6megTuSvV7xRJzuyDuqHzB8NYSMbBgbKCseQ95V1jM0+xVc8OS9tkbSN1j8Z3xzYSYhXC+e"
    "fb90p7/uN6hxPcmOeI+KmGixvE3FTLyN3qISJllht6mUSfcejHyEGSxLiHyAoT9BarN+qKMYhgAAAABJRU5ErkJg"
    "gg=="
)[:, :, 0].copy()
_EMPTY = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAABwAAAA8CAAAAABQyoV+AAABPUlEQVQ4y8WVC27DIAxAbUMDO8Xuf8JCG/CAAIEQ"
    "kDZpahRRx0/4h03xG/KDCPwFz7ByUckiAGswFkDBs6qobtT0Bu/hTRqvEJUwexR2I1ShEivzSURvNVpudwbmijFn"
    "aGvMos7sCNQZoWPQnOBWWHoBvBUbl52ysrw4I7tUsrr+9JA7IS5IAytiKCeNLH0g9j5hcH9A5ltKg82G0j07lDRh"
    "SU0zFilNWaAEi+cTMDUYIl7UuCj8B6P9L7g+stVhr9tk3WDr1ryh3djzYhzGQeqLwCObDi/8YuzbC2PWYPi3BrtM"
    "uOTeKbcdTI27IaCm8JNUnBZ9EYTeK3wF2pZPaPc6eihGYZwSJxTKmeY8wSTLJzt9xlvZViq0tzlfioWKlm22HPbZ"
    "cmNTEdj4BxDBw5ucL7PEmsPxd2RrzMg/5TagRmcWhm8AAAAASUVORK5CYII="
)[:, :, 0].copy()
