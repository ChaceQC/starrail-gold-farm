"""Find clickable anchors on the board using crops from the game UI."""

import cv2
import numpy as np

from vision import decode_template, find


# Portrait interior, the market button's gold symbol, and the sell panel heading.
_TARGET = decode_template(
    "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"
)
_MARKET = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAABoAAAAdCAIAAAA7LeshAAADxElEQVR42n1VXWgcVRT+zp2/3c52Nxtio20VLZaWxrQWKYRWKCT4"
    "UxUUGmhCBftDERGr+CIidBsLrSYvRfFFsP5hsoL4pqgILRR8kCK60mKwELE2JSbdbbITdzc79x4fZndmdmZ3L/dh5t5zvvOdn3sO"
    "PbNrpOrK/m0PKNalZCZC1+VdE7Fl6Zd/+nO5HMj39WVEqVgy19uarinFgLdjEARCY/sn0l1bccJWaGmprJOuJdO2UsRQTG2JIJ+z"
    "ARw6vdq8YWJynBoHCh4JFoZhmsmElD4ERYjkczYzAJw8aDXUCGZClEoOgxncXGCGrlumpmuuZIAJLday6+nUC0kAYxNO0qJP3rT7"
    "e5OnPqoyw9D1v+edeGC0ga07EqmMYubAPwDY+5D+6mji7l4B4Npf8p0Xk7pGvWmxdbNWLHOprArXbnMomAADRKMHxq11qbqr0Arn"
    "LTtJF96w/d+xCYcZpi5uLcz/8ns1njSRWGd2yelqJThkBjMJghC0sFhvqyI0Q2fuWGWm0VIuAIMYpO4sy1CUAzZCSgF4noo43Odv"
    "pcK/+VyKmFxX1mrtvRHKRZMdR0r3y9MNrKtzspEpwnQutbh4x1UcVWGAWTCruJWTBxP5XMoP2ZnPKuNvBy/gh/fuG96TCkcU3HSW"
    "Awvkk9o3qEeyyYypmSCVX01tKV7aGakDBkSYLxF8Ut6qrQXXV2brESduX9oZzgUAwY18gYgjWABePu+AFEiBmIhv/KsiAnPfDDSh"
    "yHMWIAHQyCNGPFNOqO4ImP0nGudMSgu3tMDZw49ZcbizJ+yw7MhuLS5z7pVNQd2BvOfG1bU2Zbxlo9a0zc/uS7TtrXM3ayGLTXqv"
    "ve+0fRj5XHpDjzh2IDE2bLYV+PDrIiC8rqYNbN/tnUqFtE0PbgrcKVfYMgjAU0Omd+5UlGm0MNzz/GwxeHAQfrMk4ONvq8ffLc8v"
    "KcU498V/JybL4xMrYeV7nyxk9/869ekCgItXytn9v12/UQWUHzs92kKq/PoHDoCxYatw3Y10LE2QYp7+rnj2wq1YQyOA9U69RAjM"
    "5NLed6XGSYsALF3cBWBg9GpMnAFopEQnuOkfa9//3Ej28cmVl843vvce+WN+sd46cXzuoEPPHes+VWdyacUgoLam7nm80GnwApy1"
    "66L7kGbg8JllQSDCxicKXQWxOdsBjsDNDQaOTjr3P11gVq29l0PdGATuSyvR05OJo0TMum59tSJjPpKvJIhsi41URgw+vGND/12a"
    "IEL7kaFrJCVciVCBUsucAIQQg9v6hh4d+h9lXqYWPju5KAAAAABJRU5ErkJggg=="
)
_SELL = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAACwAAAAYCAIAAAAODYjtAAAE3UlEQVR42q1We2xTVRj/zu25Xds9urZhbdd2xWXD8dBEcO4V3EzA"
    "IGoCBF+QIUJ0EhCZaCIZy4KELQxwvFxizVBEA1EZ+MhcgDEdEGayVwCHzgnr3va1rdvarr33Hv+47d2dbN2CPTl/fPnOd875nd/3"
    "OshAyyEyg4hFhuHI9GZIkDBFEAIAoCBiA4UmECACAoTQjNZB89lAYIwNJpPBZMIYz4pCIpGseeXlJ7MyMaZ5zcLHlhyxVKYtWTwd"
    "YYQAAAGEYJaj52m1x0+fAoAd+ZsH+vrCGyenphaXl3k9nvUrVvV0dQOAOfmRl/I3Juh0W9a/6p+YELsDoaBEyFQQiUajzpDY291t"
    "GxgUmNDqdbwgmCXodcakpH/6B/p6esTbN739VoJOd7ul9fl1azmOA4CY2Fj3iDs9J+u9vXtcTqcAwuVw1FRXByZ8PBow0HJhHt63"
    "3+f1luz+QNBkpqTd7+y839mZmZImKPe+W+jzeo8eKBM0Rqliw+oXCSETPp/T7nDa7fwccrlYlg0EAi7HpNJpdzQ2XE/TaI1YasBS"
    "I5bi/zg1SiaTSCSz+B7jKJmMpmlBYzCZSg4dBID6S5cPl3zEchwfmYYk09Eqy2B/f+HWAoZhBCb8Pt+42w3TuuPhhlyh2H/s4wWL"
    "FgJA3soVyzIyRK+ilCqVUhV/rvZHIkrZ42UHT504IWTr/wVBUVRR2YEVq59rbvxtWWZGx90/fr5wMUQEqDWaDVs3u4dHvq76nGVZ"
    "ngYE0NbUzAsEZsgOtUZjTk7mZb3RgGkaAAzmJCrkJrVGIxhzHHe1tvbxpU+UFhWfr7vkHh7uaG9n2OCrtXo9yzAej6ej/a7YHUMO"
    "h0ADAUDiivl+SfGuoj1z5KDy0JHSomK+HM3TaVVqdV1r09joqMNmE5iXSqXaRD3LMAN9/UTkD0vFsa8sn5IQiilM/Pl7+w/ffifW"
    "KBTRWbnLAeDmr9c8nnHxUvvtO6HIIraBQZVaDQA1Fy7u2vImG2IiOTWluv5yr9W69plnA36/wASmCKIm69YkExhjlUYNCDltdj7L"
    "AcBkNp+t/QkAXlv1Qo/VKsSBVq8HALvNxgQCvPLRxYvqWpuGnK5eq1V4clRUVPKC1IDf/3fHX2ImOJb9cNv2O21tCAERB6ZWr6+o"
    "ssjk8tfXrBtyusI4Ijo25rNvzhJCdmx6w3rvnnjJYbc1Xrsh1jRcuTptt3O7h0OlWwRCgrFxvlmhiJ61TVAUZTCZCCHiUjHmHi0v"
    "2dff03urpZWQcH1ubHSkz9qFEIQKN8KR6qHpOdnbdhfOxbKupnb7xny+ixICJIIgaJqOjYtruFJ3s+H6TDbxKlVB4U65QjHZ3hEA"
    "IRgiOm7U/3K0tHymVdN8c0HhTuF6EmzsDzChjFd+cua0f4JPJ5DJZXwiVFRZfF5fMI9orFTFD7uGHrwm8+nl77DcjEyo1cG2GaQA"
    "po8JWirNzsud9vS5MJGTl5uenRUmoqfQEFJPgui1WlcufWrSLkyKxsRUVFk4jpvw+QSly+m41dxSdbLy3BdnZtqoS9R/+f35rs5O"
    "IET02SToIT66CCFFdDQAeD0eoazRUqkiWjE+6vF6vWGYiFMqgQuMj40JhxEiQZH7bQMAYRgubJEABCChQl9cAgCII5iKZG6QubAY"
    "DEzemN/xL/Or+32wi7e6AAAAAElFTkSuQmCC"
)

# White strokes of the “备战席已满，无法投影” toast, with the background removed.
_RESERVE_FULL = decode_template(
    "iVBORw0KGgoAAAANSUhEUgAAAMoAAAAYCAAAAACe+D1QAAACAklEQVRYw+1Y124EIQxkIv7/lye3BVywgVspUqLcPpwicPe4kFI+"
    "3+/9yOSEG6SJyJj9iUFbUuqSlmCBP0qU4D5DI+PaWcs86BqoYVmFq/YLe2l0kLCaGRMKfTFisZ+Mg3eLHCb1aFmhu1IG45Iv/IRJ"
    "DKIo47w9FMztivJw6FLQNjGE+ptaLRrA2G1jEkF4dHEjZHgvHykoGBrWQ9+vaiPjCBoMaFKVzBakQDWcr/sOERJ9dG7jCG12RHwN"
    "rY9L7Uba0QbmFXAadKMSOcY8VpCV/QlYDoY6v6sF3pBIeAlU8Imb34uFwGUAy7IjjbxT5CGVBF1e/rDXOcV3RugbIAlu48vngWDQ"
    "GnxCgujW3nDkfKoNvr1io3LnnnCK8TB9sNeQWomKFKYp5pjLXD/JiAcD39UMTWnQuSfWVM/NaYPUgrAGS8mRn0acgmW4mJq4wLj5"
    "+q3F7hhctXpE3XYyile+dOEcy4LwSwc1vcvCl97eGGyKeupgF/63adDFR5adNE6OdUPEuDDcrgCn3vM3GrVPltxr2gMzMAWDTEaI"
    "70GuW3bZanGZ7uhZT9vpL3y3Tvo5DcRkv6DHIWXPqxYTUYGci+6wGULN/7DnoyxKKsB9iCyq+kZhCy+VbfEzJ3px0b6iuBFtqZCc"
    "jetMsTEq5mYh+Qj3P/JO/btP7s9/Hf7j9w20gBAdLF2iUgAAAABJRU5ErkJggg=="
)[:, :, 0].copy()


def find_target(frame: np.ndarray) -> tuple[int, int] | None:
    height, width = frame.shape[:2]
    # Prefer the front row first to avoid picking copies in the back row or on the bench;
    # fall back to the back row (still excluding the reserve bench) if no front-row copy is found.
    front_region = (int(width * 0.24), int(height * 0.24), int(width * 0.80), int(height * 0.53))
    match = find(frame, _TARGET, front_region, threshold=0.82)
    if match is None:
        back_region = (int(width * 0.14), int(height * 0.50), int(width * 0.86), int(height * 0.72))
        match = find(frame, _TARGET, back_region, threshold=0.82)
    return match.center if match else None


def is_reserve_full(frame: np.ndarray) -> bool:
    height, width = frame.shape[:2]
    area = frame[int(height * 0.18) : int(height * 0.38), int(width * 0.35) : int(width * 0.65)]
    if area.size == 0:
        return False
    gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
    # Keep the faint strokes while the toast is fading in or out (non-full noise peaks ~0.25).
    scale = min(width / 1600, height / 900)
    return find(gray, _RESERVE_FULL, scales=(scale, scale * 0.95, scale * 1.05), threshold=0.62) is not None


def find_market_entry(frame: np.ndarray) -> tuple[int, int] | None:
    """Locate the icon, which stays visible when the market panel is open."""
    height, width = frame.shape[:2]
    region = (0, int(height * 0.10), int(width * 0.20), int(height * 0.74))
    match = find(frame, _MARKET, region, threshold=0.86)
    return match.center if match else None


def find_sell(frame: np.ndarray) -> tuple[int, int] | None:
    height, width = frame.shape[:2]
    region = (0, int(height * 0.65), int(width * 0.17), int(height * 0.95))
    match = find(frame, _SELL, region, threshold=0.83)
    if match is None:
        return None
    x, y = match.center
    # Move from the heading into the drop area using the matched text height.
    return x, y + 2 * match.h
