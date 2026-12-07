from __future__ import annotations

import json
import logging
import sys
from argparse import ArgumentParser
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import gmtime, sleep
from typing import TypeVar

import cv2
import numpy as np

from app_info import DATA_DIR
from board import find_market_entry, find_sell, find_target, is_reserve_full
from desktop import (
    GameWindow,
    PauseState,
    Point,
    Stopped,
    clear_stop_hotkey,
    find_game,
    high_resolution_timer,
    use_physical_pixels,
)
from digits import read_gold, read_quantity
from inventory import find_projector, projector_count_region
from metrics import DEFAULT_METRICS_PATH, DEFAULT_PROJECTORS_PER_PURCHASE, FarmStats, MetricsStore
from reserve import ReserveLayout, Slot, locate_reserve_layout, read_reserve, read_reserve_slots
from shop import (
    PERFECT_PROJECTOR_PRICE as PRICE,
    OfferReview,
    find_offer,
    find_refresh,
    find_shop_title,
    inspect_offer,
    is_shop_title_visible,
    offers_diff,
    offers_fingerprint,
)
from vision import Match
from window_capture import WindowCapture

T = TypeVar("T")
type Interface = tuple[Match | None, tuple[Slot, ...] | None]
ANIMATION_PAUSE = 1.0  # Used by the background input probe.
POLL_INTERVAL = 0.01
COPY_ANIMATION_PAUSE = 0.05
COPY_SELL_INTERVAL = 0
COPY_BATCH_SELL_INTERVAL = 42
CYCLE_PROJECTOR_BATCH = 210
PROJECTOR_RECHECK_PAUSE = 0.30
SELL_FULL_CHECK_INTERVAL = 0.50
SELL_FULL_CHECK_ROUNDS = 3
SELL_RECHECK_PAUSE = 0.80
SELL_PANEL_TIMEOUT = 1.2
ACTION_RETRIES = 4
SHOP_REFRESH_SETTLE = 0.30
SHOP_SAMPLE_GAP = 0.08
_SHOP_PRICE_REVIEW_AFTER_REFRESH = 0.40
SHOP_REFRESH_RELEASE_PAUSE = 0.03
SHOP_BUY_CONFIRM_TIMEOUT = 4.0
_SELL_BATCH_DRAG_GAP = 0.18
_SELL_BATCH_SETTLE = 0.30
_SELL_BATCH_SETTLE_TIMEOUT = 3.0
_SELL_BATCH_GOLD_TIMEOUT = 1.5
_COPY_QTY_CHECK_INTERVAL = 8
_COPY_STAGNANT_RECHECK_DRAGS = 2
RUN_MODES = ("sell_first", "cycle", "sell_only", "buy_only")
DEFAULT_RUN_MODE = "cycle"
_LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MB per file
_LOG_BACKUP_COUNT = 3
_MAX_DEBUG_CAPTURES = 30
_TZ_UTC8 = timezone(timedelta(hours=8))
LOG = logging.getLogger("starrail_farm")


class WaitTimeout(Stopped):
    pass


@dataclass(slots=True)
class FarmConfig:
    poll_interval: float = POLL_INTERVAL
    copy_animation_pause: float = COPY_ANIMATION_PAUSE
    projector_recheck_pause: float = PROJECTOR_RECHECK_PAUSE
    sell_full_check_interval: float = SELL_FULL_CHECK_INTERVAL
    sell_full_check_rounds: int = SELL_FULL_CHECK_ROUNDS
    sell_recheck_pause: float = SELL_RECHECK_PAUSE
    sell_panel_timeout: float = SELL_PANEL_TIMEOUT
    action_retries: int = ACTION_RETRIES
    shop_refresh_settle: float = SHOP_REFRESH_SETTLE
    shop_sample_gap: float = SHOP_SAMPLE_GAP
    shop_refresh_release_pause: float = SHOP_REFRESH_RELEASE_PAUSE
    max_rounds: int = 0               # 0 means unlimited
    target_gold: int = 0              # 0 means unlimited
    max_purchases_per_round: int = 0  # 0 means no additional purchase count limit
    copy_batch_sell_interval: int = COPY_BATCH_SELL_INTERVAL
    copy_sell_interval: int = COPY_SELL_INTERVAL  # 0 disables selling during copying
    run_mode: str = DEFAULT_RUN_MODE  # "sell_first" | "cycle" | "sell_only" | "buy_only"
    projectors_per_purchase: int = 0  # 0 means auto (baseline / auto-calibrate, default 3)
    pause_on_focus_loss: bool = True  # Auto-pause when the game loses foreground focus
    save_error_screenshots: bool = True
    file_log_debug: bool = False


@dataclass(frozen=True, slots=True)
class FrameOverlay:
    interface: str  # "shop", "board", "unknown"
    gold: int | None = None
    shop_title: Match | None = None
    offer: Point | None = None
    refresh: Point | None = None
    target: Point | None = None
    market_entry: Point | None = None
    sell: Point | None = None
    slots: tuple[Slot, ...] | None = None
    projector: Match | None = None
    projector_qty: int | None = None
    reserve_full: bool = False


class FarmObserver:
    def on_phase(self, phase: str, detail: str = "") -> None:
        pass

    def on_stats(self, stats: FarmStats) -> None:
        pass

    def on_frame(self, frame: np.ndarray, overlay: FrameOverlay) -> None:
        pass

    def on_board(self, slots: tuple[Slot, ...] | None, projector_qty: int | None, reserve_full: bool = False) -> None:
        pass

    def on_refresh_capture(
        self, path: Path, frame: np.ndarray, title: Match | None,
        refresh: Point | None, offer: Point | None,
    ) -> None:
        pass


def _pause(seconds: float, game: GameWindow | None = None) -> None:
    if game is not None:
        game.sleep(seconds)
    elif seconds > 0:
        sleep(seconds)


def inspect_frame(frame: np.ndarray) -> FrameOverlay:
    """Run full non-destructive recognition on a single frame for preview/diagnostics."""
    gold = read_gold(frame)
    title = find_shop_title(frame)
    if title is not None:
        return FrameOverlay(
            interface="shop",
            gold=gold,
            shop_title=title,
            offer=find_offer(frame, title),
            refresh=find_refresh(frame, title),
            market_entry=find_market_entry(frame),
        )
    slots = read_reserve(frame)
    if slots is not None:
        icon = find_projector(frame)
        qty = read_quantity(frame, projector_count_region(icon)) if icon is not None else None
        return FrameOverlay(
            interface="board",
            gold=gold,
            target=find_target(frame),
            market_entry=find_market_entry(frame),
            sell=find_sell(frame),
            slots=slots,
            projector=icon,
            projector_qty=qty,
            reserve_full=is_reserve_full(frame),
        )
    return FrameOverlay(
        interface="unknown",
        gold=gold,
        reserve_full=is_reserve_full(frame),
    )


def configure_file_logging(
    log_path: Path | None = None,
    *,
    with_console: bool = False,
    debug_file: bool = False,
) -> Path:
    path = log_path or DATA_DIR / "farm.log"
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03d+08:00 %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    formatter.converter = lambda timestamp: gmtime(timestamp + 8 * 3600)
    LOG.setLevel(logging.DEBUG)
    resolved = path.resolve()
    existing_file = next(
        (h for h in LOG.handlers if isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == resolved),
        None,
    )
    if existing_file is None:
        file_handler = RotatingFileHandler(
            path, maxBytes=_LOG_MAX_BYTES, backupCount=_LOG_BACKUP_COUNT, encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.DEBUG if debug_file else logging.INFO)
        LOG.addHandler(file_handler)
    else:
        existing_file.setLevel(logging.DEBUG if debug_file else logging.INFO)

    if with_console and not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in LOG.handlers
    ):
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        console.setLevel(logging.INFO)
        LOG.addHandler(console)
    return path


def set_file_log_debug(enabled: bool, log_path: Path | None = None) -> None:
    """Dynamically toggle DEBUG persistence on the rotating farm.log handler."""
    resolved = (log_path or DATA_DIR / "farm.log").resolve()
    target_level = logging.DEBUG if enabled else logging.INFO
    for handler in LOG.handlers:
        if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).resolve() == resolved:
            handler.setLevel(target_level)


def save_debug_frame(frame: np.ndarray | None, tag: str, *, enabled: bool = True) -> Path | None:
    """Save an offending frame to debug_captures/ for post-mortem troubleshooting (bounded to 30 files)."""
    if not enabled or frame is None or frame.size == 0:
        return None
    try:
        out_dir = DATA_DIR / "debug_captures"
        out_dir.mkdir(exist_ok=True)
        stamp = datetime.now(_TZ_UTC8).strftime("%Y%m%d_%H%M%S_%f")[:19]
        safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in tag)[:40]
        target = out_dir / f"{stamp}_{safe_tag}.png"
        ok, png = cv2.imencode(".png", frame)
        if ok:
            target.write_bytes(png.tobytes())
            # Prune oldest captures beyond the cap
            captures = sorted(out_dir.glob("*.png"), key=lambda p: p.stat().st_mtime)
            for old in captures[:-_MAX_DEBUG_CAPTURES]:
                try:
                    old.unlink()
                except OSError:
                    pass
            LOG.info("已保存异常现场截图：%s", target)
            return target
    except Exception:
        pass
    return None


def wait_for(
    game: GameWindow, read: Callable[[np.ndarray], T | None], action: str, timeout: float = 8,
    *, settle: float = 0, poll_interval: float = POLL_INTERVAL, require_new_frame: bool = False,
) -> tuple[np.ndarray, T]:
    started = game.active_monotonic()
    if settle:
        _pause(settle, game)
    checking = game.active_monotonic()
    deadline = checking + timeout
    capture_time = recognition_time = 0.0
    frames = 0
    last_seq: int | None = None
    while True:
        capture_started = game.active_monotonic()
        if require_new_frame:
            frame, seq = _capture_with_seq(
                game, after_seq=last_seq, fresh_timeout=max(0.05, poll_interval * 2),
            )
            if last_seq is not None and seq > 0 and seq == last_seq:
                now = game.active_monotonic()
                capture_time += max(0.0, now - capture_started)
                if now >= deadline:
                    raise WaitTimeout(f"等待{action}超时。")
                _pause(poll_interval, game)
                continue
            if seq > 0:
                last_seq = seq
        else:
            frame = game.frame()
        read_started = game.active_monotonic()
        result = read(frame)
        now = game.active_monotonic()
        frames += 1
        capture_time += max(0.0, read_started - capture_started)
        recognition_time += max(0.0, now - read_started)
        if result is not None or now >= deadline:
            LOG.debug("%s%s：总计 %.0f ms，动画等待 %.0f ms，截图 %.0f ms，识别 %.0f ms，轮询 %.0f ms，取样 %d 帧",
                      action, "就绪" if result is not None else "超时", max(0.0, now - started) * 1000,
                      max(0.0, checking - started) * 1000, capture_time * 1000, recognition_time * 1000,
                      max(0.0, now - checking - capture_time - recognition_time) * 1000, frames)
            if result is not None:
                return frame, result
            raise WaitTimeout(f"等待{action}超时。")
        _pause(poll_interval, game)


def read_interface(frame: np.ndarray) -> Interface | None:
    title = find_shop_title(frame)
    if title is not None:
        return title, None
    slots = read_reserve(frame)
    return (None, slots) if slots is not None else None


def set_market(
    game: GameWindow, *, opened: bool, config: FarmConfig | None = None, observer: FarmObserver | None = None,
) -> tuple[np.ndarray, Interface]:
    cfg = config or FarmConfig()
    action = "打开黑市" if opened else "退出黑市"
    if observer is not None:
        observer.on_phase("opening_market" if opened else "closing_market", f"正在{action}...")

    def read_action(view: np.ndarray) -> tuple[Interface, Point | None] | None:
        state = read_interface(view)
        if state is None:
            return None
        if state[0] is not None or not opened:
            return state, None
        entry = find_market_entry(view)
        return (state, entry) if entry is not None else None

    def read_destination(view: np.ndarray) -> Interface | None:
        state = read_interface(view)
        return state if state is not None and (state[0] is not None) == opened else None

    retries = 0
    while True:
        try:
            frame, (state, entry) = wait_for(
                game, read_action, f"{action}前的界面和入口", poll_interval=cfg.poll_interval,
            )
            if (state[0] is not None) == opened:
                return frame, state
            if entry is not None:
                LOG.info("正在点击黑市入口，客户区坐标 %s。", entry)
                game.click(entry)
            else:
                game.escape()
            return wait_for(
                game, read_destination, f"{action}后的界面", 3,
                settle=0 if opened else 0.35, poll_interval=cfg.poll_interval,
            )
        except WaitTimeout as exc:
            if retries == cfg.action_retries:
                raise
            retries += 1
            LOG.warning("%s 复查界面后重试%s（%s/%s）。", exc, action, retries, cfg.action_retries)


def _capture_with_seq(
    game: GameWindow, *, after_seq: int | None = None, fresh_timeout: float = 0.08,
) -> tuple[np.ndarray, int]:
    if hasattr(game, "frame_with_seq"):
        return game.frame_with_seq(after_seq=after_seq, fresh_timeout=fresh_timeout)
    return game.frame(), 0


def locate_market(
    game: GameWindow, action: str, stats: FarmStats, *,
    config: FarmConfig | None = None, observer: FarmObserver | None = None,
) -> tuple[int, Match, Point | None, Point | None, np.ndarray]:
    """Locate the shop title anchor, refresh button, initial gold, and any current offer."""
    cfg = config or FarmConfig()
    last_frame: np.ndarray | None = None

    def read_shop(view: np.ndarray) -> tuple[int, Match, Point | None, Point | None] | None:
        nonlocal last_frame
        last_frame = view
        gold = read_gold(view)
        if gold is None:
            return None
        title = find_shop_title(view)
        if title is None:
            return None
        if gold < PRICE:
            return gold, title, None, None
        button = find_refresh(view, title)
        if button is None:
            return None
        return gold, title, button, find_offer(view, title)

    try:
        frame, (gold, title, button, offer) = wait_for(
            game, read_shop, action, timeout=8, poll_interval=cfg.poll_interval,
        )
    except WaitTimeout:
        save_debug_frame(last_frame, f"market_timeout_{action}", enabled=cfg.save_error_screenshots)
        raise

    stats.record(gold, stage="buying")
    if observer is not None:
        observer.on_stats(stats)
        observer.on_frame(
            frame,
            FrameOverlay(
                interface="shop",
                gold=gold,
                shop_title=title,
                refresh=button,
                offer=offer,
            ),
        )
    return gold, title, button, offer, frame


def scan_shop_offer(
    game: GameWindow, title: Match, *, after_refresh: bool = False,
    after_seq: int | None = None, config: FarmConfig | None = None,
) -> tuple[Point | None, np.ndarray, bool]:
    """Use the first frame unless a possible Perfect Projector needs a fresh look."""
    cfg = config or FarmConfig()
    started = game.active_monotonic()
    if after_refresh and cfg.shop_refresh_settle > 0:
        _pause(cfg.shop_refresh_settle, game)

    while True:
        paused_before = game.paused_total_seconds
        first, seq = _capture_with_seq(game, after_seq=after_seq, fresh_timeout=0.06)
        first_at = game.active_monotonic()
        after_seq = seq if seq > 0 else None
        if game.paused_total_seconds != paused_before:
            continue
        if not is_shop_title_visible(first, title):
            return None, first, False

        offer, review = inspect_offer(first, title)
        if offer is not None or review == OfferReview.NONE:
            LOG.debug("黑市首帧扫描：%s，耗时 %.0f ms。",
                      "命中" if offer is not None else "无目标", (game.active_monotonic() - started) * 1000)
            return offer, first, True

        review_at = first_at + cfg.shop_sample_gap
        if after_refresh and review == OfferReview.PRICE_OBSCURED:
            # At an earlier phase a triangle can cover more of the digit than on the first frame.
            review_at = max(review_at, started + _SHOP_PRICE_REVIEW_AFTER_REFRESH)
        remaining_gap = review_at - game.active_monotonic()
        if remaining_gap > 0:
            _pause(remaining_gap, game)
        if game.paused_total_seconds != paused_before:
            continue
        second, seq2 = _capture_with_seq(game, after_seq=after_seq, fresh_timeout=0.04)
        if game.paused_total_seconds != paused_before:
            after_seq = seq2 if seq2 > 0 else None
            continue
        if after_seq is not None and seq2 == seq:
            LOG.debug("黑市首帧疑似，补帧时未收到新画面。")
            return None, first, True
        if not is_shop_title_visible(second, title):
            return None, second, False

        offer = find_offer(second, title)
        LOG.debug("黑市首帧%s，补帧%s，耗时 %.0f ms。",
                  "标价未确认" if review == OfferReview.PRICE_OBSCURED else "疑似",
                  "命中" if offer is not None else "未确认", (game.active_monotonic() - started) * 1000)
        return offer, second, True


def wait_for_purchase_gold(
    game: GameWindow, before: int, expected: int, *,
    after_seq: int | None = None, timeout: float = SHOP_BUY_CONFIRM_TIMEOUT,
    title: Match | None = None, pre_buy_fp: np.ndarray | None = None,
    config: FarmConfig | None = None,
) -> tuple[int, np.ndarray]:
    """Poll single frames until gold drops by PRICE (before - 9), with fast-fail on swallowed click / closed shop."""
    cfg = config or FarmConfig()
    started = game.active_monotonic()
    deadline = started + timeout
    next_seq = after_seq
    frames = 0
    last_frame: np.ndarray | None = None
    title_misses = 0
    title_miss_since: float | None = None
    while True:
        frame, seq = _capture_with_seq(game, after_seq=next_seq, fresh_timeout=0.06)
        next_seq = seq if seq > 0 else None
        last_frame = frame
        frames += 1
        gold = read_gold(frame)
        now = game.active_monotonic()
        if gold == expected:
            LOG.debug(
                "购买扣款确认：%d → %d，耗时 %.0f ms，单帧取样 %d 帧",
                before, gold, max(0.0, now - started) * 1000, frames,
            )
            return gold, frame
        if title is not None:
            if not is_shop_title_visible(frame, title):
                title_misses += 1
                if title_miss_since is None:
                    title_miss_since = now
                if title_misses >= 3 and (now - title_miss_since) >= 0.30:
                    save_debug_frame(
                        last_frame,
                        f"market_closed_during_buy_{before}",
                        enabled=cfg.save_error_screenshots,
                    )
                    raise WaitTimeout("购买确认期间黑市界面已关闭。")
            else:
                title_misses = 0
                title_miss_since = None
                if gold == before and pre_buy_fp is not None and (now - started) >= 1.8:
                    cur_fp = offers_fingerprint(frame, title)
                    if offers_diff(cur_fp, pre_buy_fp) < 2.0:
                        save_debug_frame(
                            last_frame,
                            f"market_click_swallowed_{before}",
                            enabled=cfg.save_error_screenshots,
                        )
                        raise WaitTimeout(f"购买点击后 1.8s 余额（{before}）与商品画面均无变化，疑似点击被吞。")
        if now >= deadline:
            save_debug_frame(
                last_frame,
                f"market_timeout_buy_{before}_to_{expected}",
                enabled=cfg.save_error_screenshots,
            )
            raise WaitTimeout(f"等待购买后金币从 {before} 降到 {expected}超时。")
        _pause(cfg.poll_interval, game)


def buy_until_low(
    game: GameWindow, stats: FarmStats, *, config: FarmConfig | None = None, observer: FarmObserver | None = None,
) -> None:
    cfg = config or FarmConfig()

    def relocate(action: str) -> tuple[int, Match, Point | None, Point | None, np.ndarray]:
        retries = 0
        while True:
            try:
                return locate_market(game, action, stats, config=cfg, observer=observer)
            except WaitTimeout as exc:
                if retries == cfg.action_retries:
                    raise
                retries += 1
                LOG.warning("%s 重新识别黑市（%s/%s）。", exc, retries, cfg.action_retries)

    effective_purchase_cap = cfg.max_purchases_per_round
    if cfg.run_mode != "buy_only":
        batch_purchase_cap = CYCLE_PROJECTOR_BATCH // stats.projectors_per_purchase
        effective_purchase_cap = (
            min(effective_purchase_cap, batch_purchase_cap) if effective_purchase_cap > 0 else batch_purchase_cap
        )
    stats.begin_round_buying(max_purchases=effective_purchase_cap)
    if observer is not None:
        observer.on_phase("shopping", "正在定位黑市与刷新按钮...")
    LOG.info("正在定位黑市商品栏和刷新按钮。")
    gold, title, button, first_offer, last_shop_frame = relocate("黑市商品栏和刷新按钮")
    LOG.info("黑市：当前金币 %s，已记录刷新按钮位置 %s。", gold, button)
    if button is None or gold < PRICE:
        return

    buy_retries = 0
    unexpected_gold_streak = 0
    vanished_streak = 0
    reopen_retries = 0
    after_refresh = False
    after_seq: int | None = None
    pending_offer: Point | None = first_offer

    def reached_limit() -> bool:
        if effective_purchase_cap > 0 and stats.round_purchases >= effective_purchase_cap:
            LOG.info(
                "本轮采购已达到上限（已购 %d 个投影仪，共 %d 次），剩余金币 %d，转入下一阶段。",
                stats.round_purchases * stats.projectors_per_purchase, stats.round_purchases, gold,
            )
            return True
        return False

    while button is not None and gold >= PRICE:
        if reached_limit():
            return

        if pending_offer is not None:
            offer: Point | None = pending_offer
            pending_offer = None
        else:
            offer, frame, in_shop = scan_shop_offer(
                game, title, after_refresh=after_refresh, after_seq=after_seq, config=cfg,
            )
            after_refresh = False
            after_seq = None
            if not in_shop:
                # If the shop modal closed unexpectedly back to the Lv.11 board, automatically re-open it.
                if read_reserve(frame) is not None and find_market_entry(frame) is not None:
                    if reopen_retries < cfg.action_retries:
                        reopen_retries += 1
                        LOG.warning("检测到黑市意外关闭并返回棋盘，自动重新打开黑市（%d/%d）。", reopen_retries, cfg.action_retries)
                        set_market(game, opened=True, config=cfg, observer=observer)
                    else:
                        save_debug_frame(frame, "market_closed_retries_exhausted", enabled=cfg.save_error_screenshots)
                        raise Stopped(f"黑市意外关闭超过 {cfg.action_retries} 次，已安全停止。")
                else:
                    LOG.warning("未检测到黑市标题，重新定位黑市与刷新按钮。")
                gold, title, button, pending_offer, last_shop_frame = relocate("黑市界面复查")
                continue

            last_shop_frame = frame
            if observer is not None:
                observer.on_frame(
                    frame,
                    FrameOverlay(
                        interface="shop",
                        gold=gold,
                        shop_title=title,
                        refresh=button,
                        offer=offer,
                    ),
                )

        if offer is not None:
            before = gold
            expected = before - PRICE
            if observer is not None:
                observer.on_phase("shopping", f"发现完美投影仪，正在购买（当前金币 {before:,}）")
            pre_buy_fp = offers_fingerprint(last_shop_frame, title) if last_shop_frame is not None else None
            game.click(offer, release_pause=cfg.shop_refresh_release_pause)
            try:
                gold, bought_frame = wait_for_purchase_gold(
                    game, before, expected,
                    after_seq=None,
                    title=title,
                    pre_buy_fp=pre_buy_fp,
                    config=cfg,
                )
            except WaitTimeout as exc:
                LOG.warning("%s 正在复查黑市余额和商品。", exc)
                # If shop closed unexpectedly mid-purchase, recover back into the market before relocating.
                chk_frame = game.frame()
                if find_shop_title(chk_frame) is None and read_reserve(chk_frame) is not None and find_market_entry(chk_frame) is not None:
                    if reopen_retries < cfg.action_retries:
                        reopen_retries += 1
                        LOG.warning("购买复查发现黑市已关闭，自动重新打开黑市（%d/%d）。", reopen_retries, cfg.action_retries)
                        set_market(game, opened=True, config=cfg, observer=observer)
                gold, title, button, recheck_offer, recheck_frame = relocate("购买超时后的黑市余额和商品")
                last_shop_frame = recheck_frame
                if gold != expected:
                    if gold == before:
                        if recheck_offer is None:
                            vanished_streak += 1
                            save_debug_frame(
                                recheck_frame,
                                "buy_offer_vanished",
                                enabled=cfg.save_error_screenshots,
                            )
                            if vanished_streak >= 3:
                                raise Stopped(
                                    f"{exc} 连续 {vanished_streak} 次复查余额未变且未识别到完美投影仪，已安全停止。"
                                ) from exc
                            LOG.warning(
                                "%s 复查余额仍为 %d 且货架无完美投影仪（疑似特效误触或已刷新，%d/3），忽略本次并继续刷新。",
                                exc, gold, vanished_streak,
                            )
                            buy_retries = 0
                            pending_offer = None
                            if button is None or gold < PRICE:
                                return
                            # Safe state: fall through to click refresh.
                        else:
                            if buy_retries == cfg.action_retries:
                                save_debug_frame(
                                    recheck_frame,
                                    "buy_retries_exhausted",
                                    enabled=cfg.save_error_screenshots,
                                )
                                raise Stopped(f"购买重试 {cfg.action_retries} 次后仍未确认扣款。") from exc
                            buy_retries += 1
                            pending_offer = recheck_offer
                            LOG.warning("余额未变，按最新商品位置重试购买（%s/%s）。", buy_retries, cfg.action_retries)
                            continue
                    else:
                        # Gold changed to an unexpected value (e.g. double debit, rebate, or rare misbuy).
                        save_debug_frame(
                            recheck_frame,
                            f"buy_gold_mismatch_{before}_to_{gold}",
                            enabled=cfg.save_error_screenshots,
                        )
                        delta = before - gold
                        if 0 < delta <= PRICE * 3 and delta % PRICE == 0:
                            count = delta // PRICE
                            LOG.warning("复查金币 %d → %d（扣款 %d = %d 次购买），同步记录并继续。", before, gold, delta, count)
                            for _ in range(count):
                                stats.record_purchase(gold, cost=PRICE)
                            if observer is not None:
                                observer.on_stats(stats)
                            buy_retries = 0
                            unexpected_gold_streak = 0
                            vanished_streak = 0
                            reopen_retries = 0
                            if reached_limit() or button is None or gold < PRICE:
                                return
                        else:
                            unexpected_gold_streak += 1
                            stats.record(gold, stage="any")
                            if observer is not None:
                                observer.on_stats(stats)
                            if unexpected_gold_streak >= 2:
                                raise Stopped(
                                    f"{exc} 连续 {unexpected_gold_streak} 次复查金币异常（{before} → {gold}，预期 {expected}），已安全停止。"
                                ) from exc
                            LOG.warning(
                                "购买后余额异常（%d → %d，预期 %d，差值 %+d），已保存现场截图并同步余额继续运行。",
                                before, gold, expected, gold - before,
                            )
                            buy_retries = 0
                            pending_offer = recheck_offer
                            continue
                else:
                    buy_retries = 0
                    unexpected_gold_streak = 0
                    vanished_streak = 0
                    reopen_retries = 0
                    stats.record_purchase(gold, cost=before - gold)
                    if observer is not None:
                        observer.on_stats(stats)
                    stats.log_purchase(gold)
                    if reached_limit() or button is None or gold < PRICE:
                        return
            else:
                buy_retries = 0
                unexpected_gold_streak = 0
                vanished_streak = 0
                reopen_retries = 0
                last_shop_frame = bought_frame
                stats.record_purchase(gold, cost=before - gold)
                if observer is not None:
                    observer.on_stats(stats)
                    observer.on_frame(
                        bought_frame,
                        FrameOverlay(
                            interface="shop",
                            gold=gold,
                            shop_title=title,
                            refresh=button,
                            offer=None,
                        ),
                    )
                stats.log_purchase(gold)
                if reached_limit() or gold < PRICE:
                    return

        # Either no offer was found or the offer was just bought: click the cached refresh button.
        assert button is not None
        stats.refreshes += 1
        if observer is not None:
            observer.on_phase("shopping", f"刷新黑市商品（累计刷新 {stats.refreshes} 次 · 余额 {gold:,}）")
            observer.on_stats(stats)
        game.click(button, release_pause=cfg.shop_refresh_release_pause)
        post_click_seq = getattr(game, "latest_frame_seq", 0)
        after_refresh = True
        after_seq = post_click_seq if post_click_seq > 0 else None


def capture_refresh(
    game: GameWindow, shop_open: bool, *, config: FarmConfig | None = None, observer: FarmObserver | None = None,
) -> Path:
    cfg = config or FarmConfig()
    if not shop_open:
        set_market(game, opened=True, config=cfg, observer=observer)

    def refresh_button(view: np.ndarray) -> Point | None:
        title = find_shop_title(view)
        return find_refresh(view, title) if title is not None else None

    if observer is not None:
        observer.on_phase("shopping", "正在定位刷新按钮并抓取首帧...")
    _, button = wait_for(game, refresh_button, "黑市刷新按钮", poll_interval=cfg.poll_interval)
    game.click(button, release_pause=cfg.shop_refresh_release_pause)
    started = game.active_monotonic()
    _pause(cfg.shop_refresh_settle, game)
    snapshot = game.frame()
    elapsed = max(0.0, game.active_monotonic() - started) * 1000
    path = DATA_DIR / "refresh-after.png"
    encoded, png = cv2.imencode(".png", snapshot)
    if not encoded:
        raise Stopped("无法将刷新后的画面编码成 PNG。")
    path.write_bytes(png.tobytes())
    LOG.info("已保存刷新后的首帧：%s（点击返回后约 %.0f ms）。", path, elapsed)

    title = find_shop_title(snapshot)
    refresh = find_refresh(snapshot, title) if title is not None else None
    offer, review = inspect_offer(snapshot, title) if title is not None else (None, OfferReview.NONE)
    if title is None:
        LOG.info("这张截图未识别到黑市标题。")
    else:
        LOG.info("截图识别：刷新按钮 %s；完美投影仪 %s。", refresh, "疑似，尚未确认" if review else offer)
    if observer is not None:
        observer.on_refresh_capture(path, snapshot, title, refresh, offer)
        observer.on_frame(
            snapshot,
            FrameOverlay(
                interface="shop" if title is not None else "unknown",
                gold=read_gold(snapshot),
                shop_title=title,
                refresh=refresh,
                offer=offer,
            ),
        )
    return path


def _read_reserve_fast(
    frame: np.ndarray, layout: ReserveLayout | None,
) -> tuple[tuple[Slot, ...] | None, ReserveLayout | None]:
    """Read the 9 reserve slots using cached coordinates when available, falling back to full anchor search."""
    if layout is not None:
        slots = read_reserve_slots(frame, layout)
        if slots is not None:
            return slots, layout
    found = locate_reserve_layout(frame)
    if found is not None:
        return found[1], found[0]
    # Compatibility fallback if read_reserve is patched directly in tests without locate_reserve_layout.
    return read_reserve(frame), layout


def _recheck_after_copy(
    game: GameWindow, previous: Match | None, layout: ReserveLayout | None, cfg: FarmConfig,
) -> tuple[np.ndarray, bool, tuple[Slot, ...] | None, Match | None, ReserveLayout | None]:
    """Wait up to projector_recheck_pause while sampling for the full-bench toast; never fabricate toast_full from bench."""
    total_wait = max(0.0, cfg.projector_recheck_pause)
    step = min(0.06, total_wait) if total_wait > 0 else 0.0
    elapsed = 0.0
    frame: np.ndarray | None = None
    toast_full = False

    while True:
        seq_before = getattr(game, "latest_frame_seq", 0)
        wait_now = min(step, max(0.0, total_wait - elapsed)) if total_wait > 0 else 0.0
        if wait_now > 0:
            _pause(wait_now, game)
            elapsed += wait_now
        frame, _ = _capture_with_seq(game, after_seq=seq_before if seq_before > 0 else None, fresh_timeout=0.06)
        if is_reserve_full(frame):
            toast_full = True
            break
        if total_wait <= 0 or elapsed >= total_wait - 1e-6:
            break

    assert frame is not None
    bench, layout = _read_reserve_fast(frame, layout)
    icon = None if toast_full else find_projector(frame, previous=previous)
    return frame, toast_full, bench, icon, layout


def confirm_reserve_full(
    game: GameWindow,
    layout: ReserveLayout | None,
    cfg: FarmConfig,
    observer: FarmObserver | None = None,
) -> tuple[bool, np.ndarray, tuple[Slot, ...], ReserveLayout | None]:
    """Single-frame poll at cfg.sell_full_check_interval; require cfg.sell_full_check_rounds consecutive 9/9 reads.

    To avoid bouncing back into copy drags on a single-frame merge/animation flicker, require 2 consecutive
    sub-full readings (with no full-bench toast visible) before concluding a bench slot genuinely freed up.
    Bounded by an overall timeout so alternating 8/9 & 9/9 frames can never cause an infinite loop.
    """
    interval = max(0.05, cfg.sell_full_check_interval)
    open_recheck_gap = min(0.25, interval)
    rounds = max(1, int(cfg.sell_full_check_rounds))
    started = game.active_monotonic()
    max_wait = max(12.0, interval * rounds * 5.0)
    full_streak = 0
    open_streak = 0
    unreadable = 0
    max_unreadable = max(4, rounds * 3)
    last_frame: np.ndarray | None = None
    last_slots: tuple[Slot, ...] | None = None
    while True:
        seq_before = getattr(game, "latest_frame_seq", 0)
        _pause(open_recheck_gap if open_streak > 0 else interval, game)
        frame, _ = _capture_with_seq(game, after_seq=seq_before if seq_before > 0 else None, fresh_timeout=0.08)
        slots, layout = _read_reserve_fast(frame, layout)
        if slots is None:
            full_streak = 0
            open_streak = 0
            unreadable += 1
            if (game.active_monotonic() - started) >= max_wait:
                if last_slots is not None and last_frame is not None:
                    occ = sum(s.occupied for s in last_slots)
                    LOG.warning("满席 9/9 复检达到总超时上限（%.1fs），按最近有效状态 %d/%d 结束等待。", max_wait, occ, len(last_slots))
                    return occ == len(last_slots), last_frame, last_slots, layout
                raise WaitTimeout(f"满席 9/9 复检达到总超时上限（{max_wait:.1f}s），无法读取待售行。")
            if unreadable >= max_unreadable:
                def read_clear(view: np.ndarray) -> tuple[Slot, ...] | None:
                    nonlocal layout
                    res, layout = _read_reserve_fast(view, layout)
                    return res

                frame, slots = wait_for(game, read_clear, "满席确认时的待售行", poll_interval=cfg.poll_interval)
                unreadable = 0
            else:
                continue
        unreadable = 0
        last_frame = frame
        last_slots = slots
        occupied = sum(s.occupied for s in slots)
        if observer is not None:
            observer.on_board(slots, None, occupied == len(slots))
        if occupied == len(slots):
            open_streak = 0
            full_streak += 1
            LOG.info("满席 9/9 复检通过（%d/%d 轮）。", full_streak, rounds)
            if full_streak >= rounds:
                return True, frame, slots, layout
        else:
            full_streak = 0
            if is_reserve_full(frame):
                open_streak = 0
                LOG.debug("满席复检读到 %d/%d 但仍见满席弹窗，保持满席等待。", occupied, len(slots))
            else:
                open_streak += 1
                if open_streak >= 2:
                    LOG.info("满席复检连续确认备战席空出（%d/%d），结束满席等待。", occupied, len(slots))
                    return False, frame, slots, layout
                LOG.debug("满席复检单帧见空位（%d/%d），二次复核中以防动画闪烁。", occupied, len(slots))
        if (game.active_monotonic() - started) >= max_wait:
            LOG.warning("满席 9/9 复检达到总超时上限（%.1fs），按当前状态 %d/%d 结束等待。", max_wait, occupied, len(slots))
            return occupied == len(slots), frame, slots, layout


def _drag_game(
    game: GameWindow,
    start: Point,
    finish: Point | Callable[[], Point],
    *,
    lift_for_sell: bool = False,
    park_after: bool = True,
    slow: bool = False,
) -> bool:
    """Invoke game.drag with adaptive slow backoff while staying compatible with custom mocks."""
    if slow:
        try:
            return game.drag(start, finish, lift_for_sell=lift_for_sell, park_after=park_after, slow=True)
        except TypeError:
            pass
    return game.drag(start, finish, lift_for_sell=lift_for_sell, park_after=park_after)


def _wait_for_board_projector(
    game: GameWindow,
    frame: np.ndarray,
    layout: ReserveLayout | None,
    *,
    timeout: float,
    poll_step: float = 0.08,
) -> tuple[np.ndarray, Match | None, tuple[Slot, ...] | None, ReserveLayout | None]:
    """Resample fresh frames while a projector may be temporarily obscured."""
    icon = find_projector(frame)
    if icon is not None or timeout <= 0:
        return frame, icon, None, layout
    started = game.active_monotonic()
    deadline = started + timeout
    cur_frame = frame
    cur_slots: tuple[Slot, ...] | None = None
    last_seq = getattr(game, "latest_frame_seq", 0)
    while game.active_monotonic() < deadline:
        _pause(poll_step, game)
        cur_frame, seq = _capture_with_seq(
            game, after_seq=last_seq if last_seq > 0 else None, fresh_timeout=0.06,
        )
        if seq > 0:
            last_seq = seq
        icon = find_projector(cur_frame)
        if icon is not None:
            cur_slots, layout = _read_reserve_fast(cur_frame, layout)
            LOG.info("重新识别到背包投影仪（耗时 %.0f ms）。", max(0.0, game.active_monotonic() - started) * 1000)
            return cur_frame, icon, cur_slots, layout
    return cur_frame, None, cur_slots, layout


def _read_sell_batch_checkpoint(
    game: GameWindow,
    frame: np.ndarray,
    stats: FarmStats,
    cfg: FarmConfig,
    *,
    sold_in_batch: int,
    read_stock: Callable[[np.ndarray, Match], int | None],
) -> tuple[np.ndarray, Match | None, int | None, int | None]:
    """Read projector stock and settled post-sell gold at a clean 0/9 bench boundary."""
    icon = find_projector(frame)
    rem_qty = read_stock(frame, icon) if icon is not None else 0
    batch_gold = read_gold(frame)
    prev_gold = stats.current_gold

    need_gold = (batch_gold is None) or (
        prev_gold is not None and (batch_gold < prev_gold or (sold_in_batch > 0 and batch_gold <= prev_gold))
    )
    need_icon = icon is None and (stats.round_remaining_projectors or 0) > 5
    if not need_gold and not need_icon:
        return frame, icon, rem_qty, batch_gold

    started = game.active_monotonic()
    deadline = started + _SELL_BATCH_GOLD_TIMEOUT
    step = max(0.06, cfg.poll_interval)
    last_seq = getattr(game, "latest_frame_seq", 0)
    confirmed_gold: int | None = (
        batch_gold
        if batch_gold is not None and (prev_gold is None or (batch_gold > prev_gold if sold_in_batch > 0 else batch_gold >= prev_gold))
        else None
    )
    stable_gold_hits = 1 if confirmed_gold is not None else 0

    while game.active_monotonic() < deadline:
        _pause(step, game)
        frame, seq = _capture_with_seq(
            game, after_seq=last_seq if last_seq > 0 else None, fresh_timeout=0.06,
        )
        if seq > 0:
            last_seq = seq
        if icon is None or rem_qty is None:
            icon = find_projector(frame)
            rem_qty = read_stock(frame, icon) if icon is not None else 0
        need_icon = icon is None and (stats.round_remaining_projectors or 0) > 5

        g_now = read_gold(frame)
        if g_now is not None and (
            prev_gold is None or (g_now > prev_gold if sold_in_batch > 0 else g_now >= prev_gold)
        ):
            if confirmed_gold is not None and g_now == confirmed_gold:
                stable_gold_hits += 1
            elif confirmed_gold is None or g_now > confirmed_gold:
                confirmed_gold = g_now
                stable_gold_hits = 1
        elif g_now is not None and confirmed_gold is None and prev_gold is not None and g_now >= prev_gold:
            batch_gold = g_now

        if confirmed_gold is not None and stable_gold_hits >= 2 and not need_icon:
            break

    if confirmed_gold is not None:
        batch_gold = confirmed_gold
    return frame, icon, rem_qty, batch_gold


def copy_and_sell(
    game: GameWindow, frame: np.ndarray, slots: tuple[Slot, ...], target: Point | None, stats: FarmStats,
    *, config: FarmConfig | None = None, observer: FarmObserver | None = None,
    board_cache: dict[str, object] | None = None,
) -> bool:
    """Run copy & sell loop until projectors and bench are exhausted or target_gold is reached.

    Returns True if the gold target was reached before the end of a round without new purchases.
    """
    cfg = config or FarmConfig()
    stats.begin_round_selling(initial_occupied=sum(slot.occupied for slot in slots))

    layout: ReserveLayout | None = None
    sell_point: Point | None = None
    if board_cache is not None:
        cached_layout = board_cache.get("reserve_layout")
        if isinstance(cached_layout, ReserveLayout):
            layout = cached_layout
        cached_sell = board_cache.get("sell_point")
        if isinstance(cached_sell, tuple) and len(cached_sell) == 2:
            sell_point = cached_sell

    if layout is None:
        located = locate_reserve_layout(frame)
        if located is not None:
            layout, slots = located

    def sync_cache() -> None:
        if board_cache is not None:
            board_cache["reserve_layout"] = layout
            board_cache["sell_point"] = sell_point

    def locate_sell_once() -> Point:
        nonlocal sell_point
        _, pt = wait_for(game, find_sell, "左侧出售区", cfg.sell_panel_timeout, poll_interval=cfg.poll_interval)
        sell_point = pt
        LOG.info("左侧出售区已定位，后续沿用客户区坐标 %s。", pt)
        return pt

    def read_bench(view: np.ndarray) -> tuple[Slot, ...] | None:
        nonlocal layout
        res, layout = _read_reserve_fast(view, layout)
        return res

    def read_post_sell(view: np.ndarray) -> tuple[Slot, ...] | None:
        if find_sell(view) is not None:
            return None
        return read_bench(view)

    icon = find_projector(frame)
    if icon is None and stats.round_purchases > 0:
        # Right after ESC closes the black-market modal, the bottom bench becomes visible 1-2 frames
        # before the modal border finishes fading off the top-right backpack. Wait for it to clear!
        frame, icon, fresh_slots, layout = _wait_for_board_projector(
            game, frame, layout, timeout=2.5, poll_step=0.08,
        )
        if fresh_slots is not None:
            slots = fresh_slots
        if icon is None:
            save_debug_frame(frame, "board_missing_projectors_after_buy", enabled=cfg.save_error_screenshots)
            raise Stopped(
                f"本轮已在黑市购买 {stats.round_purchases} 次投影仪，但返回棋盘后 2.5s 内未检测到背包投影仪，已安全停止以防误结算。"
            )
    if icon is not None and target is None:
        if observer is not None:
            observer.on_phase("locating_target", "正在定位棋盘上的复制目标角色...")
        _, target = wait_for(game, find_target, "要复制的红色角色", poll_interval=cfg.poll_interval)
        LOG.info("复制目标已定位，后续沿用游戏客户区坐标 %s。", target)

    sold_in_batch = 0  # Includes single sales since the last empty-bench checkpoint.
    copies_in_batch = 0
    sell_interval = cfg.copy_sell_interval
    copies_until_single_sale = sell_interval
    single_sale_attempts = 0
    max_single_sale_attempts = 3
    last_checked_qty: int | None = None
    unconfirmed_copy_drags = 0

    def read_stock(view: np.ndarray, projector: Match) -> int | None:
        remaining = read_quantity(view, projector_count_region(projector))
        if remaining is None:
            return None
        if last_checked_qty is None:
            if not unconfirmed_copy_drags and stats.round_known_opening_projectors == 0:
                purchased = stats.round_purchases * stats.projectors_per_purchase
                # Another whole bundle size would change the count by at least one per purchase.
                if 0 < purchased - remaining < stats.round_purchases:
                    return purchased
            return remaining
        minimum = max(0, last_checked_qty - unconfirmed_copy_drags)
        if minimum <= remaining <= last_checked_qty:
            return remaining
        if remaining > last_checked_qty:
            return None
        # OCR can drop leading digits. Restore them only when one possible count ends with this suffix.
        place = 10 ** len(str(remaining))
        candidate = last_checked_qty - (last_checked_qty - remaining) % place
        return candidate if candidate >= minimum > candidate - place else None

    def confirm_copy_quantity(remaining: int) -> None:
        nonlocal copies_in_batch, copies_until_single_sale, last_checked_qty, unconfirmed_copy_drags
        if last_checked_qty is None:
            unconfirmed_copy_drags = 0
        elif remaining < last_checked_qty:
            consumed = last_checked_qty - remaining
            unconfirmed_copy_drags -= consumed
            copies_in_batch += consumed
            copies_until_single_sale -= consumed
            for _ in range(consumed):
                stats.note_copy_drag(consumed_before_anchor=not stats.round_sell_anchored)
        last_checked_qty = remaining
        stats.anchor_board_projectors(remaining)

    def confirm_empty_quantity() -> None:
        if last_checked_qty is not None and last_checked_qty > unconfirmed_copy_drags:
            raise Stopped(
                f"复查未检测到背包投影仪，但上次确认剩余 {last_checked_qty} 个，之后仅拖放 {unconfirmed_copy_drags} 次，无法确认用尽。"
            )
        if last_checked_qty is None and unconfirmed_copy_drags:
            stats.note_copy_drag(consumed_before_anchor=True)
        confirm_copy_quantity(0)

    while True:
        started_copying = icon is not None
        full = False
        force_sell = False
        batch_sell_due = False
        emptied_by_single_sale = False
        copy_retries = 0
        quantity = read_stock(frame, icon) if icon is not None else None
        if quantity is not None:
            confirm_copy_quantity(quantity)
        quantity = last_checked_qty
        if observer is not None:
            observer.on_board(slots, quantity, False)
            observer.on_stats(stats)
            observer.on_frame(
                frame,
                FrameOverlay(
                    interface="board",
                    gold=stats.current_gold,
                    target=target,
                    slots=slots,
                    projector=icon,
                    projector_qty=quantity,
                    reserve_full=False,
                ),
            )

        if icon is not None:
            if target is None:
                _, target = wait_for(game, find_target, "要复制的红色角色", poll_interval=cfg.poll_interval)
                LOG.info("复制目标已定位，后续沿用游戏客户区坐标 %s。", target)
            if observer is not None:
                observer.on_phase("copying", f"正在连续复制目标角色（背包投影仪 {quantity or '未知'} 个）")
            LOG.info("投影仪数量 %s，开始连续复制（缓存图标坐标 %s）。", quantity or "未识别", icon.center)

            drags_since_ui = 0
            drags_since_qty = 0
            stagnant_drags = 0
            while icon is not None:
                if copies_in_batch >= cfg.copy_batch_sell_interval and last_checked_qty != 0:
                    batch_sell_due = True
                    break
                if sell_interval > 0 and copies_until_single_sale <= 0 and last_checked_qty != 0:
                    if single_sale_attempts == 0:
                        LOG.info("达到 %d 次复制间隔，触发备战席单卖。", sell_interval)
                    single_sale_attempts += 1
                    # Another attempt needs new evidence that a projector was consumed.
                    copies_until_single_sale = 1
                    bench, layout = _read_reserve_fast(frame, layout)
                    occupied_indices = []
                    failure = "席位读不清（可能正在合星）"
                    if bench is not None:
                        slots = bench
                        occupied_indices = [idx for idx, slot in enumerate(slots) if slot.occupied]
                        failure = "备战席满员" if occupied_indices else "备战席为空"
                    # A full bench still uses the existing toast and stalled-copy checks.
                    if 0 < len(occupied_indices) < len(slots):
                        leftmost = occupied_indices[0]  # Reserve slots are read left to right.
                        gold_before = read_gold(frame)
                        if observer is not None:
                            observer.on_phase("selling", "复制期间尝试出售备战席最左侧角色")
                        try:
                            finish = sell_point if sell_point is not None else locate_sell_once
                            dragged = _drag_game(game, slots[leftmost].point, finish, lift_for_sell=True, park_after=False)
                        except WaitTimeout:
                            dragged = False
                        sell_seq = getattr(game, "latest_frame_seq", 0)
                        game.park()
                        failure = "拖售未完成"
                        if dragged:
                            failure = "拖售结果无法确认"
                            occupied_after: int | None = None
                            gold: int | None = None
                            previous_gold: int | None = None
                            for settle in (_SELL_BATCH_SETTLE, 0.05):
                                _pause(settle, game)
                                frame, seq = _capture_with_seq(
                                    game, after_seq=sell_seq or None, fresh_timeout=0.06,
                                )
                                if sell_seq > 0 and seq <= sell_seq:
                                    continue
                                after = read_post_sell(frame)
                                occupied_after = None
                                if after is not None:
                                    slots = after
                                    occupied_after = sum(slot.occupied for slot in after)
                                gold = read_gold(frame)
                                slot_sold = (
                                    after is not None and not after[leftmost].occupied
                                    and occupied_after == len(occupied_indices) - 1
                                )
                                # Merging doesn't pay gold. Use the accepted balance to reject a
                                # truncated pre-drag read, and require two fresh post-drag reads.
                                gold_rose = (
                                    seq > sell_seq and gold_before is not None and gold_before == stats.current_gold
                                    and gold is not None and gold == previous_gold and 0 < gold - gold_before <= 600
                                )
                                if slot_sold or gold_rose:
                                    failure = None
                                    break
                                sell_seq = seq
                                previous_gold = gold

                            if failure is None:
                                stats.sales += 1
                                sold_in_batch += 1
                                emptied_by_single_sale = occupied_after == 0
                                # Only an empty bench settles a batch; keep other balance reads guarded.
                                if not emptied_by_single_sale and gold is not None:
                                    stats.record(gold, stage="selling")
                                LOG.info(
                                    "复制期间出售最左侧角色 1 位（%s）。",
                                    f"待售行剩余 {occupied_after} 位" if occupied_after is not None else "待售行待读",
                                )
                            elif occupied_after is not None and slots[leftmost].occupied:
                                sell_point = None
                        if observer is not None:
                            observer.on_board(slots, last_checked_qty, False)
                            observer.on_stats(stats)
                            if not emptied_by_single_sale:
                                observer.on_phase("copying", f"继续复制目标角色（背包投影仪 {last_checked_qty or '未知'} 个）")

                    retry_single_sale = failure is not None and single_sale_attempts < max_single_sale_attempts
                    if failure is not None:
                        LOG.info(
                            "复制期间单卖未确认：%s（%d/%d），%s。",
                            failure, single_sale_attempts, max_single_sale_attempts,
                            "下次确认复制后重试" if retry_single_sale else "等待下个复制间隔",
                        )
                    if not retry_single_sale:
                        copies_until_single_sale = sell_interval
                        single_sale_attempts = 0
                    if emptied_by_single_sale:
                        break

                dragged = _drag_game(game, icon.center, target, park_after=False)
                # An interrupted release can still reach the target; stock confirms whether it did.
                unconfirmed_copy_drags += 1
                post_drag_seq = getattr(game, "latest_frame_seq", 0)
                if not dragged:
                    game.park()
                    frame, _ = _capture_with_seq(
                        game, after_seq=post_drag_seq if post_drag_seq > 0 else None, fresh_timeout=0.08,
                    )
                    full = is_reserve_full(frame)
                    found = None if full else find_projector(frame, previous=icon)
                    remaining = read_stock(frame, found) if found is not None else None
                    if remaining is not None and (last_checked_qty is None or remaining < last_checked_qty):
                        confirm_copy_quantity(remaining)
                        stagnant_drags = 0
                        drags_since_qty = 0
                    if observer is not None:
                        observer.on_board(slots, last_checked_qty, full)
                        observer.on_stats(stats)
                    icon = found
                    if icon is None or full:
                        break
                    continue

                if cfg.copy_animation_pause > 0:
                    _pause(cfg.copy_animation_pause, game)
                frame, _ = _capture_with_seq(
                    game, after_seq=post_drag_seq if post_drag_seq > 0 else None, fresh_timeout=0.06,
                )
                full = is_reserve_full(frame)
                if full:
                    if observer is not None:
                        observer.on_board(slots, last_checked_qty, True)
                        observer.on_stats(stats)
                    break

                # Fast local check (~0.3 ms) that the cached projector icon is still present.
                found = find_projector(frame, previous=icon, local_only=True)
                if found is None:
                    found = find_projector(frame)
                if found is None:
                    icon = None
                    break

                icon = found
                drags_since_ui += 1
                drags_since_qty += 1

                # Fast (~0.5 ms) per-drag quantity check catches full-bench stalls immediately instead of
                # continuing to drag projectors repeatedly after the bench is already full.
                remaining = read_stock(frame, icon)
                if remaining is not None:
                    drags_since_qty = 0
                    if last_checked_qty is None or remaining < last_checked_qty:
                        confirm_copy_quantity(remaining)
                        stagnant_drags = 0
                        copy_retries = 0
                        if observer is not None and (drags_since_ui >= _COPY_QTY_CHECK_INTERVAL or remaining <= 3):
                            drags_since_ui = 0
                            observer.on_board(slots, remaining, False)
                            observer.on_stats(stats)
                            observer.on_frame(
                                frame,
                                FrameOverlay(
                                    interface="board",
                                    gold=stats.current_gold,
                                    target=target,
                                    slots=slots,
                                    projector=icon,
                                    projector_qty=remaining,
                                    reserve_full=False,
                                ),
                            )
                    elif remaining == last_checked_qty:
                        # Drag did not consume a projector: probe briefly for a delayed full-bench toast
                        # before allowing another projector drag.
                        probe_step = min(0.06, max(0.03, cfg.copy_animation_pause * 0.6))
                        consumed = False
                        for _ in range(2):
                            probe_seq = getattr(game, "latest_frame_seq", 0)
                            _pause(probe_step, game)
                            probe_frame, _ = _capture_with_seq(
                                game, after_seq=probe_seq if probe_seq > 0 else None, fresh_timeout=0.05,
                            )
                            if is_reserve_full(probe_frame):
                                frame = probe_frame
                                full = True
                                break
                            probe_qty = read_stock(probe_frame, icon)
                            if probe_qty is not None and probe_qty < last_checked_qty:
                                frame = probe_frame
                                confirm_copy_quantity(probe_qty)
                                stagnant_drags = 0
                                copy_retries = 0
                                consumed = True
                                break
                        if full:
                            if observer is not None:
                                observer.on_board(slots, last_checked_qty, True)
                                observer.on_stats(stats)
                            break
                        if consumed:
                            continue

                        stagnant_drags += 1
                        if stagnant_drags >= _COPY_STAGNANT_RECHECK_DRAGS:
                            game.park()
                            frame, full, bench, icon, layout = _recheck_after_copy(game, icon, layout, cfg)
                            if full or icon is None:
                                if bench is not None:
                                    slots = bench
                                break
                            remaining = read_stock(frame, icon)
                            if remaining == last_checked_qty:
                                unconfirmed_copy_drags = 0
                                # If bench stays 9/9 full across a retry with no toast, enter sell directly
                                # instead of burning all remaining retries on empty drags.
                                fast_full_threshold = min(1, cfg.action_retries)
                                if (
                                    copy_retries >= fast_full_threshold
                                    and bench is not None
                                    and len(bench) > 0
                                    and all(s.occupied for s in bench)
                                ):
                                    LOG.warning(
                                        "复制重试 %d 次后投影仪数量仍为 %d 且备战席已 %d/%d 满员（未识别到满席弹窗），直接转入出售。",
                                        copy_retries, last_checked_qty, len(bench), len(bench),
                                    )
                                    slots = bench
                                    force_sell = True
                                    break
                                if copy_retries == cfg.action_retries:
                                    save_debug_frame(
                                        frame, f"copy_stuck_qty_{last_checked_qty}", enabled=cfg.save_error_screenshots,
                                    )
                                    raise Stopped(
                                        f"复制重试 {cfg.action_retries} 次后投影仪数量仍为 {last_checked_qty}，未识别到满席提示。"
                                    )
                                copy_retries += 1
                                stagnant_drags = 0
                                _, target = wait_for(game, find_target, "复制重试前的角色位置", poll_interval=cfg.poll_interval)
                                LOG.warning("投影仪数量未变，按最新角色位置以标准速度重试复制（%s/%s）。", copy_retries, cfg.action_retries)
                                continue
                            if remaining is not None:
                                confirm_copy_quantity(remaining)
                                stagnant_drags = 0
                                copy_retries = 0
                elif drags_since_qty >= _COPY_QTY_CHECK_INTERVAL:
                    game.park()
                    frame, full, bench, icon, layout = _recheck_after_copy(game, icon, layout, cfg)
                    drags_since_qty = 0
                    if full or icon is None:
                        if bench is not None:
                            slots = bench
                        break
                    remaining = read_stock(frame, icon)
                    if remaining is not None and (last_checked_qty is None or remaining < last_checked_qty):
                        confirm_copy_quantity(remaining)
                        stagnant_drags = 0
                        copy_retries = 0

            game.park()

        if started_copying and not emptied_by_single_sale:
            if batch_sell_due:
                LOG.info("本批确认消耗 %d 个投影仪，主动批量出售备战席。", copies_in_batch)
                frame, slots = wait_for(game, read_bench, "主动批量出售前的待售行", poll_interval=cfg.poll_interval)
            elif not full and not force_sell:
                frame, full, bench, icon, layout = _recheck_after_copy(game, None, layout, cfg)
                if (
                    not full and icon is None
                    and last_checked_qty is not None and last_checked_qty > unconfirmed_copy_drags
                ):
                    frame, icon, fresh_slots, layout = _wait_for_board_projector(
                        game, frame, layout, timeout=2.5,
                    )
                    if icon is None:
                        confirm_empty_quantity()
                    if fresh_slots is not None:
                        slots = fresh_slots
                if not full and icon is not None:
                    LOG.info("复查找到投影仪，继续复制。")
                    continue
                if not full:
                    if bench is not None:
                        slots = bench
                    else:
                        frame, slots = wait_for(
                            game, read_bench, "出售前的待售行", poll_interval=cfg.poll_interval,
                        )

            if full:
                rounds = max(1, int(cfg.sell_full_check_rounds))
                interval = max(0.05, cfg.sell_full_check_interval)
                LOG.info("识别到满席弹窗，停止复制并开始 9/9 满员确认（每 %.2fs 检测，需连续 %d 轮）。", interval, rounds)
                if observer is not None:
                    observer.on_phase("selling", f"满席确认中（每 {interval:.2f}s 检测 9/9，共 {rounds} 轮）...")
                confirmed_full, frame, slots, layout = confirm_reserve_full(game, layout, cfg, observer=observer)
                if not confirmed_full:
                    icon = find_projector(frame)
                    if icon is not None:
                        LOG.info("备战席已腾出空位且背包仍有投影仪，继续复制。")
                        continue
                    LOG.info("备战席有空位且未检测到背包投影仪，出售当前剩余角色。")
                else:
                    LOG.info("连续 %d 轮确认备战席 9/9 满员，开始批量出售角色。", rounds)

            if observer is not None:
                observer.on_board(slots, last_checked_qty, False)

        occupied = sum(slot.occupied for slot in slots)
        if not occupied and not sold_in_batch and icon is None:
            if started_copying:
                confirm_empty_quantity()
            sync_cache()
            return False

        # Batch-sell all occupied reserve slots using cached 9-slot coordinates and cached sell-panel point,
        # then re-scan once after the batch to sweep any leftovers (and only re-locate on failure).
        retries = 0
        while occupied:
            occupied_points = [slot.point for slot in slots if slot.occupied]
            if observer is not None:
                observer.on_phase("selling", f"正在批量出售待售行角色（本批 {len(occupied_points)}/{len(slots)} 位）")

            batch_error: WaitTimeout | None = None
            interrupted = False
            use_slow_sell = retries > 0
            for idx, source in enumerate(occupied_points):
                try:
                    finish: Point | Callable[[], Point] = sell_point if sell_point is not None else locate_sell_once
                    dragged = _drag_game(game, source, finish, lift_for_sell=True, park_after=False, slow=use_slow_sell)
                except WaitTimeout as exc:
                    batch_error = exc
                    break
                if not dragged:
                    interrupted = True
                    break
                if idx < len(occupied_points) - 1:
                    _pause(_SELL_BATCH_DRAG_GAP, game)

            game.park()

            try:
                frame, slots = wait_for(
                    game,
                    read_post_sell,
                    "批量出售后的待售行",
                    _SELL_BATCH_SETTLE_TIMEOUT,
                    settle=0.0 if interrupted else _SELL_BATCH_SETTLE,
                    poll_interval=cfg.poll_interval,
                )
            except WaitTimeout as exc:
                batch_error = exc
                layout = None
                sell_point = None
                frame, slots = wait_for(
                    game, read_reserve, "出售超时后的待售行",
                    settle=cfg.sell_recheck_pause, poll_interval=cfg.poll_interval,
                )
                located = locate_reserve_layout(frame)
                if located is not None:
                    layout, slots = located

            new_occupied = sum(slot.occupied for slot in slots)
            if new_occupied < occupied:
                sold_now = occupied - new_occupied
                stats.sales += sold_now
                sold_in_batch += sold_now
                retries = 0
                occupied = new_occupied
                if observer is not None:
                    observer.on_board(slots, None, False)
                    observer.on_stats(stats)
                    observer.on_frame(
                        frame,
                        FrameOverlay(
                            interface="board",
                            gold=stats.current_gold,
                            target=target,
                            slots=slots,
                        ),
                    )
                LOG.info("批量出售完成 %d 位角色，待售行剩余 %d。", sold_now, occupied)
                continue

            if interrupted:
                occupied = new_occupied
                if observer is not None:
                    observer.on_board(slots, None, False)
                continue

            # Zero progress across the whole batch: invalidate cached coordinates and re-locate before retry.
            sell_point = None
            layout = None
            retries += 1
            if retries > cfg.action_retries:
                save_debug_frame(frame, "sell_retries_exhausted", enabled=cfg.save_error_screenshots)
                detail = f"：{batch_error}" if batch_error is not None else ""
                raise Stopped(f"出售重试 {cfg.action_retries} 次后仍未完成{detail}")
            LOG.warning("批量出售后待售行未减少（剩余 %d），清空缓存坐标并降速重试（%s/%s）。", new_occupied, retries, cfg.action_retries)
            frame, slots = wait_for(
                game, read_reserve, "出售重试前的待售行",
                settle=cfg.sell_recheck_pause, poll_interval=cfg.poll_interval,
            )
            located = locate_reserve_layout(frame)
            if located is not None:
                layout, slots = located
            occupied = sum(slot.occupied for slot in slots)
            if observer is not None:
                observer.on_board(slots, None, False)

        # Clean checkpoint right after all reserve slots are sold empty (0/9).
        sync_cache()
        frame, icon, rem_qty, batch_gold = _read_sell_batch_checkpoint(
            game, frame, stats, cfg, sold_in_batch=sold_in_batch, read_stock=read_stock,
        )
        if icon is None:
            confirm_empty_quantity()
        elif rem_qty is not None:
            confirm_copy_quantity(rem_qty)
            # A valid read after selling settles the outstanding drag attempts.
            unconfirmed_copy_drags = 0
        elif not unconfirmed_copy_drags:
            rem_qty = last_checked_qty
        sold_in_batch = 0
        copies_in_batch = 0
        copies_until_single_sale = sell_interval
        single_sale_attempts = 0
        batch_info = stats.record_sell_batch(batch_gold, rem_qty)
        if batch_info is not None:
            stats.log_sell_batch(batch_info)
        if observer is not None:
            observer.on_board(slots, stats.round_remaining_projectors, False)
            observer.on_stats(stats)

        # A purchased batch is fully liquidated before run checks the target.
        if (
            (stats.round_purchases == 0 or cfg.run_mode == "sell_only")
            and cfg.target_gold > 0
            and stats.current_gold is not None
            and stats.current_gold >= cfg.target_gold
        ):
            LOG.info(
                "出售阶段当前金币 %d 已达到目标金币 %d（背包剩余投影仪 %s 个），提前停止本轮。",
                stats.current_gold, cfg.target_gold, stats.round_remaining_projectors,
            )
            return True


def _read_final_gold_after_sell(
    game: GameWindow, stats: FarmStats, cfg: FarmConfig,
) -> tuple[np.ndarray, int]:
    """Wait for a valid final gold reading across genuinely distinct frames so single-frame OCR noise cannot spoof self-healing."""
    def read_valid(view: np.ndarray) -> int | None:
        g = read_gold(view)
        if g is None:
            return None
        if stats.current_gold is None or g >= stats.current_gold:
            return g
        # Delegate to FarmStats self-healing guard (updates current_gold after consistent distinct-frame reads).
        if stats.record(g, stage="selling", max_single_gain=1200):
            return g
        return None

    return wait_for(
        game,
        read_valid,
        "复制和出售结束后的金币",
        poll_interval=max(0.05, cfg.poll_interval),
        require_new_frame=True,
    )


def run(
    game: GameWindow, shop_open: bool, stats: FarmStats,
    *, config: FarmConfig | None = None, observer: FarmObserver | None = None,
) -> None:
    cfg = config or FarmConfig()
    mode = cfg.run_mode if cfg.run_mode in RUN_MODES else DEFAULT_RUN_MODE
    target: Point | None = None
    board_cache: dict[str, object] = {}

    # Handle "sell_only" mode: exit shop if needed, liquidate all existing stock/bench, then stop.
    if mode == "sell_only":
        stats.set_phase("overhead")
        if shop_open:
            frame, (_, slots) = set_market(game, opened=False, config=cfg, observer=observer)
        else:
            frame, (_, slots) = wait_for(game, read_interface, "Lv.11 棋盘", poll_interval=cfg.poll_interval)
        assert slots is not None
        init_icon = find_projector(frame)
        if init_icon is None and shop_open:
            frame, init_icon, fresh_slots, _ = _wait_for_board_projector(
                game, frame, None, timeout=0.45, poll_step=0.08,
            )
            if fresh_slots is not None:
                slots = fresh_slots
        init_qty = read_quantity(frame, projector_count_region(init_icon)) if init_icon is not None else 0
        if init_qty is not None:
            stats.note_initial_board_stock(init_qty)
        if init_icon is not None:
            if observer is not None:
                observer.on_phase("locating_target", "正在定位棋盘上的复制目标角色...")
            _, target = wait_for(game, find_target, "要复制的红色角色", poll_interval=cfg.poll_interval)
            LOG.info("复制目标已定位，后续沿用游戏客户区坐标 %s。", target)
        elif not any(s.occupied for s in slots):
            LOG.info("仅变现模式：背包无投影仪且待售行为空，无需操作。")
            return
        init_gold = read_gold(frame)
        if init_gold is not None:
            stats.record(init_gold, stage="any")
        target_reached = copy_and_sell(game, frame, slots, target, stats, config=cfg, observer=observer)
        if target_reached:
            return
        frame, gold = _read_final_gold_after_sell(game, stats, cfg)
        stats.finish_round(gold)
        if observer is not None:
            observer.on_stats(stats)
            observer.on_frame(frame, FrameOverlay(interface="board", gold=gold, target=target, slots=slots))
        stats.log("仅变现模式结束，刷金币效率")
        return

    # Handle "buy_only" mode: open shop if needed, buy until low / purchase cap, then stop.
    if mode == "buy_only":
        if not shop_open:
            stats.set_phase("overhead")
            board_frame, _ = wait_for(game, read_interface, "Lv.11 棋盘", poll_interval=cfg.poll_interval)
            init_icon = find_projector(board_frame)
            init_qty = read_quantity(board_frame, projector_count_region(init_icon)) if init_icon is not None else 0
            if init_qty is not None:
                stats.note_initial_board_stock(init_qty)
            set_market(game, opened=True, config=cfg, observer=observer)
        buy_until_low(game, stats, config=cfg, observer=observer)
        LOG.info("仅采购模式已完成，自动停止。")
        return

    # Standard cycle modes ("sell_first" or "cycle"):
    skip_first_buy = False
    board_frame_for_sell: np.ndarray | None = None
    board_slots_for_sell: tuple[Slot, ...] | None = None

    if not shop_open:
        stats.set_phase("overhead")
        board_frame, (_, init_slots) = wait_for(game, read_interface, "Lv.11 棋盘", poll_interval=cfg.poll_interval)
        assert init_slots is not None
        init_gold = read_gold(board_frame)
        if init_gold is not None:
            stats.record(init_gold, stage="any")
            if cfg.target_gold > 0 and init_gold >= cfg.target_gold:
                LOG.info("启动时当前金币 %d 已达到目标金币 %d，自动停止。", init_gold, cfg.target_gold)
                return
        init_icon = find_projector(board_frame)
        init_qty = read_quantity(board_frame, projector_count_region(init_icon)) if init_icon is not None else 0
        if init_qty is not None:
            stats.note_initial_board_stock(init_qty)

        if init_icon is not None:
            if observer is not None:
                observer.on_phase("locating_target", "正在定位棋盘上的复制目标角色...")
            _, target = wait_for(game, find_target, "要复制的红色角色", poll_interval=cfg.poll_interval)
            LOG.info("复制目标已定位，后续沿用游戏客户区坐标 %s。", target)
        else:
            # Non-blocking probe when backpack currently has no projectors (avoid blocking sell-bench-only starts).
            target = find_target(board_frame)
            if target is not None:
                LOG.info("复制目标已定位，后续沿用游戏客户区坐标 %s。", target)

        has_existing_stock = (init_icon is not None) or any(s.occupied for s in init_slots)
        if mode == "sell_first" and has_existing_stock:
            LOG.info(
                "先清库存模式：检测到棋盘已有库存（投影仪 %s 个，待售 %d/%d），先变现再进入黑市采购。",
                init_qty if init_icon is not None else 0,
                sum(s.occupied for s in init_slots),
                len(init_slots),
            )
            skip_first_buy = True
            board_frame_for_sell = board_frame
            board_slots_for_sell = init_slots
        else:
            set_market(game, opened=True, config=cfg, observer=observer)

    while True:
        if skip_first_buy and board_frame_for_sell is not None and board_slots_for_sell is not None:
            skip_first_buy = False
            frame = board_frame_for_sell
            slots = board_slots_for_sell
            board_frame_for_sell = None
            board_slots_for_sell = None
        else:
            buy_until_low(game, stats, config=cfg, observer=observer)
            stats.set_phase("overhead")
            frame, (_, slots) = set_market(game, opened=False, config=cfg, observer=observer)
            assert slots is not None
            if target is None:
                if observer is not None:
                    observer.on_phase("locating_target", "首次返回棋盘，正在定位复制目标角色...")
                _, target = wait_for(game, find_target, "要复制的红色角色", poll_interval=cfg.poll_interval)
                LOG.info("复制目标已定位，后续沿用游戏客户区坐标 %s。", target)

        target_reached = copy_and_sell(
            game, frame, slots, target, stats,
            config=cfg, observer=observer, board_cache=board_cache,
        )
        if target_reached:
            return

        frame, gold = _read_final_gold_after_sell(game, stats, cfg)
        stats.finish_round(gold)
        if observer is not None:
            observer.on_stats(stats)
            observer.on_frame(
                frame,
                FrameOverlay(interface="board", gold=gold, target=target, slots=slots),
            )
        if gold < PRICE:
            LOG.info("待售行和投影仪已用完，金币只剩 %s，循环结束。", gold)
            return
        stats.log("本轮结束，刷金币效率")
        if cfg.max_rounds > 0 and stats.rounds >= cfg.max_rounds:
            LOG.info("已达到设定的最大轮数（%d 轮），当前金币 %s，自动停止。", cfg.max_rounds, gold)
            return
        if cfg.target_gold > 0 and gold >= cfg.target_gold:
            LOG.info("当前金币 %s 已达到目标金币 %s，自动停止。", gold, cfg.target_gold)
            return
        stats.set_phase("overhead")
        set_market(game, opened=True, config=cfg, observer=observer)


def load_farm_config_from_settings(settings_path: Path | None = None) -> FarmConfig:
    """Load FarmConfig defaults from ui_settings.json when present so CLI respects GUI tuning."""
    cfg = FarmConfig()
    path = settings_path or DATA_DIR / "ui_settings.json"
    if not path.exists():
        return cfg
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return cfg
    if not isinstance(raw, dict):
        return cfg
    for field_name in cfg.__slots__:
        if field_name not in raw:
            continue
        default_val = getattr(cfg, field_name)
        val = raw[field_name]
        try:
            if isinstance(default_val, bool):
                setattr(cfg, field_name, bool(val))
            elif isinstance(default_val, int):
                setattr(cfg, field_name, int(val))
            elif isinstance(default_val, float):
                setattr(cfg, field_name, float(val))
            elif isinstance(default_val, str):
                setattr(cfg, field_name, str(val))
        except (TypeError, ValueError):
            pass
    if cfg.run_mode not in RUN_MODES:
        cfg.run_mode = DEFAULT_RUN_MODE
    if cfg.copy_batch_sell_interval < 1:
        cfg.copy_batch_sell_interval = COPY_BATCH_SELL_INTERVAL
    cfg.copy_sell_interval = max(0, cfg.copy_sell_interval)
    return cfg


def main() -> int:
    parser = ArgumentParser(description="崩坏：星穹铁道黑市投影仪循环")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="启用自动购买、复制和出售；默认只识别画面")
    mode.add_argument("--capture-refresh", action="store_true", help="只刷新一次并保存脚本会识别的第一张截图")
    parser.add_argument(
        "--mode", choices=RUN_MODES, default=None,
        help="运行模式：sell_first(先清库存再循环) / cycle(买→卖) / sell_only(仅变现) / buy_only(仅采购)",
    )
    parser.add_argument("--max-purchases", type=int, default=None, help="额外限制每轮下单次数（0 表示不额外限制）")
    parser.add_argument(
        "--copy-batch-sell-interval", type=int, default=None,
        help=f"每成功复制多少次卖清备战席（默认 {COPY_BATCH_SELL_INTERVAL}，至少 1 次）",
    )
    parser.add_argument("--copy-sell-interval", type=int, default=None, help="每成功复制多少次尝试出售 1 位角色（0 为关闭，默认）")
    parser.add_argument("--max-rounds", type=int, default=None, help="最大运行轮数（0 表示不限）")
    parser.add_argument("--target-gold", type=int, default=None, help="目标金币停机阈值（0 表示不限）")
    parser.add_argument("--debug-log", action="store_true", help="将详细 DEBUG 日志写入 farm.log")
    args = parser.parse_args()

    cfg = load_farm_config_from_settings()
    if args.mode is not None:
        cfg.run_mode = args.mode
    if args.max_purchases is not None:
        cfg.max_purchases_per_round = max(0, args.max_purchases)
    if args.copy_batch_sell_interval is not None:
        if args.copy_batch_sell_interval < 1:
            parser.error("--copy-batch-sell-interval 必须至少为 1")
        cfg.copy_batch_sell_interval = args.copy_batch_sell_interval
    if args.copy_sell_interval is not None:
        cfg.copy_sell_interval = max(0, args.copy_sell_interval)
    if args.max_rounds is not None:
        cfg.max_rounds = max(0, args.max_rounds)
    if args.target_gold is not None:
        cfg.target_gold = max(0, args.target_gold)
    if args.debug_log:
        cfg.file_log_debug = True

    log_path = configure_file_logging(with_console=True, debug_file=cfg.file_log_debug)
    LOG.info("启动：%s", "自动运行" if args.run else "单次刷新截图" if args.capture_refresh else "只识别")
    LOG.info("文件日志：%s", log_path)

    stats = FarmStats(projectors_per_purchase_override=cfg.projectors_per_purchase or None)
    use_physical_pixels()
    clear_stop_hotkey()
    try:
        hwnd = find_game()
        pause_state = PauseState(allow_hotkey=True) if args.run else None

        def _on_pause_changed(paused: bool, _reason: str) -> None:
            if paused:
                stats.pause()
            else:
                stats.resume()

        if args.run:
            LOG.info("已找到游戏窗口，正在捕获画面。按 F7 暂停/继续，按 F8 可停止。")
        else:
            LOG.info("已找到游戏窗口，正在捕获画面。按 F8 可停止。")
        with WindowCapture(hwnd) as capture:
            game = GameWindow(
                hwnd,
                capture,
                pause_state=pause_state,
                pause_on_focus_loss=bool(args.run and cfg.pause_on_focus_loss),
                on_pause_changed=_on_pause_changed if args.run else None,
            )
            LOG.info("已定位游戏客户区：%s × %s。", game.width, game.height)
            frame, (title, slots) = wait_for(
                game, read_interface, "黑市商店或 Lv.11 棋盘", poll_interval=cfg.poll_interval,
            )
            LOG.info("已识别界面：%s。", "黑市商店" if title is not None else "棋盘主界面")
            if args.run or args.capture_refresh:
                game.activate()
                _, (title, _) = wait_for(
                    game, read_interface, "切到前台后的界面", poll_interval=cfg.poll_interval,
                )
                if args.capture_refresh:
                    capture_refresh(game, title is not None, config=cfg)
                else:
                    with high_resolution_timer(1):
                        run(game, title is not None, stats, config=cfg)
            else:
                LOG.info("金币：%s", read_gold(frame))
                if title is not None:
                    LOG.info("完美投影仪商品位置：%s；刷新按钮：%s", find_offer(frame, title), find_refresh(frame, title))
                elif slots is not None:
                    icon = find_projector(frame)
                    number = read_quantity(frame, projector_count_region(icon)) if icon is not None else None
                    LOG.info("复制目标：%s；黑市入口：%s", find_target(frame), find_market_entry(frame))
                    LOG.info("待售行：%s/%s；投影仪位置：%s；数量：%s", sum(s.occupied for s in slots), len(slots),
                             icon.center if icon is not None else None, number)
                LOG.info("识别结束，未发送鼠标或键盘输入。")
    except (Stopped, RuntimeError) as exc:
        LOG.error("停止：%s", exc)
        return 1
    except KeyboardInterrupt:
        LOG.info("已停止。")
    finally:
        if args.run:
            stats.finalize_and_persist()
            stats.log("运行结束，刷金币效率（截至最近一次确认余额）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
