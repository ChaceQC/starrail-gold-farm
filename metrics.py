"""Two-stage farming rate model, OCR gold sanity guard, and cross-session baseline/lot ledger."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic

from app_info import DATA_DIR
from shop import PERFECT_PROJECTOR_PRICE as DEFAULT_PRICE

LOG = logging.getLogger("starrail_farm")
TZ_UTC8 = timezone(timedelta(hours=8))
DEFAULT_METRICS_PATH = DATA_DIR / "farm_metrics.json"

# Bump when the farming workflow changes its timings or yield. Pending lots survive a bump.
METRICS_VERSION = 6
DEFAULT_PROJECTORS_PER_PURCHASE = 3

WARMUP_MIN_PURCHASES = 3
WARMUP_MIN_BUY_SECONDS = 10.0
PRIOR_OVERRIDE_MIN_USED = 40
PRIOR_OVERRIDE_REL_DIFF = 0.15


def _now_iso() -> str:
    return datetime.now(TZ_UTC8).strftime("%Y-%m-%d %H:%M:%S+08:00")


def format_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "—"
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m >= 10:
        return f"{m}m"
    return f"{m}m{s:02d}s"


@dataclass(slots=True)
class MetricsBaseline:
    projectors_per_purchase: int = DEFAULT_PROJECTORS_PER_PURCHASE
    purchase_price: float = float(DEFAULT_PRICE)
    sec_per_proj_buy: float | None = None
    sec_per_proj_sell: float | None = None
    gold_per_projector: float | None = None
    buy_samples: int = 0
    sell_samples: int = 0
    updated_at: str = ""

    @property
    def cost_per_projector(self) -> float:
        return self.purchase_price / max(1, self.projectors_per_purchase)

    @property
    def sec_per_purchase(self) -> float | None:
        if self.sec_per_proj_buy is None:
            return None
        return self.sec_per_proj_buy * max(1, self.projectors_per_purchase)


@dataclass(slots=True)
class PendingLot:
    """Unliquidated projector inventory carried across stop/restart sessions."""

    projectors: int = 0
    buy_cost: float = 0.0
    buy_seconds: float = 0.0
    last_gold: int | None = None
    updated_at: str = ""

    def clear(self) -> None:
        self.projectors = 0
        self.buy_cost = 0.0
        self.buy_seconds = 0.0
        self.last_gold = None
        self.updated_at = _now_iso()


class MetricsStore:
    """Persistent store for rolling rate baselines and cross-session pending inventory."""

    def __init__(
        self,
        path: Path = DEFAULT_METRICS_PATH,
        baseline: MetricsBaseline | None = None,
        pending: PendingLot | None = None,
    ) -> None:
        self.path = path
        self.baseline = baseline or MetricsBaseline()
        self.pending = pending or PendingLot()

    @classmethod
    def load(cls, path: Path = DEFAULT_METRICS_PATH) -> MetricsStore:
        store = cls(path=path)
        if not path.exists():
            return store
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return store
        if not isinstance(raw, dict):
            return store

        b_raw = raw.get("baseline")
        if isinstance(b_raw, dict):
            b = store.baseline
            try:
                if "projectors_per_purchase" in b_raw:
                    k = int(b_raw["projectors_per_purchase"])
                    if 1 <= k <= 10:
                        b.projectors_per_purchase = k
                if "purchase_price" in b_raw:
                    p = float(b_raw["purchase_price"])
                    if 1.0 <= p <= 100.0:
                        b.purchase_price = p
                if raw.get("version") == METRICS_VERSION:
                    buy_samples = int(b_raw.get("buy_samples", 0))
                    if buy_samples > 0:
                        buy_sec = float(b_raw.get("sec_per_proj_buy", 0))
                        if 0.10 <= buy_sec <= 20.0:
                            b.sec_per_proj_buy = buy_sec
                            b.buy_samples = buy_samples
                    sell_samples = int(b_raw.get("sell_samples", 0))
                    if sell_samples > 0:
                        sell_sec = float(b_raw.get("sec_per_proj_sell", 0))
                        sell_gold = float(b_raw.get("gold_per_projector", 0))
                        if 0.05 <= sell_sec <= 20.0 and 0.5 <= sell_gold <= 200.0:
                            b.sec_per_proj_sell = sell_sec
                            b.gold_per_projector = sell_gold
                            b.sell_samples = sell_samples
                    if b.buy_samples or b.sell_samples:
                        b.updated_at = str(b_raw.get("updated_at", ""))
            except (TypeError, ValueError):
                pass

        p_raw = raw.get("pending")
        if isinstance(p_raw, dict):
            p = store.pending
            try:
                qty = max(0, int(p_raw.get("projectors", 0)))
                cost = max(0.0, float(p_raw.get("buy_cost", 0.0)))
                secs = max(0.0, float(p_raw.get("buy_seconds", 0.0)))
                lg = p_raw.get("last_gold")
                if qty > 0:
                    p.projectors = qty
                    p.buy_cost = cost
                    p.buy_seconds = secs
                    p.last_gold = int(lg) if lg is not None else None
                    p.updated_at = str(p_raw.get("updated_at", ""))
            except (TypeError, ValueError):
                pass
        return store

    def save(self) -> None:
        payload = {
            "version": METRICS_VERSION,
            "baseline": asdict(self.baseline),
            "pending": asdict(self.pending),
        }
        try:
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass

    def reset(self, *, keep_k: bool = False) -> None:
        prev_k = self.baseline.projectors_per_purchase
        self.baseline = MetricsBaseline()
        if keep_k:
            self.baseline.projectors_per_purchase = prev_k
        self.pending.clear()
        self.save()

    def update_buy_baseline(self, projectors_bought: int, buy_seconds: float, buy_cost: float) -> bool:
        if projectors_bought < 9 or buy_seconds < 3.0:
            return False
        obs_sec = buy_seconds / projectors_bought
        if not (0.10 <= obs_sec <= 20.0):
            return False
        b = self.baseline
        if b.sec_per_proj_buy is None:
            b.sec_per_proj_buy = obs_sec
        else:
            nat = projectors_bought / (b.buy_samples + projectors_bought)
            floor = min(0.10, 0.10 * (projectors_bought / 150.0))
            alpha = min(0.35, max(nat, floor))
            b.sec_per_proj_buy = (1.0 - alpha) * b.sec_per_proj_buy + alpha * obs_sec
        if buy_cost > 0 and projectors_bought >= b.projectors_per_purchase:
            purchases = projectors_bought / max(1, b.projectors_per_purchase)
            obs_price = buy_cost / purchases
            if 1.0 <= obs_price <= 100.0:
                if b.buy_samples <= 0:
                    b.purchase_price = obs_price
                else:
                    b.purchase_price = 0.7 * b.purchase_price + 0.3 * obs_price
        b.buy_samples += projectors_bought
        b.updated_at = _now_iso()
        return True

    def update_sell_baseline(self, projectors_sold: int, sell_seconds: float, gold_gained: int) -> bool:
        if projectors_sold < 20 or sell_seconds < 5.0:
            return False
        obs_sec = sell_seconds / projectors_sold
        obs_gold = gold_gained / projectors_sold
        if not (0.05 <= obs_sec <= 20.0 and 0.5 <= obs_gold <= 200.0):
            return False

        b = self.baseline
        if b.sec_per_proj_sell is None or b.gold_per_projector is None:
            b.sec_per_proj_sell = obs_sec
            b.gold_per_projector = obs_gold
        else:
            nat = projectors_sold / (b.sell_samples + projectors_sold)
            floor = min(0.12, 0.12 * (projectors_sold / 200.0))
            alpha = min(0.40, max(nat, floor))
            b.sec_per_proj_sell = (1.0 - alpha) * b.sec_per_proj_sell + alpha * obs_sec
            rel_diff = abs(obs_gold - b.gold_per_projector) / max(b.gold_per_projector, 0.1)
            if projectors_sold >= PRIOR_OVERRIDE_MIN_USED and rel_diff > PRIOR_OVERRIDE_REL_DIFF:
                alpha = 0.75
            b.gold_per_projector = (1.0 - alpha) * b.gold_per_projector + alpha * obs_gold
        b.sell_samples += projectors_sold
        b.updated_at = _now_iso()
        return True


class FarmStats:
    """Unified two-stage rate estimator with OCR validation and cross-session ledger."""

    def __init__(
        self,
        *,
        store: MetricsStore | None = None,
        metrics_path: Path | None = None,
        projectors_per_purchase_override: int | None = None,
        clock: Callable[[], float] = monotonic,
        persist: bool = True,
    ) -> None:
        self._clock = clock
        self._persist = persist
        self.store = store if store is not None else MetricsStore.load(metrics_path or DEFAULT_METRICS_PATH)
        self._k_override = (
            projectors_per_purchase_override
            if projectors_per_purchase_override is not None and 1 <= projectors_per_purchase_override <= 10
            else None
        )
        self.projectors_per_purchase: int = (
            self._k_override if self._k_override is not None else self.store.baseline.projectors_per_purchase
        )
        self.purchase_price: float = float(DEFAULT_PRICE)

        # Gold timestamps & raw readings
        self.first: tuple[float, int] | None = None
        self.latest: tuple[float, int] | None = None
        self.started_at: float = self._clock()
        self._pending_jump: tuple[int, int] | None = None  # (candidate_gold, hits)
        self._pending_drop: tuple[int, int] | None = None  # (candidate_gold, hits) for OCR over-read recovery

        # Cumulative session counters
        self.purchases: int = 0
        self.refreshes: int = 0
        self.copies: int = 0
        self.sales: int = 0
        self.rounds: int = 0
        self.opening_projectors: int | None = None
        self.settled: bool = False

        # Stage timers
        self._phase: str = "idle"  # "idle" | "buying" | "selling" | "overhead"
        self._phase_since: float | None = None
        self._paused: bool = False
        self._paused_since: float | None = None
        self.paused_seconds: float = 0.0
        self.buy_seconds: float = 0.0
        self.sell_seconds: float = 0.0
        self.overhead_seconds: float = 0.0

        # Completed rounds (fully settled cash + time)
        self.completed_net_profit: float = 0.0
        self.completed_seconds: float = 0.0
        self.completed_sell_projectors: int = 0
        self.completed_sell_seconds: float = 0.0
        self.completed_sell_gold: int = 0
        self.completed_buy_projectors: int = 0
        self.completed_buy_seconds: float = 0.0

        # Current round state
        self.initial_board_projectors: int | None = None
        self.round_known_opening_projectors: int | None = None
        self.round_initial_gold: int | None = None
        self.round_purchases: int = 0
        self._round_max_purchases: int | None = None
        self.round_buy_cost: float = 0.0
        self.round_buy_seconds: float = 0.0
        self.round_sell_seconds: float = 0.0
        self.round_overhead_seconds: float = 0.0

        # Current round selling state
        self.round_sell_active: bool = False
        self.round_sell_start_gold: int | None = None
        self.round_sell_initial_occupied: int = 0
        self.round_sell_anchored: bool = False
        self.round_pre_anchor_copies: int = 0
        self.round_start_projectors: int | None = None
        self.round_opening_projectors: int | None = None
        self.round_buy_seconds_eq: float = 0.0
        self.round_buy_cost_eq: float = 0.0
        self.round_remaining_projectors: int | None = None
        self.round_projectors_used: int = 0
        self.round_sell_gold_gain: int = 0

        # Clean-boundary (bench == 0) tracking for smooth, sawtooth-free rate & unit-value calibration
        self._clean_rem_projectors: int | None = None
        self._clean_sell_gold_gain: int = 0
        self._clean_sell_seconds: float = 0.0
        self._cal_start_proj: int | None = None
        self._cal_start_gold: int | None = None
        self._cal_start_sec: float = 0.0
        self._cal_used: int = 0
        self._cal_gold: int = 0
        self._cal_sec: float = 0.0
        self._last_batch_proj: int | None = None
        self._last_batch_gold: int | None = None
        self.round_batches_completed: int = 0

        # Session persistence guard
        self._session_persisted: bool = False
        self._round_persisted: bool = False
        self._round_had_activity: bool = False

    # ── Phase Timers ─────────────────────────────────────────────────────────────

    def _live_phase_dt(self, now: float | None = None) -> float:
        if self._paused or self._phase_since is None or self._phase == "idle":
            return 0.0
        t = self._clock() if now is None else now
        return max(0.0, t - self._phase_since)

    def _flush_phase(self, now: float | None = None) -> float:
        t = self._clock() if now is None else now
        if self._paused:
            return t
        if self._phase_since is not None and self._phase != "idle":
            dt = max(0.0, t - self._phase_since)
            if self._phase == "buying":
                self.buy_seconds += dt
                self.round_buy_seconds += dt
            elif self._phase == "selling":
                self.sell_seconds += dt
                self.round_sell_seconds += dt
            elif self._phase == "overhead":
                self.overhead_seconds += dt
                self.round_overhead_seconds += dt
        self._phase_since = t if self._phase != "idle" else None
        return t

    def set_phase(self, phase: str) -> None:
        if phase == self._phase:
            return
        now = self._flush_phase()
        self._phase = phase
        self._phase_since = now if (phase != "idle" and not self._paused) else None

    def pause(self) -> None:
        """Freeze stage timers so paused durations never dilute gold/min rates."""
        if self._paused:
            return
        now = self._flush_phase()
        self._paused = True
        self._paused_since = now
        self._phase_since = None

    def resume(self) -> None:
        """Resume stage timers from the exact point where pause() froze them."""
        if not self._paused:
            return
        now = self._clock()
        if self._paused_since is not None:
            self.paused_seconds += max(0.0, now - self._paused_since)
        self._paused = False
        self._paused_since = None
        self._phase_since = now if self._phase != "idle" else None

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def paused_seconds_live(self) -> float:
        if self._paused and self._paused_since is not None:
            return self.paused_seconds + max(0.0, self._clock() - self._paused_since)
        return self.paused_seconds

    @property
    def phase_name(self) -> str:
        return self._phase

    @property
    def buy_seconds_live(self) -> float:
        return self.buy_seconds + (self._live_phase_dt() if self._phase == "buying" else 0.0)

    @property
    def sell_seconds_live(self) -> float:
        return self.sell_seconds + (self._live_phase_dt() if self._phase == "selling" else 0.0)

    @property
    def overhead_seconds_live(self) -> float:
        return self.overhead_seconds + (self._live_phase_dt() if self._phase == "overhead" else 0.0)

    @property
    def round_buy_seconds_live(self) -> float:
        return self.round_buy_seconds + (self._live_phase_dt() if self._phase == "buying" else 0.0)

    @property
    def round_sell_seconds_live(self) -> float:
        return self.round_sell_seconds + (self._live_phase_dt() if self._phase == "selling" else 0.0)

    @property
    def round_overhead_seconds_live(self) -> float:
        return self.round_overhead_seconds + (self._live_phase_dt() if self._phase == "overhead" else 0.0)

    @property
    def session_elapsed(self) -> float:
        return self.buy_seconds_live + self.sell_seconds_live + self.overhead_seconds_live

    @property
    def elapsed(self) -> float:
        if self.session_elapsed > 0:
            return self.session_elapsed
        if self.first is None or self.latest is None:
            return 0.0
        return max(0.0, self.latest[0] - self.first[0] - self.paused_seconds_live)

    # ── OCR Gold Validation & Recording ──────────────────────────────────────────

    def validate_gold(
        self,
        gold: int,
        *,
        stage: str = "any",
        expected: int | None = None,
        max_single_gain: int | None = None,
    ) -> bool:
        """Filter out truncated/corrupted OCR gold reads using physical game bounds."""
        if gold < 0:
            return False
        if expected is not None:
            self._pending_jump = None
            self._pending_drop = None
            return gold == expected
        cur = self.current_gold
        if cur is None:
            self._pending_jump = None
            self._pending_drop = None
            return True

        if stage == "selling":
            # Gold never decreases on the board; lower readings are normally OCR digit drops (e.g. 51494 -> 5149).
            # However, if an earlier single-frame OCR over-read poisoned `cur` too high, allow self-healing:
            # - moderate drop (>= 50% of cur and delta <= 2000): 3 consecutive identical reads across distinct frames
            # - larger drop (e.g. extra-digit over-read, >= max(10, 5% of cur)): 6 consecutive identical reads
            # Catastrophic single-digit truncations (< 10 or < 5% of cur) are still rejected forever.
            if gold < cur:
                required_hits = 0
                if gold >= cur * 0.5 and (cur - gold) <= 2000:
                    required_hits = 3
                elif gold >= max(10, cur * 0.05):
                    required_hits = 6
                if required_hits > 0:
                    if self._pending_drop is not None and self._pending_drop[0] == gold:
                        hits = self._pending_drop[1] + 1
                        self._pending_drop = (gold, hits)
                        if hits >= required_hits:
                            LOG.warning(
                                "棋盘金币连续 %d 次稳定读数为 %d（低于此前缓存 %d），判定此前 OCR 偏高并自动纠正。",
                                required_hits, gold, cur,
                            )
                            self._pending_drop = None
                            self._pending_jump = None
                            return True
                    else:
                        self._pending_drop = (gold, 1)
                else:
                    self._pending_drop = None
                LOG.debug("忽略棋盘阶段异常金币读数：%d < 当前有效余额 %d。", gold, cur)
                return False
            self._pending_drop = None
            gain = gold - cur
            limit = max_single_gain if max_single_gain is not None else 600
            if gain > limit:
                if self._pending_jump is not None and abs(self._pending_jump[0] - gold) <= 130:
                    hits = self._pending_jump[1] + 1
                    self._pending_jump = (gold, hits)
                    if hits >= 2:
                        self._pending_jump = None
                        return True
                    return False
                self._pending_jump = (gold, 1)
                LOG.debug("棋盘金币单次跳变较大（%d → %d，+%d），等待二次确认。", cur, gold, gain)
                return False
            self._pending_jump = None
            return True

        self._pending_drop = None
        if stage == "buying":
            # Inside shop, gold only stays equal or drops by multiples of PRICE; reject wild OCR glitches.
            if gold > cur:
                if self._pending_jump is not None and self._pending_jump[0] == gold:
                    self._pending_jump = None
                    return True
                self._pending_jump = (gold, 1)
                LOG.debug("黑市金币意外上升（%d → %d），等待二次确认。", cur, gold)
                return False
            drop = cur - gold
            if drop > int(self.purchase_price) * 3:
                if self._pending_jump is not None and self._pending_jump[0] == gold:
                    self._pending_jump = None
                    return True
                self._pending_jump = (gold, 1)
                LOG.debug("黑市金币单次骤降较大（%d → %d），等待二次确认。", cur, gold)
                return False
            self._pending_jump = None
            return True

        self._pending_jump = None
        return True

    def record(self, gold: int, *, stage: str = "any", expected: int | None = None, max_single_gain: int | None = None) -> bool:
        if not self.validate_gold(gold, stage=stage, expected=expected, max_single_gain=max_single_gain):
            return False
        now = self._clock()
        self.latest = (now, gold)
        if self.first is None:
            self.first = self.latest
        if self.round_initial_gold is None:
            self.round_initial_gold = gold
        return True

    # ── Lifecycle Hooks ──────────────────────────────────────────────────────────

    def note_initial_board_stock(self, qty: int | None) -> None:
        if qty is None or qty < 0 or self.initial_board_projectors is not None:
            return
        self.initial_board_projectors = qty
        if self.round_known_opening_projectors is None:
            self.round_known_opening_projectors = qty
        # Reconcile cross-session pending lot against ground-truth board inventory so manual sales
        # or a fresh match cannot cause buy_only / restart pending drift.
        pending = self.store.pending
        if pending.projectors > 0:
            if qty == 0:
                LOG.info(
                    "检测到棋盘期初背包无投影仪，自动清理旧会话未结清账本（原记录 %d 个）。",
                    pending.projectors,
                )
                pending.clear()
                if self._persist:
                    self.store.save()
            elif qty < pending.projectors:
                ratio = qty / pending.projectors
                LOG.info(
                    "检测到棋盘实际投影仪（%d 个）少于跨会话账本（%d 个），按实际库存同步缩减账本。",
                    qty, pending.projectors,
                )
                pending.projectors = qty
                pending.buy_cost *= ratio
                pending.buy_seconds *= ratio
                pending.updated_at = _now_iso()
                if self._persist:
                    self.store.save()

    def begin_round_buying(self, *, max_purchases: int = 0) -> None:
        if self._round_persisted:
            self._reset_round_state()
        self._round_max_purchases = max_purchases
        self.set_phase("buying")

    def record_purchase(self, new_gold: int, *, cost: int | None = None) -> None:
        prev = self.current_gold
        actual_cost = cost if cost is not None else (prev - new_gold if prev is not None and prev > new_gold else int(self.purchase_price))
        if actual_cost <= 0:
            actual_cost = int(self.purchase_price)
        self.record(new_gold, stage="buying", expected=new_gold)
        self.purchases += 1
        self.round_purchases += 1
        self.round_buy_cost += float(actual_cost)
        self._round_had_activity = True
        self._round_persisted = False

    def begin_round_selling(self, *, initial_occupied: int = 0) -> None:
        self.set_phase("selling")
        self.round_sell_active = True
        self.round_sell_start_gold = self.current_gold
        self.round_sell_initial_occupied = max(0, initial_occupied)
        self.round_sell_anchored = False
        self.round_pre_anchor_copies = 0
        self.round_start_projectors = None
        self.round_opening_projectors = None
        self.round_remaining_projectors = None
        self.round_projectors_used = 0
        self.round_sell_gold_gain = 0
        self._clean_rem_projectors = None
        self._clean_sell_gold_gain = 0
        self._clean_sell_seconds = 0.0
        self._cal_start_proj = None
        self._cal_start_gold = None
        self._cal_start_sec = 0.0
        self._cal_used = 0
        self._cal_gold = 0
        self._cal_sec = 0.0
        self._last_batch_proj = None
        self._last_batch_gold = None
        self.round_batches_completed = 0

    def note_copy_drag(self, *, consumed_before_anchor: bool = False) -> None:
        self.copies += 1
        self._round_had_activity = True
        if consumed_before_anchor and not self.round_sell_anchored:
            self.round_pre_anchor_copies += 1

    def anchor_board_projectors(self, qty: int | None) -> None:
        if qty is None or qty < 0:
            return
        self.round_remaining_projectors = qty
        if self.round_sell_anchored:
            if self.round_start_projectors is not None:
                self.round_projectors_used = max(0, self.round_start_projectors - qty)
            return

        p_start = qty + self.round_pre_anchor_copies
        self.round_start_projectors = p_start
        self.round_sell_anchored = True
        self._round_had_activity = True

        # Auto-calibrate k (projectors gained per purchase) if we observed exact opening stock on board.
        if (
            self._k_override is None
            and self.round_purchases >= 3
            and self.round_known_opening_projectors is not None
        ):
            delta_p = p_start - self.round_known_opening_projectors
            if delta_p > 0:
                est_k = round(delta_p / self.round_purchases)
                tol = max(2.0, self.round_purchases * 0.03)
                if 1 <= est_k <= 6 and abs(delta_p - est_k * self.round_purchases) <= tol:
                    if est_k != self.projectors_per_purchase:
                        LOG.info("自动校准单次购买投影仪数量：%d → %d 个/次。", self.projectors_per_purchase, est_k)
                    self.projectors_per_purchase = est_k
                    self.store.baseline.projectors_per_purchase = est_k

        k = self.projectors_per_purchase
        p_bought = self.round_purchases * k
        p_open = max(0, p_start - p_bought)
        self.round_opening_projectors = p_open
        if not self.settled and self.opening_projectors is None:
            self.opening_projectors = p_open

        # If we entered the board with zero opening projectors, any persisted pending lot
        # came from a previous game/match and is now stale — clear it cleanly.
        if p_open == 0 and self.store.pending.projectors > 0:
            LOG.info(
                "检测到棋盘期初无遗留投影仪，自动清理旧会话未结清账本（原记录 %d 个）。",
                self.store.pending.projectors,
            )
            self.store.pending.clear()
            if self._persist:
                self.store.save()

        # Compute equivalent buy cost & buy seconds for the entire p_start batch (new buys + opening stock).
        open_cost, open_buy_sec = self._estimate_opening_stock_buy(p_open)
        self.round_buy_cost_eq = self.round_buy_cost + open_cost
        self.round_buy_seconds_eq = self.round_buy_seconds + open_buy_sec

        # Initialize clean baseline if bench started empty.
        self._clean_rem_projectors = p_start
        self._clean_sell_gold_gain = 0
        self._clean_sell_seconds = 0.0
        if self.round_sell_initial_occupied == 0:
            self._cal_start_proj = p_start
            self._cal_start_gold = self.round_sell_start_gold
            self._cal_start_sec = 0.0
            self._last_batch_proj = p_start
            self._last_batch_gold = self.round_sell_start_gold

    def _estimate_opening_stock_buy(self, p_open: int) -> tuple[float, float]:
        if p_open <= 0:
            return 0.0, 0.0
        c_unit = self.purchase_price / max(1, self.projectors_per_purchase)
        # With no ledger or measured buy pace, count only the purchase time we actually know.
        t_unit = self.effective_sec_per_proj_buy or 0.0

        pending = self.store.pending
        if pending.projectors == 0:
            return p_open * c_unit, p_open * t_unit
        covered = min(p_open, pending.projectors)
        ratio = covered / pending.projectors
        cost_unrecorded = p_open - covered if pending.buy_cost > 0 else p_open
        time_unrecorded = p_open - covered if pending.buy_seconds > 0 else p_open
        return (
            pending.buy_cost * ratio + cost_unrecorded * c_unit,
            pending.buy_seconds * ratio + time_unrecorded * t_unit,
        )

    def record_sell_batch(
        self,
        gold: int | None,
        remaining_projectors: int | None,
    ) -> dict[str, float | int | None] | None:
        """Record a clean checkpoint right after the reserve bench is completely sold empty (0/9)."""
        now = self._flush_phase()
        gold_accepted = False
        if gold is not None:
            # A full 9-slot batch sells for up to ~600-800 gold (e.g. 9 * 62 = 558); allow generous single-batch jump.
            gold_accepted = self.record(gold, stage="selling", max_single_gain=1200)
        cur_gold = self.current_gold

        if remaining_projectors is None:
            # Keep the previous calibration until a sale has a confirmed stock count.
            return None
        rem = max(0, remaining_projectors)
        if not self.round_sell_anchored:
            self.anchor_board_projectors(rem)
        else:
            self.round_remaining_projectors = rem
        assert self.round_start_projectors is not None

        self.round_batches_completed += 1
        self.round_projectors_used = max(0, self.round_start_projectors - rem)
        if cur_gold is not None and self.round_sell_start_gold is not None:
            self.round_sell_gold_gain = max(0, cur_gold - self.round_sell_start_gold)

        batch_used: int | None = None
        batch_gold: int | None = None

        # If the bench already had leftover characters when we started (or gold was unknown at entry),
        # treat the first emptied bench with a confirmed gold read as the clean calibration origin.
        if self._cal_start_proj is None or (self._cal_start_gold is None and cur_gold is not None and gold_accepted):
            if cur_gold is not None and (gold_accepted or (gold is None and self.round_sell_start_gold is not None)):
                self._clean_rem_projectors = rem
                self._clean_sell_gold_gain = self.round_sell_gold_gain
                self._clean_sell_seconds = self.round_sell_seconds
                if gold_accepted:
                    self._cal_start_proj = rem
                    self._cal_start_gold = cur_gold
                    self._cal_start_sec = self.round_sell_seconds
                    self._last_batch_proj = rem
                    self._last_batch_gold = cur_gold
        else:
            if self._last_batch_proj is not None:
                batch_used = max(0, self._last_batch_proj - rem)
            if self._last_batch_gold is not None and cur_gold is not None:
                batch_gold = max(0, cur_gold - self._last_batch_gold)

            # Never poison calibration with a fake "+0 gold" when projectors were consumed but
            # OCR missed the coin animation or gold hadn't finished rolling up yet.
            suspicious_zero = (batch_used is not None and batch_used > 0) and (
                not gold_accepted or batch_gold is None or batch_gold <= 0
            )
            if suspicious_zero:
                batch_gold = None
            else:
                self._clean_rem_projectors = rem
                self._clean_sell_gold_gain = self.round_sell_gold_gain
                self._clean_sell_seconds = self.round_sell_seconds
                self._last_batch_proj = rem
                self._last_batch_gold = cur_gold

                cal_used = max(0, self._cal_start_proj - rem)
                cal_sec = max(0.0, self.round_sell_seconds - self._cal_start_sec)
                cal_gold = (
                    max(0, cur_gold - self._cal_start_gold)
                    if (cur_gold is not None and self._cal_start_gold is not None)
                    else 0
                )
                if cal_used > 0 and 0.05 <= cal_sec / cal_used <= 20.0 and 0.5 <= cal_gold / cal_used <= 200.0:
                    self._cal_used = cal_used
                    self._cal_gold = cal_gold
                    self._cal_sec = cal_sec

        _ = now
        return {
            "batch_used": batch_used,
            "batch_gold": batch_gold,
            "total_used": self.round_projectors_used,
            "remaining": rem,
            "gold": cur_gold,
            "gold_gain": self.round_sell_gold_gain,
            "gold_per_proj": self.effective_gold_per_projector,
            "sell_eta_sec": self.sell_eta_sec,
            "combined_rate": self.combined_rate_per_min,
        }

    def finish_round(self, final_gold: int) -> None:
        """Complete a full round after all projectors and bench slots are exhausted."""
        self._flush_phase()
        self.record(final_gold, stage="selling", max_single_gain=1200)
        if self.round_sell_active:
            self.record_sell_batch(final_gold, 0)

        # If a round never saw any projector (e.g. only sold existing bench or zero buys), handle cleanly.
        if self.round_sell_anchored and self.round_start_projectors is not None:
            if (
                self.round_sell_initial_occupied > 0
                and self._cal_start_proj is not None
                and self._cal_start_proj > 0
                and self._cal_used > 0
            ):
                scale = self._cal_start_proj / max(1, self.round_start_projectors)
                round_net = float(self._cal_gold) - self.round_buy_cost_eq * scale
                round_total_sec = (
                    self.round_buy_seconds_eq * scale
                    + self.round_overhead_seconds
                    + self._cal_sec
                )
            else:
                round_gross = max(
                    0,
                    final_gold - (self.round_sell_start_gold if self.round_sell_start_gold is not None else final_gold),
                )
                round_net = float(round_gross) - self.round_buy_cost_eq
                round_total_sec = self.round_buy_seconds_eq + self.round_overhead_seconds + self.round_sell_seconds
        else:
            init_g = self.round_initial_gold if self.round_initial_gold is not None else final_gold
            round_net = float(final_gold - init_g)
            round_total_sec = self.round_buy_seconds + self.round_overhead_seconds + self.round_sell_seconds

        if round_total_sec > 0:
            self.completed_net_profit += round_net
            self.completed_seconds += round_total_sec

        # Accumulate calibration stats across rounds in this session.
        if self.round_purchases > 0 and self.round_buy_seconds > 0:
            p_b = self.round_purchases * self.projectors_per_purchase
            self.completed_buy_projectors += p_b
            self.completed_buy_seconds += self.round_buy_seconds
            if self._persist:
                self.store.update_buy_baseline(p_b, self.round_buy_seconds, self.round_buy_cost)

        if self._cal_used > 0 and self._cal_sec > 0:
            self.completed_sell_projectors += self._cal_used
            self.completed_sell_seconds += self._cal_sec
            self.completed_sell_gold += self._cal_gold
            if self._persist:
                self.store.update_sell_baseline(self._cal_used, self._cal_sec, self._cal_gold)

        if self._persist:
            self.store.pending.clear()
            self.store.save()

        self.rounds += 1
        self.settled = True
        self._round_persisted = True
        self.round_sell_active = False
        self.set_phase("overhead")

    def _reset_round_state(self) -> None:
        self.round_known_opening_projectors = 0
        self.round_initial_gold = self.current_gold
        self.round_purchases = 0
        self.round_buy_cost = 0.0
        self.round_buy_seconds = 0.0
        self.round_sell_seconds = 0.0
        self.round_overhead_seconds = 0.0
        self.round_sell_active = False
        self.round_sell_start_gold = None
        self.round_sell_initial_occupied = 0
        self.round_sell_anchored = False
        self.round_pre_anchor_copies = 0
        self.round_start_projectors = None
        self.round_opening_projectors = None
        self.round_buy_seconds_eq = 0.0
        self.round_buy_cost_eq = 0.0
        self.round_remaining_projectors = None
        self.round_projectors_used = 0
        self.round_sell_gold_gain = 0
        self._clean_rem_projectors = None
        self._clean_sell_gold_gain = 0
        self._clean_sell_seconds = 0.0
        self._cal_start_proj = None
        self._cal_start_gold = None
        self._cal_start_sec = 0.0
        self._cal_used = 0
        self._cal_gold = 0
        self._cal_sec = 0.0
        self._last_batch_proj = None
        self._last_batch_gold = None
        self.round_batches_completed = 0
        self._round_persisted = False

    def finalize_and_persist(self) -> None:
        """Flush timers and persist rolling baselines & unliquidated lot when a run stops mid-round."""
        if self._paused:
            now = self._clock()
            if self._paused_since is not None:
                self.paused_seconds += max(0.0, now - self._paused_since)
            self._paused = False
            self._paused_since = None
            self._phase_since = None
        else:
            self._flush_phase()
        self.set_phase("idle")
        if not self._persist or self._session_persisted:
            return
        self._session_persisted = True
        if self._round_persisted:
            return

        changed = False
        k = self.projectors_per_purchase

        # Update buy baseline from current unfinished round
        if self.round_purchases >= 3 and self.round_buy_seconds >= 3.0:
            if self.store.update_buy_baseline(self.round_purchases * k, self.round_buy_seconds, self.round_buy_cost):
                changed = True

        # Update sell baseline from current unfinished round
        if self._cal_used >= 20 and self._cal_sec >= 5.0:
            if self.store.update_sell_baseline(self._cal_used, self._cal_sec, self._cal_gold):
                changed = True

        # Update cross-session pending lot
        if self.round_sell_active and self.round_sell_anchored and self.round_start_projectors is not None:
            rem = max(0, self.round_remaining_projectors or 0)
            if rem == 0:
                self.store.pending.clear()
            else:
                ratio = rem / max(1, self.round_start_projectors)
                self.store.pending.projectors = rem
                self.store.pending.buy_cost = self.round_buy_cost_eq * ratio
                self.store.pending.buy_seconds = self.round_buy_seconds_eq * ratio
                self.store.pending.last_gold = self.current_gold
                self.store.pending.updated_at = _now_iso()
            changed = True
        elif self.round_purchases > 0:
            # Stopped during buying phase before reaching the board: accumulate into pending lot.
            p = self.store.pending
            # If user had zero pending before and we knew opening stock on board, keep consistent.
            if p.projectors == 0 and self.round_known_opening_projectors:
                p.buy_cost, p.buy_seconds = self._estimate_opening_stock_buy(self.round_known_opening_projectors)
                p.projectors = self.round_known_opening_projectors
            p.projectors += self.round_purchases * k
            p.buy_cost += self.round_buy_cost
            p.buy_seconds += self.round_buy_seconds
            p.last_gold = self.current_gold
            p.updated_at = _now_iso()
            changed = True

        if changed:
            self.store.save()

    # ── Calibrated Effective Parameters ──────────────────────────────────────────

    @property
    def obs_gold_per_projector(self) -> float | None:
        total_used = self.completed_sell_projectors
        total_gold = self.completed_sell_gold
        if not self._round_persisted:
            total_used += self._cal_used
            total_gold += self._cal_gold
        return total_gold / total_used if total_used > 0 else None

    @property
    def effective_gold_per_projector(self) -> float | None:
        return self.obs_gold_per_projector or self.store.baseline.gold_per_projector

    @property
    def effective_sec_per_proj_sell(self) -> float | None:
        total_used = self.completed_sell_projectors
        total_sec = self.completed_sell_seconds
        if not self._round_persisted:
            total_used += self._cal_used
            total_sec += self._cal_sec
        return total_sec / total_used if total_used > 0 else self.store.baseline.sec_per_proj_sell

    @property
    def effective_sec_per_proj_buy(self) -> float | None:
        total_p = self.completed_buy_projectors
        total_sec = self.completed_buy_seconds
        if not self._round_persisted and self.round_purchases >= WARMUP_MIN_PURCHASES:
            total_p += self.round_purchases * self.projectors_per_purchase
            total_sec += self.round_buy_seconds_live
        if total_p > 0 and total_sec >= 3.0:
            sec = total_sec / total_p
            if 0.10 <= sec <= 20.0:
                return sec
        return self.store.baseline.sec_per_proj_buy

    # ── Core Computed Properties ─────────────────────────────────────────────────

    @property
    def initial_gold(self) -> int | None:
        return self.first[1] if self.first is not None else None

    @property
    def current_gold(self) -> int | None:
        return self.latest[1] if self.latest is not None else None

    @property
    def gold_change(self) -> int | None:
        if self.first is None or self.latest is None:
            return None
        return self.latest[1] - self.first[1]

    @property
    def estimated_yield(self) -> int | None:
        """Estimated net gold profit of all purchased projectors in this session."""
        v_eff = self.effective_gold_per_projector
        if v_eff is None:
            return None
        net_per_purchase = self.projectors_per_purchase * v_eff - self.purchase_price
        return round(self.purchases * net_per_purchase)

    @property
    def est_sell_for_bought_sec(self) -> float | None:
        t_sell = self.effective_sec_per_proj_sell
        if self.round_purchases <= 0 or t_sell is None:
            return None
        return self.round_purchases * self.projectors_per_purchase * t_sell

    def _remaining_round_purchases(self) -> int | None:
        gold = self.current_gold
        limit = self._round_max_purchases
        if limit is None or self.round_sell_active or self._round_persisted or gold is None:
            return None
        affordable = gold // int(self.purchase_price)
        if limit > 0:
            return min(affordable, max(0, limit - self.round_purchases))
        return affordable

    @property
    def buy_eta_sec(self) -> float | None:
        rem_buys = self._remaining_round_purchases()
        if rem_buys is None:
            return None
        if rem_buys <= 0:
            return 0.0
        t_buy = self.effective_sec_per_proj_buy
        return rem_buys * self.projectors_per_purchase * t_buy if t_buy is not None else None

    @property
    def est_sell_all_sec(self) -> float | None:
        """During buying: estimated time to sell this round's opening stock and purchases."""
        rem_buys = self._remaining_round_purchases()
        t_sell = self.effective_sec_per_proj_sell
        if rem_buys is None or t_sell is None:
            return None
        k = self.projectors_per_purchase
        known_open = (
            self.round_known_opening_projectors
            if self.round_known_opening_projectors is not None
            else self.store.pending.projectors
        )
        total_proj = known_open + (self.round_purchases + rem_buys) * k
        if total_proj <= 0:
            return None
        return total_proj * t_sell

    @property
    def sell_eta_sec(self) -> float | None:
        if not self.round_sell_active or not self.round_sell_anchored:
            return None
        rem = self.round_remaining_projectors
        if rem is None:
            return None
        if rem <= 0:
            return 0.0
        t_sell = self.effective_sec_per_proj_sell
        if t_sell is None:
            return None
        # Smooth countdown inside a batch between clean checkpoints
        if self._clean_rem_projectors is not None:
            dt_since_clean = max(0.0, self.round_sell_seconds_live - self._clean_sell_seconds)
            from_clean = max(0.0, self._clean_rem_projectors * t_sell - dt_since_clean)
            from_rem = rem * t_sell
            return min(from_clean, from_rem) if from_clean > 0 else from_rem
        return rem * t_sell

    def _compute_combined_metrics(self) -> tuple[float | None, str, float | None, float | None]:
        """Return (rate_per_min, rate_source, total_est_net_profit, total_est_seconds)."""
        k = self.projectors_per_purchase
        v_eff = self.effective_gold_per_projector
        t_sell = self.effective_sec_per_proj_sell

        # 1. Active selling stage (clean-checkpoint based for smooth convergence)
        if (
            self.round_sell_active
            and not self._round_persisted
            and self.round_sell_anchored
            and self.round_start_projectors is not None
        ):
            clean_rem = self._clean_rem_projectors if self._clean_rem_projectors is not None else self.round_start_projectors
            if clean_rem > 0 and (v_eff is None or t_sell is None):
                return None, "warmup", None, None
            rem_sell_sec = clean_rem * (t_sell or 0.0)
            rem_sell_gold = clean_rem * (v_eff or 0.0)

            # If the bench had leftover characters at startup, compute rate from the first clean empty-bench
            # checkpoint onward so leftover characters from a prior session never inflate gold/min.
            if (
                self.round_sell_initial_occupied > 0
                and self._cal_start_proj is not None
                and self._cal_start_proj > 0
                and self._cal_used > 0
            ):
                scale = self._cal_start_proj / max(1, self.round_start_projectors)
                round_net = self._cal_gold + rem_sell_gold - self.round_buy_cost_eq * scale
                round_sec = (
                    self.round_buy_seconds_eq * scale
                    + self.round_overhead_seconds_live
                    + self._cal_sec
                    + rem_sell_sec
                )
            else:
                clean_gain = self._clean_sell_gold_gain
                clean_sell_sec = self._clean_sell_seconds
                round_net = clean_gain + rem_sell_gold - self.round_buy_cost_eq
                round_sec = self.round_buy_seconds_eq + self.round_overhead_seconds_live + clean_sell_sec + rem_sell_sec

            total_net = self.completed_net_profit + round_net
            total_sec = self.completed_seconds + round_sec
            if total_sec <= 0:
                return None, "warmup", None, None

            if self._cal_used > 0 or self.round_batches_completed > 0:
                source = "sell_live"
            elif self.round_purchases >= WARMUP_MIN_PURCHASES:
                source = "buy_est"
            else:
                source = "sell_live"
            return total_net * 60.0 / total_sec, source, total_net, total_sec

        # 2. Active buying stage (or stopped mid-buying before entering board)
        cur_buy_sec = self.round_buy_seconds_live
        if (
            not self._round_persisted
            and self.round_purchases >= WARMUP_MIN_PURCHASES
            and cur_buy_sec >= WARMUP_MIN_BUY_SECONDS
            and v_eff is not None
            and t_sell is not None
        ):
            p_bought = self.round_purchases * k
            est_sell_sec = p_bought * t_sell
            round_net = p_bought * v_eff - self.round_buy_cost
            round_sec = cur_buy_sec + self.round_overhead_seconds_live + est_sell_sec

            total_net = self.completed_net_profit + round_net
            total_sec = self.completed_seconds + round_sec
            if total_sec <= 0:
                return None, "warmup", None, None
            return total_net * 60.0 / total_sec, "buy_est", total_net, total_sec

        # 3. Settled round(s) with no new unfinished round yet
        if self.rounds > 0 and self.completed_seconds > 0:
            return (
                self.completed_net_profit * 60.0 / self.completed_seconds,
                "settled",
                self.completed_net_profit,
                self.completed_seconds,
            )

        if self._phase in ("buying", "selling") or (self.round_purchases > 0 and not self._round_persisted):
            return None, "warmup", None, None
        return None, "none", None, None

    @property
    def combined_rate_per_min(self) -> float | None:
        return self._compute_combined_metrics()[0]

    @property
    def rate_source(self) -> str:
        return self._compute_combined_metrics()[1]

    @property
    def rate_source_label(self) -> str:
        labels = {
            "none": "等待数据",
            "warmup": "采样预热",
            "buy_est": "采购预估",
            "sell_live": "综合实时",
            "settled": "实际结算",
        }
        return labels.get(self.rate_source, "—")

    @property
    def net_profit(self) -> int | None:
        """Realized net profit across settled rounds, or equivalent net profit of consumed projectors."""
        if self.rounds > 0 and (self._round_persisted or (not self.round_sell_active and self.round_purchases == 0)):
            return round(self.completed_net_profit)
        if self.round_sell_active and self.round_sell_anchored and self.round_start_projectors:
            used = self.round_projectors_used
            if used > 0:
                c_unit = self.round_buy_cost_eq / max(1, self.round_start_projectors)
                realized = self.round_sell_gold_gain - used * c_unit
                return round(self.completed_net_profit + realized)
        if self.rounds > 0:
            return round(self.completed_net_profit)
        return None

    @property
    def settled_rate_per_min(self) -> float | None:
        if self.rounds > 0 and self.completed_seconds > 0:
            return self.completed_net_profit * 60.0 / self.completed_seconds
        return None

    @property
    def actual_rate_per_min(self) -> float | None:
        """Backward-compatible alias: returns live combined rate once selling/settled."""
        rate, source, _, _ = self._compute_combined_metrics()
        if source in ("sell_live", "settled"):
            return rate
        return None

    @property
    def estimated_rate_per_min(self) -> float | None:
        """Backward-compatible alias: returns buy-phase combined estimated rate."""
        rate, source, _, _ = self._compute_combined_metrics()
        if source == "buy_est":
            return rate
        return None

    @property
    def current_stage_rate_text(self) -> str:
        if self.round_sell_active and self._cal_used > 0 and self._cal_sec > 0:
            ppm = self._cal_used * 60.0 / self._cal_sec
            gpm = self._cal_gold * 60.0 / self._cal_sec
            return f"变现 +{gpm:.0f}金/min（{ppm:.1f}个/min）"
        if self.round_purchases >= WARMUP_MIN_PURCHASES and self.round_buy_seconds_live >= WARMUP_MIN_BUY_SECONDS:
            bpm = self.round_purchases * 60.0 / self.round_buy_seconds_live
            return f"采购 {bpm:.1f}次/min（{bpm * self.projectors_per_purchase:.1f}个/min）"
        return ""

    @property
    def run_kind(self) -> str:
        if self.rounds > 0:
            return "完整轮次"
        if self.round_sell_active and self.purchases > 0:
            return "买+卖"
        if self.round_sell_active:
            return "纯变现"
        if self.purchases > 0:
            return "纯采购"
        return "待机"

    # ── Structured Logging ───────────────────────────────────────────────────────

    def log_purchase(self, gold: int) -> None:
        k = self.projectors_per_purchase
        total_proj = self.purchases * k
        round_proj = self.round_purchases * k
        buy_sec = self.buy_seconds_live if self.rounds > 0 else self.round_buy_seconds_live
        rate, source, _, _ = self._compute_combined_metrics()
        t_sell = self.effective_sec_per_proj_sell
        v_eff = self.effective_gold_per_projector
        if rate is not None and source == "buy_est" and t_sell is not None and v_eff is not None:
            est_sell_sec = total_proj * t_sell
            est_net = round(self.completed_net_profit + round_proj * v_eff - self.round_buy_cost)
            LOG.info(
                "已购买完美投影仪，剩余金币 %d；累计买 %d 次（+%d 个），采购 %.1fs，预估卖时 %.1fs，"
                "预估净收益 %+d 金，预估综合速率 %+.2f 金币/min（%+.2f 金币/h）。",
                gold, self.purchases, total_proj, buy_sec, est_sell_sec,
                est_net, rate, rate * 60.0,
            )
        else:
            LOG.info(
                "已购买完美投影仪，剩余金币 %d；累计买 %d 次（+%d 个），采样预热中（采购 %.1fs）。",
                gold, self.purchases, total_proj, buy_sec,
            )

    def log_sell_batch(self, info: dict[str, float | int | None]) -> None:
        used = info.get("batch_used")
        g_inc = info.get("batch_gold")
        tot_used = int(info.get("total_used") or 0)
        rem = int(info.get("remaining") or 0)
        gold = info.get("gold")
        v_eff = info.get("gold_per_proj")
        eta = info.get("sell_eta_sec")
        rate = info.get("combined_rate")
        if used is not None and used > 0:
            batch_part = (
                f"本批消耗 {used} 个，+{g_inc} 金；"
                if g_inc is not None
                else f"本批消耗 {used} 个（金币待下批确认）；"
            )
        else:
            batch_part = ""
        rate_part = (
            f"综合净速率 {rate:+.2f} 金币/min（{rate * 60:+.2f} 金币/h）"
            if rate is not None
            else "综合速率计算中"
        )
        LOG.info(
            "批末结算（待售清零）：%s当前金币 %s；累计已用 %d 个，剩余 %d 个（预计还需 %s），"
            "单价 %s 金/个；计入前序买时 %s，%s。",
            batch_part,
            f"{gold}" if gold is not None else "未知",
            tot_used,
            rem,
            format_eta(eta if isinstance(eta, (int, float)) else None),
            f"{v_eff:.2f}" if v_eff is not None else "—",
            format_eta(self.round_buy_seconds_eq),
            rate_part,
        )

    def log(self, label: str) -> None:
        elapsed = self.elapsed
        if self.first is None or self.latest is None or elapsed <= 0:
            return
        initial = self.first[1]
        gold = self.latest[1]
        change = gold - initial
        rate, source, _, _ = self._compute_combined_metrics()
        kind = self.run_kind
        k = self.projectors_per_purchase

        parts = [
            f"{label}（{kind}）：累计耗时 {elapsed:.1f} 秒"
            f"（买 {self.buy_seconds_live:.1f}s / 卖 {self.sell_seconds_live:.1f}s）",
            f"金币 {initial} → {gold}，现金变化 {change:+d}",
        ]
        if self.purchases > 0:
            parts.append(f"购买 {self.purchases} 次（{self.purchases * k} 个）")
        if self.round_sell_active and self.round_sell_anchored:
            rem = self.round_remaining_projectors or 0
            v_eff = self.effective_gold_per_projector
            unit_gold = f"{v_eff:.2f}" if v_eff is not None else "—"
            parts.append(
                f"变现消耗 {self.round_projectors_used} 个，剩余 {rem} 个"
                f"（预计还需 {format_eta(self.sell_eta_sec)}，单价 {unit_gold} 金/个）"
            )
        if self.net_profit is not None:
            parts.append(f"等效净收益 {self.net_profit:+d}")

        if rate is not None:
            parts.append(f"综合速率（{self.rate_source_label}）{rate:+.2f} 金币/min（{rate * 60:+.2f} 金币/h）")
        else:
            parts.append(f"综合速率：{self.rate_source_label}")
        if self.paused_seconds_live >= 0.5:
            parts.append(f"累计暂停 {self.paused_seconds_live:.1f}s")

        LOG.info("%s。", "；".join(parts))
