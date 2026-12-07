"""Unit and integration tests for starrail-gold-farm core engine, CV helpers, metrics, and UI."""

from __future__ import annotations

import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
FIXTURES_DIR = PROJECT_DIR / "tests" / "fixtures"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import desktop
import digits
import farm
import inventory
import metrics
import probe_background_input
import reserve
import shop
import vision
from ui import log_parser
from ui.settings import UiSettings


class FakeGame:
    """Deterministic fake GameWindow for fast unit tests of farm.py state machines."""

    def __init__(self, frames: list[np.ndarray], *, step_dt: float = 0.05) -> None:
        self._frames = list(frames)
        self._idx = 0
        self._seq = 0
        self._now = 100.0
        self._step_dt = step_dt
        self.paused_total_seconds = 0.0
        self.clicks: list[tuple[tuple[int, int], float]] = []
        self.drags: list[tuple[tuple[int, int], object]] = []
        self.drag_slow_flags: list[bool] = []
        self.escapes = 0
        self.parks = 0
        self.width = 1920
        self.height = 1080

    @property
    def latest_frame_seq(self) -> int:
        return self._seq

    def active_monotonic(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        self._now += max(0.0, seconds)

    def frame_with_seq(
        self,
        *,
        after_seq: int | None = None,
        fresh_timeout: float = 0.12,
    ) -> tuple[np.ndarray, int]:
        _ = after_seq, fresh_timeout
        img = self._frames[min(self._idx, len(self._frames) - 1)]
        if self._idx < len(self._frames) - 1:
            self._idx += 1
        self._seq += 1
        return img, self._seq

    def frame(self, *, after_seq: int | None = None, fresh_timeout: float = 0.12) -> np.ndarray:
        img, _ = self.frame_with_seq(after_seq=after_seq, fresh_timeout=fresh_timeout)
        return img

    def click(self, point: tuple[int, int], *, release_pause: float = 0.20) -> None:
        self.clicks.append((point, release_pause))
        self._now += 0.10 + release_pause

    def drag(
        self,
        start: tuple[int, int],
        finish,
        *,
        lift_for_sell: bool = False,
        park_after: bool = True,
        slow: bool = False,
    ) -> bool:
        resolved = finish() if callable(finish) else finish
        self.drags.append((start, resolved))
        self.drag_slow_flags.append(slow)
        self._now += (0.16 if slow else 0.12) if lift_for_sell else (0.14 if slow else 0.09)
        if park_after:
            self.parks += 1
        return True

    def escape(self) -> None:
        self.escapes += 1
        self._now += 0.06

    def park(self) -> None:
        self.parks += 1


class VisionAndCvTests(unittest.TestCase):
    def setUp(self) -> None:
        vision.clear_scale_cache()

    def test_clamp_rect_handles_negative_and_oob(self) -> None:
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        self.assertEqual(vision.clamp_rect(img, (-50, -10, 250, 150)), (0, 0, 200, 100))
        self.assertEqual(vision.clamp_rect(img, (180, 90, 50, 20)), (180, 90, 180, 90))

    def test_scale_cache_and_real_screenshots(self) -> None:
        after_path = FIXTURES_DIR / "first-frame-0300-affordable" / "01_first.png"
        cur_path = PROJECT_DIR / "samples" / "refresh-current.png"
        if not (after_path.exists() and cur_path.exists()):
            self.skipTest("Sample screenshots not present")

        after_img = cv2.imread(str(after_path))
        cur_img = cv2.imread(str(cur_path))

        title_after = shop.find_shop_title(after_img)
        title_cur = shop.find_shop_title(cur_img)
        self.assertIsNotNone(title_after)
        self.assertIsNotNone(title_cur)
        assert title_after is not None and title_cur is not None

        # Cached second call matches cleanly at same resolution
        title_after_cached = shop.find_shop_title(after_img)
        self.assertIsNotNone(title_after_cached)
        self.assertAlmostEqual(title_after.scale, title_after_cached.scale, places=3)

        # Fast local title check works under refresh flash and rejects non-shop frames
        self.assertTrue(shop.is_shop_title_visible(after_img, title_after))
        self.assertTrue(shop.is_shop_title_visible(cur_img, title_cur))
        self.assertFalse(shop.is_shop_title_visible(np.zeros_like(cur_img), title_cur))

        # Refresh flash ratio cleanly separates mid-flash vs settled shop
        self.assertGreater(shop.refresh_flash_ratio(after_img, title_after), 0.50)
        self.assertLess(shop.refresh_flash_ratio(cur_img, title_cur), 0.05)

        # Fingerprints distinguish frames and are 0 for identical frame
        fp_after = shop.offers_fingerprint(after_img, title_after)
        fp_cur = shop.offers_fingerprint(cur_img, title_cur)
        self.assertEqual(shop.offers_diff(fp_after, fp_after), 0.0)
        self.assertGreater(shop.offers_diff(fp_after, fp_cur), 15.0)

        # Gold OCR works cleanly on both screenshots
        self.assertEqual(digits.read_gold(after_img), 41)
        self.assertEqual(digits.read_gold(cur_img), 1258)

        # Reserve row reads all 9 empty slots cleanly on both screenshots (and cached layout matches)
        found_cur = reserve.locate_reserve_layout(cur_img)
        self.assertIsNotNone(found_cur)
        assert found_cur is not None
        layout_cur, slots_cur = found_cur
        self.assertEqual(reserve.read_reserve_slots(cur_img, layout_cur), slots_cur)
        slots_after = reserve.read_reserve(after_img)
        self.assertIsNotNone(slots_after)
        assert slots_after is not None
        self.assertEqual(len(slots_after), 9)
        self.assertFalse(any(s.occupied for s in slots_after))
        self.assertFalse(any(s.occupied for s in slots_cur))

        # Inject moderate sparkle noise (std ~16, motif destroyed) into slot 0 -> must NOT be false-occupied!
        noisy = cur_img.copy()
        sx, sy = slots_cur[0].point
        rng = np.random.default_rng(42)
        patch = rng.normal(loc=32.0, scale=15.0, size=(88, 68, 3)).clip(0, 255).astype(np.uint8)
        noisy[sy - 44:sy + 44, sx - 34:sx + 34] = patch
        self.assertIsNone(reserve.read_reserve(noisy))
        self.assertIsNone(reserve.read_reserve_slots(noisy, layout_cur))

    def test_projector_count_region_supports_six_digits_and_safe_read_quantity(self) -> None:
        m = vision.Match(x=10, y=20, w=36, h=33, score=0.95, scale=1.2)
        left, top, right, bottom = inventory.projector_count_region(m)
        self.assertLess(left, 0)  # Near left edge -> read_quantity must clamp safely without crashing
        self.assertEqual(right - left, round(50 * 1.2) + round(17 * 1.2))
        blank = np.zeros((200, 200, 3), dtype=np.uint8)
        self.assertIsNone(digits.read_quantity(blank, (left, top, right, bottom)))

        # Real capture with neighbor Employee Projector x3 immediately left of Perfect Projector x227
        cap_path = FIXTURES_DIR / "20261207_010201_154_copy_stuck_qty_227.png"
        if cap_path.exists():
            img = cv2.imread(str(cap_path))
            icon = inventory.find_projector(img)
            self.assertIsNotNone(icon)
            assert icon is not None
            reg = inventory.projector_count_region(icon)
            # Left bound must stay right of the adjacent slot's badge (which ends at x=1647)
            self.assertGreater(reg[0], 1647)
            self.assertEqual(digits.read_quantity(img, reg), 227)

    def test_nine_gold_employee_projector_rejected_even_when_washed_out(self) -> None:
        cap_path = FIXTURES_DIR / "20261207_005559_480_market_timeout_buy_1536_to_1527.png"
        if not cap_path.exists():
            self.skipTest("Debug capture not present")
        img = cv2.imread(str(cap_path))
        title = shop.find_shop_title(img)
        self.assertIsNotNone(title)
        assert title is not None
        self.assertIsNone(shop.find_offer(img, title))

        # Simulate bright white-pink refresh bleach over the 9-gold blue Employee Projector card
        bleached = img.copy()
        bleached[180:360, 1020:1260] = np.clip(bleached[180:360, 1020:1260].astype(np.int16) + 170, 0, 255).astype(np.uint8)
        self.assertIsNone(shop.find_offer(bleached, title))

    def test_live_first_frame_distinguishes_confirmed_suspected_and_employee(self) -> None:
        samples = FIXTURES_DIR / "first-frame-0300-affordable-check"
        if not samples.is_dir():
            self.skipTest("300 ms shop captures not present")
        for filename, expected in (
            ("05_first.png", ((898, 280), shop.OfferReview.NONE)),  # Perfect, middle slot
            ("09_first.png", (None, shop.OfferReview.NONE)),       # 9-gold Employee with the same device artwork
            ("10_first.png", (None, shop.OfferReview.PRICE_OBSCURED)),  # Perfect, right slot, price obscured
            ("10_second.png", ((1150, 280), shop.OfferReview.NONE)),
        ):
            with self.subTest(filename=filename):
                frame = cv2.imread(str(samples / filename))
                title = shop.find_shop_title(frame)
                assert title is not None
                self.assertEqual(shop.inspect_offer(frame, title), expected)
        scaled = cv2.resize(frame, (1600, 900), interpolation=cv2.INTER_AREA)
        title = shop.find_shop_title(scaled)
        assert title is not None
        self.assertEqual(shop.inspect_offer(scaled, title), ((959, 234), shop.OfferReview.NONE))

    def test_vision_viewport_scale_does_not_prune_differently_scaled_template(self) -> None:
        # Build a smooth structured frame containing template A at 1.0*base and template B at 1.25*base
        frame = np.full((900, 1600, 3), 25, dtype=np.uint8)
        tpl_a = np.zeros((40, 60, 3), dtype=np.uint8)
        cv2.rectangle(tpl_a, (6, 6), (54, 34), (220, 140, 40), -1)
        cv2.circle(tpl_a, (30, 20), 10, (40, 230, 200), -1)

        tpl_b = np.zeros((44, 64, 3), dtype=np.uint8)
        cv2.circle(tpl_b, (20, 22), 14, (240, 80, 180), -1)
        cv2.rectangle(tpl_b, (34, 8), (58, 36), (60, 220, 90), -1)

        # At 1600x900, base = 1.0 -> A is at 1.0x, B is at 1.25x
        frame[60:100, 80:140] = tpl_a
        b_resized = cv2.resize(tpl_b, (round(64 * 1.25), round(44 * 1.25)), interpolation=cv2.INTER_LINEAR)
        frame[300:300 + b_resized.shape[0], 500:500 + b_resized.shape[1]] = b_resized

        # First match A -> populates _VIEWPORT_SCALE with 1.0
        m_a = vision.find(frame, tpl_a, threshold=0.80)
        self.assertIsNotNone(m_a)
        assert m_a is not None
        self.assertAlmostEqual(m_a.scale, 1.0, places=2)
        # Now match B (which is at 1.25x, far from vp_scale=1.0) -> must NOT be falsely pruned!
        m_b = vision.find(frame, tpl_b, threshold=0.80)
        self.assertIsNotNone(m_b)
        assert m_b is not None
        self.assertAlmostEqual(m_b.scale, 1.25, places=2)

    def test_board_find_target_falls_back_to_back_row_when_front_row_empty(self) -> None:
        import board

        cap_path = FIXTURES_DIR / "20261207_010201_154_copy_stuck_qty_227.png"
        if not cap_path.exists():
            self.skipTest("Debug capture not present")
        img = cv2.imread(str(cap_path))
        front_pt = board.find_target(img)
        self.assertIsNotNone(front_pt)
        assert front_pt is not None
        self.assertLess(front_pt[1], 550)

        # Move the target portrait from front row into the back row (y=610) and clear the front row
        moved = img.copy()
        patch_crop = img[340:460, 1100:1220].copy()
        moved[340:460, 1100:1220] = 0
        moved[580:700, 1340:1460] = patch_crop
        back_pt = board.find_target(moved)
        self.assertIsNotNone(back_pt)
        assert back_pt is not None
        self.assertGreater(back_pt[1], 550)
        self.assertLess(back_pt[1], 780)

    def test_digits_glyphs_distinguish_all_zero_to_nine_including_small_five_and_six(self) -> None:
        # Every stored glyph template must match its own digit cleanly under both normal and gold modes.
        for digit, _aspect, raster in digits._GLYPHS:
            mask = raster >= 0.5
            self.assertEqual(digits._match_number([mask], gold=False), digit)
            self.assertEqual(digits._match_number([mask], gold=True), digit)


class MetricsTests(unittest.TestCase):
    def test_selling_ocr_overread_self_heals_after_three_consistent_reads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = metrics.MetricsStore(path=Path(td) / "metrics.json")
            stats = metrics.FarmStats(store=store, persist=False)
            self.assertTrue(stats.record(10000, stage="selling"))
            # Single-frame OCR over-read (+200 within single gain limit)
            self.assertTrue(stats.record(10200, stage="selling", max_single_gain=300))
            self.assertEqual(stats.current_gold, 10200)

            # Catastrophic single-digit truncation (4) is still rejected forever
            for _ in range(5):
                self.assertFalse(stats.record(4, stage="selling"))
            self.assertEqual(stats.current_gold, 10200)

            # 3 consistent reads of true gold 10062 self-heal the over-read
            self.assertFalse(stats.record(10062, stage="selling"))
            self.assertFalse(stats.record(10062, stage="selling"))
            self.assertTrue(stats.record(10062, stage="selling"))
            self.assertEqual(stats.current_gold, 10062)

    def test_stale_pending_cleared_when_board_opens_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = metrics.MetricsStore(path=Path(td) / "metrics.json")
            store.pending.projectors = 12000
            store.pending.buy_cost = 36000.0
            store.pending.buy_seconds = 12000.0
            stats = metrics.FarmStats(store=store, persist=False)
            stats.begin_round_buying()
            for _ in range(5):
                stats.record_purchase(100, cost=9)
            stats.begin_round_selling()
            # Exactly 5 * 3 = 15 projectors -> p_open == 0 -> stale pending must clear!
            stats.anchor_board_projectors(15)
            self.assertEqual(store.pending.projectors, 0)
            self.assertEqual(stats.round_opening_projectors, 0)

    def test_update_buy_baseline_returns_bool_and_smooths_price(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = metrics.MetricsStore(path=Path(td) / "metrics.json")
            self.assertFalse(store.update_buy_baseline(3, 3.0, 9.0))
            self.assertTrue(store.update_buy_baseline(30, 30.0, 90.0))
            self.assertAlmostEqual(store.baseline.purchase_price, 9.0)
            self.assertTrue(store.update_buy_baseline(30, 30.0, 100.0))
            # Smoothed: 0.7 * 9.0 + 0.3 * 10.0 = 9.3
            self.assertAlmostEqual(store.baseline.purchase_price, 9.3, places=3)

    def test_ema_baseline_scales_floor_for_tiny_short_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = metrics.MetricsStore(path=Path(td) / "metrics.json")
            store.baseline.sec_per_proj_buy = 0.95
            store.baseline.buy_samples = 57000
            # Tiny 9-projector run with noisy 3.0s/proj must NOT swing the 57k baseline by 10% (~0.20s).
            self.assertTrue(store.update_buy_baseline(9, 27.0, 27.0))
            self.assertLess(abs(store.baseline.sec_per_proj_buy - 0.95), 0.03)

            store.baseline.sec_per_proj_sell = 0.64
            store.baseline.gold_per_projector = 7.30
            store.baseline.sell_samples = 11000
            self.assertTrue(store.update_sell_baseline(20, 40.0, 140))
            self.assertLess(abs(store.baseline.sec_per_proj_sell - 0.64), 0.03)

    def test_record_sell_batch_does_not_poison_calibration_on_none_or_zero_gold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t = [0.0]
            store = metrics.MetricsStore(path=Path(td) / "metrics.json")
            stats = metrics.FarmStats(store=store, clock=lambda: t[0], persist=False)
            stats.record(1149, stage="any")
            stats.begin_round_selling(initial_occupied=0)
            stats.anchor_board_projectors(205)

            # Batch 1: 38 projectors consumed, OCR returns None -> must NOT write 38 -> +0 gold into _cal!
            t[0] = 20.0
            info1 = stats.record_sell_batch(None, 167)
            self.assertIsNotNone(info1)
            assert info1 is not None
            self.assertIsNone(info1["batch_gold"])
            self.assertEqual(stats._cal_used, 0)
            self.assertEqual(stats._cal_gold, 0)

            # Batch 2: another 61 projectors consumed, gold still stalled at 1149 -> still NOT poisoned!
            t[0] = 50.0
            info2 = stats.record_sell_batch(1149, 106)
            self.assertIsNotNone(info2)
            assert info2 is not None
            self.assertIsNone(info2["batch_gold"])
            self.assertEqual(stats._cal_used, 0)

            # Batch 3: gold finally settles at 2103 (+954 across all 99 + 30 = 129 projectors) -> reconciled cleanly!
            t[0] = 75.0
            info3 = stats.record_sell_batch(2103, 76)
            self.assertIsNotNone(info3)
            assert info3 is not None
            self.assertEqual(info3["batch_used"], 129)
            self.assertEqual(info3["batch_gold"], 954)
            self.assertEqual(stats._cal_used, 129)
            self.assertEqual(stats._cal_gold, 954)

    def test_large_ocr_overread_self_heals_after_six_reads_and_pending_reconciles_on_board(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = metrics.MetricsStore(path=Path(td) / "metrics.json")
            store.pending.projectors = 400
            store.pending.buy_cost = 1200.0
            store.pending.buy_seconds = 360.0
            stats = metrics.FarmStats(store=store, persist=False)

            # Ground-truth board stock is 100 (< 400 pending) -> proportionally trimmed to 100
            stats.note_initial_board_stock(100)
            self.assertEqual(store.pending.projectors, 100)
            self.assertAlmostEqual(store.pending.buy_cost, 300.0)

            # Poisoned extra-digit OCR over-read (50000 when true gold is 5000) heals after 6 identical reads
            self.assertTrue(stats.record(50000, stage="selling"))
            for _ in range(5):
                self.assertFalse(stats.record(5000, stage="selling"))
            self.assertTrue(stats.record(5000, stage="selling"))
            self.assertEqual(stats.current_gold, 5000)


class FarmStateMachineTests(unittest.TestCase):
    def _dummy_frame(self, val: int = 10) -> np.ndarray:
        return np.full((1080, 1920, 3), val, dtype=np.uint8)

    def test_scan_shop_offer_returns_after_one_frame_when_no_fallback_needed(self) -> None:
        frame = self._dummy_frame()
        title = vision.Match(960, 61, 139, 29, 0.9, 1.2)
        cfg = farm.FarmConfig(shop_refresh_settle=0.10, shop_sample_gap=0.04, save_error_screenshots=False)

        for title_visible, expected_offer in ((True, (645, 280)), (True, None), (False, None)):
            with self.subTest(title_visible=title_visible, expected_offer=expected_offer):
                game = FakeGame([frame])
                start_t = game.active_monotonic()
                with (
                    patch.object(farm, "is_shop_title_visible", return_value=title_visible),
                    patch.object(farm, "inspect_offer", return_value=(expected_offer, shop.OfferReview.NONE)),
                ):
                    offer, matched, in_shop = farm.scan_shop_offer(game, title, after_refresh=True, config=cfg)
                self.assertEqual(in_shop, title_visible)
                self.assertEqual(offer, expected_offer)
                self.assertIs(matched, frame)
                self.assertEqual(game.latest_frame_seq, 1)
                self.assertAlmostEqual(game.active_monotonic() - start_t, cfg.shop_refresh_settle, places=3)

    def test_wait_for_purchase_gold_uses_single_frame_polling(self) -> None:
        f1 = self._dummy_frame(10)
        f2 = self._dummy_frame(20)
        game = FakeGame([f1, f2])
        cfg = farm.FarmConfig(poll_interval=0.02, shop_sample_gap=0.20, save_error_screenshots=False)
        start_t = game.active_monotonic()
        with patch.object(farm, "read_gold", side_effect=[1000, 991]):
            gold, frame = farm.wait_for_purchase_gold(game, 1000, 991, config=cfg)
        self.assertEqual(gold, 991)
        self.assertIs(frame, f2)
        self.assertEqual(game.latest_frame_seq, 2)
        # Only 1 poll_interval elapsed (0.02s), never slept shop_sample_gap (0.20s).
        self.assertAlmostEqual(game.active_monotonic() - start_t, 0.02, places=3)

    def test_buy_until_low_caches_refresh_button_and_refreshes_immediately_after_purchase(self) -> None:
        # Frames: initial locate -> scan #1 (2 frames, empty) -> scan #2 (2 frames, hit) -> buy confirm (1 frame, -9)
        # -> scan #3 (2 frames, hit) -> buy confirm (1 frame, gold < 9 -> stop!)
        frames = [self._dummy_frame(i) for i in range(12)]
        game = FakeGame(frames)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        cfg = farm.FarmConfig(
            poll_interval=0.01,
            shop_refresh_settle=0.10,
            shop_sample_gap=0.03,
            shop_refresh_release_pause=0.05,
            save_error_screenshots=False,
        )
        title = vision.Match(960, 61, 139, 29, 0.9, 1.2)
        refresh_pt = (911, 512)
        offer_pt = (645, 280)

        # Initial locate sees gold=22, no offer.
        # Scan 1 (initial page): no offer -> click refresh.
        # Scan 2 (after refresh 1): offer found -> click offer -> gold drops to 13 -> click refresh immediately.
        # Scan 3 (after refresh 2): offer found -> click offer -> gold drops to 4 (< 9) -> exit without clicking refresh.
        gold_returns = [
            22,               # initial locate_market
            13,               # single-frame confirm purchase #1 (22 - 9)
            4,                # single-frame confirm purchase #2 (13 - 9 < 9)
        ]

        with (
            patch.object(farm, "find_shop_title", return_value=title) as mock_title,
            patch.object(farm, "find_refresh", return_value=refresh_pt) as mock_refresh,
            patch.object(farm, "is_shop_title_visible", return_value=True),
            patch.object(farm, "find_offer", return_value=None),
            patch.object(farm, "inspect_offer", side_effect=[
                (None, shop.OfferReview.NONE), (offer_pt, shop.OfferReview.NONE), (offer_pt, shop.OfferReview.NONE),
            ]),
            patch.object(farm, "read_gold", side_effect=gold_returns) as mock_gold,
        ):
            farm.buy_until_low(game, stats, config=cfg)

        # Title and refresh button were located ONLY ONCE on entry and cached thereafter!
        mock_title.assert_called_once()
        mock_refresh.assert_called_once()
        # Gold was only read on entry + single-frame purchase confirmations (not during empty refreshes).
        self.assertEqual(mock_gold.call_count, 3)
        self.assertEqual(stats.purchases, 2)
        self.assertEqual(stats.refreshes, 2)
        self.assertEqual(stats.current_gold, 4)
        # Click sequence: refresh -> buy -> refresh -> buy, all using release_pause=0.05.
        self.assertEqual(
            game.clicks,
            [
                (refresh_pt, 0.05),
                (offer_pt, 0.05),
                (refresh_pt, 0.05),
                (offer_pt, 0.05),
            ],
        )

    def test_buy_until_low_respects_max_purchases_cap_and_recovers_single_mismatch(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame] * 10)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        cfg = farm.FarmConfig(
            max_purchases_per_round=2,
            shop_refresh_settle=0.01,
            shop_sample_gap=0.01,
            shop_refresh_release_pause=0.05,
            save_error_screenshots=False,
        )
        title = vision.Match(960, 61, 139, 29, 0.9, 1.2)
        refresh_pt = (911, 512)
        offer_pt = (645, 280)

        # Sequence:
        # 1. initial locate: gold=1000, offer present
        # 2. buy #1 -> timeout! relocate -> unexpected gold=1010 (+10 anomaly -> recover cleanly, offer still present)
        # 3. retry buy #1 -> wait_for_purchase_gold returns 1001 -> purchases=1 -> clicks refresh
        # 4. scan after refresh -> offer present -> buy #2 -> wait_for_purchase_gold returns 992 -> purchases=2 -> cap hit, stops!
        locate_returns = [
            (1000, title, refresh_pt, offer_pt, frame),
            (1010, title, refresh_pt, offer_pt, frame),
        ]
        confirm_returns = [
            farm.WaitTimeout("timeout"),
            (1001, frame),
            (992, frame),
        ]

        def fake_confirm(*_a, **_kw):
            item = confirm_returns.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with (
            patch.object(farm, "locate_market", side_effect=locate_returns),
            patch.object(farm, "scan_shop_offer", return_value=(offer_pt, frame, True)),
            patch.object(farm, "wait_for_purchase_gold", side_effect=fake_confirm),
        ):
            farm.buy_until_low(game, stats, config=cfg)

        self.assertEqual(stats.round_purchases, 2)
        self.assertEqual(stats.current_gold, 992)
        # Bought (timed out), bought (#1), refreshed once, bought (#2) -> stopped without extra refresh.
        self.assertEqual(
            game.clicks,
            [
                (offer_pt, 0.05),
                (offer_pt, 0.05),
                (refresh_pt, 0.05),
                (offer_pt, 0.05),
            ],
        )

    def test_confirm_reserve_full_requires_consecutive_rounds_and_filters_single_flicker(self) -> None:
        frame = self._dummy_frame()
        full_slots = tuple(reserve.Slot((440 + i * 100, 911), True) for i in range(9))
        merged_slots = (reserve.Slot((440, 911), False),) + full_slots[1:]
        cfg = farm.FarmConfig(sell_full_check_interval=0.50, sell_full_check_rounds=3, poll_interval=0.01)

        # 1) 3 consecutive 9/9 reads -> confirmed True after 3 * 0.50s = 1.50s.
        game1 = FakeGame([frame] * 5)
        t0 = game1.active_monotonic()
        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "read_reserve", side_effect=[full_slots, full_slots, full_slots]),
            patch.object(farm, "is_reserve_full", return_value=False),
        ):
            ok, _, slots, _ = farm.confirm_reserve_full(game1, None, cfg)
        self.assertTrue(ok)
        self.assertEqual(sum(s.occupied for s in slots), 9)
        self.assertAlmostEqual(game1.active_monotonic() - t0, 1.50, places=3)

        # 2) Single-frame 8/9 flicker does NOT abort full-bench confirmation; 2 consecutive 8/9 reads DO.
        game2 = FakeGame([frame] * 8)
        t1 = game2.active_monotonic()
        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "read_reserve", side_effect=[full_slots, merged_slots, full_slots, full_slots, full_slots]),
            patch.object(farm, "is_reserve_full", return_value=False),
        ):
            ok_flicker, _, slots_f, _ = farm.confirm_reserve_full(game2, None, cfg)
        self.assertTrue(ok_flicker)
        self.assertEqual(sum(s.occupied for s in slots_f), 9)
        # 0.50 + 0.50 + 0.25 (open recheck) + 0.50 + 0.50 = 2.25s
        self.assertAlmostEqual(game2.active_monotonic() - t1, 2.25, places=3)

        # 3) Two consecutive 8/9 reads (with no toast) genuinely confirm an open slot -> returns False.
        game2b = FakeGame([frame] * 5)
        t1b = game2b.active_monotonic()
        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "read_reserve", side_effect=[full_slots, merged_slots, merged_slots]),
            patch.object(farm, "is_reserve_full", return_value=False),
        ):
            ok2, _, slots2, _ = farm.confirm_reserve_full(game2b, None, cfg)
        self.assertFalse(ok2)
        self.assertEqual(sum(s.occupied for s in slots2), 8)
        # 0.50 + 0.50 + 0.25 = 1.25s
        self.assertAlmostEqual(game2b.active_monotonic() - t1b, 1.25, places=3)

        # 4) Unreadable sparkle frame resets streak so 3 fresh consecutive full reads are still required.
        game3 = FakeGame([frame] * 8)
        t2 = game3.active_monotonic()
        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "read_reserve", side_effect=[full_slots, None, full_slots, full_slots, full_slots]),
            patch.object(farm, "is_reserve_full", return_value=False),
        ):
            ok3, _, _, _ = farm.confirm_reserve_full(game3, None, cfg)
        self.assertTrue(ok3)
        self.assertAlmostEqual(game3.active_monotonic() - t2, 2.50, places=3)

    def test_copy_and_sell_caches_sell_point_batch_sells_and_resumes_copy_if_bench_frees(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame] * 40)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        stats.record(1000, stage="selling")
        cfg = farm.FarmConfig(
            copy_animation_pause=0.02,
            projector_recheck_pause=0.02,
            sell_full_check_interval=0.50,
            sell_full_check_rounds=3,
            poll_interval=0.01,
            target_gold=1500,
            save_error_screenshots=False,
        )
        icon = vision.Match(1600, 140, 36, 33, 0.95, 1.2)
        full_slots = tuple(reserve.Slot((440 + i * 100, 911), True) for i in range(9))
        merged_slots = (reserve.Slot((440, 911), False),) + full_slots[1:]
        one_left = (reserve.Slot((440, 911), True),) + tuple(
            reserve.Slot((440 + i * 100, 911), False) for i in range(1, 9)
        )
        empty_slots = tuple(reserve.Slot((440 + i * 100, 911), False) for i in range(9))
        sell_pt = (96, 920)
        board_cache: dict[str, object] = {}

        # Flow:
        # 1. Copy drag #1 triggers full toast -> 9/9 confirm sees [9/9, 8/9, 8/9] (merged!) -> resumes copying!
        # 2. Copy drag #2 triggers full toast -> 9/9 confirm sees [9/9, 9/9, 9/9] -> starts batch sell of all 9 slots!
        # 3. Batch #1 drags all 9 slots (find_sell located ONLY ONCE for slot 0, cached for slots 1..8)
        #    -> post-batch scan finds 1 leftover slot -> Batch #2 sweeps the 1 leftover using cached sell_pt -> 0/9 empty!
        # 4. After 0/9 empty, the gold target is met; the five unused projectors are still present.
        reserve_reads = iter([
            full_slots, merged_slots, merged_slots,  # confirm #1 -> 2 consecutive 8/9 -> bench freed up!
            full_slots, full_slots, full_slots,      # confirm #2 -> 3/3 confirmed full!
            one_left,                                # post batch #1 -> 1 leftover
            empty_slots,                             # post batch #2 -> 0/9 empty!
        ])
        # Toast is True right after copy drag #1 & #2, False during confirm_reserve_full sub-full checks.
        toast_reads = iter([True, False, False, True])
        sell_panel_calls = [0]

        def fake_find_sell(_f):
            sell_panel_calls[0] += 1
            # Call #1 is locate_sell_once on the very first drag; subsequent calls are post-batch close checks (None).
            return sell_pt if sell_panel_calls[0] == 1 else None

        # find_projector calls:
        # 1) initial entry -> icon
        # 2) after confirm #1 freed up -> icon (resume copy!)
        # 3) after 0/9 bench sold empty -> icon (the full-bench drags consumed no stock)
        proj_returns = iter([icon, icon, icon])

        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "read_reserve", side_effect=lambda _f: next(reserve_reads)),
            patch.object(farm, "find_projector", side_effect=lambda _f, **_kw: next(proj_returns)),
            patch.object(farm, "read_quantity", return_value=5),
            patch.object(farm, "is_reserve_full", side_effect=lambda _f: next(toast_reads, False)),
            patch.object(farm, "find_sell", side_effect=fake_find_sell),
            patch.object(farm, "read_gold", return_value=1500) as mock_gold,
        ):
            reached = farm.copy_and_sell(
                game, frame, empty_slots, (1160, 398), stats, config=cfg, board_cache=board_cache,
            )

        self.assertTrue(reached)
        self.assertEqual(stats.round_remaining_projectors, 5)
        self.assertEqual(board_cache.get("sell_point"), sell_pt)
        # 2 copy drags + 9 batch drags + 1 sweep drag = 12 drags total.
        self.assertEqual(len(game.drags), 12)
        self.assertEqual(stats.sales, 9)
        # find_sell was only used once to locate the panel + twice for post-batch close checks (not 10 times!).
        self.assertEqual(sell_panel_calls[0], 3)
        # Gold was only read once at the 0/9 batch checkpoint (never per-slot during selling).
        self.assertEqual(mock_gold.call_count, 1)

    def test_copy_and_sell_retries_interval_after_merge(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame])
        stats = metrics.FarmStats(store=metrics.MetricsStore(), clock=game.active_monotonic, persist=False)
        stats.record(1000, stage="selling")
        icon = vision.Match(1600, 140, 36, 33, 0.95, 1.2)
        points = tuple((440 + 100 * i, 911) for i in range(9))
        layout = reserve.ReserveLayout(points, 34, 44, frame.shape[:2])
        occupied: set[int] = set()
        attempts = []
        copies = 0
        gold = 1000
        lifted = False

        def read_slots(_frame, _layout=layout):
            if copies == 15:  # The threshold coincides with unreadable merge animation.
                return None
            return tuple(reserve.Slot(point, i in occupied) for i, point in enumerate(points))

        def drag(start, finish, *, lift_for_sell=False, **_kwargs):
            nonlocal copies, gold, lifted
            if not lift_for_sell:
                copies += 1
                if copies == 1:
                    occupied.update((2, 4, 5, 6))
                return True
            lifted = True
            if callable(finish):
                finish()
            lifted = False
            source = points.index(start)
            attempts.append((copies, source))
            if copies > 16:
                occupied.remove(source)
                gold += 62
                if copies == 17:  # Other slots also merge as the sale completes.
                    occupied.difference_update((4, 5))
            return True

        with (
            patch.object(game, "drag", side_effect=drag),
            patch.object(farm, "locate_reserve_layout", side_effect=lambda view: (layout, slots) if (slots := read_slots(view)) else None),
            patch.object(farm, "read_reserve_slots", side_effect=read_slots),
            patch.object(farm, "read_reserve", side_effect=read_slots),
            patch.object(farm, "find_projector", side_effect=lambda *_a, **_k: icon if copies < 20 else None),
            patch.object(farm, "read_quantity", side_effect=lambda *_a: 20 - copies),
            patch.object(farm, "is_reserve_full", return_value=False),
            patch.object(farm, "find_sell", side_effect=lambda _f: (96, 920) if lifted else None),
            patch.object(farm, "read_gold", side_effect=lambda _f: gold),
        ):
            farm.copy_and_sell(
                game, frame, read_slots(frame), (1160, 398), stats, config=farm.FarmConfig(copy_sell_interval=15),
            )

        self.assertEqual(attempts, [(16, 2), (17, 2), (20, 6)])
        self.assertEqual(stats.sales, 2)

    def test_copy_and_sell_rejects_truncated_stock_in_copy_and_settlement(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame])
        stats = metrics.FarmStats(store=metrics.MetricsStore(), clock=game.active_monotonic, persist=False)
        stats.record(1000, stage="selling")
        icon = vision.Match(1600, 140, 36, 33, 0.95, 1.2)
        points = tuple((440 + 100 * i, 911) for i in range(9))
        layout = reserve.ReserveLayout(points, 34, 44, frame.shape[:2])
        qty, gold = 204, 1000
        occupied = lifted = False
        sales_at = []
        settled = []

        def slots(*_args):
            return tuple(reserve.Slot(point, occupied and i == 0) for i, point in enumerate(points))

        def quantity(*_args):
            if qty == 139 or (qty == 153 and not occupied):
                return qty % 100  # Missing hundreds digit during copying and after a sale.
            if qty in (130, 129):
                return qty + 1  # Delayed badge catches up by two units on the next drag.
            if qty == 125:
                return 97  # An unrelated reading must wait for the next valid one.
            return qty

        def drag(start, finish, *, lift_for_sell=False, **_kwargs):
            nonlocal qty, gold, occupied, lifted
            if not lift_for_sell:
                qty -= 1
                occupied = True
                return True
            lifted = True
            if callable(finish):
                finish()
            lifted = occupied = False
            copies = 204 - qty
            gold += 7 * (copies - (sales_at[-1] if sales_at else 0))
            sales_at.append(copies)
            return True

        record_batch = stats.record_sell_batch

        def record(gold, remaining):
            result = record_batch(gold, remaining)
            settled.append((result["batch_used"], result["remaining"], result["gold_per_proj"]))
            return result

        with (
            patch.object(game, "drag", side_effect=drag),
            patch.object(stats, "record_sell_batch", side_effect=record),
            patch.object(farm, "locate_reserve_layout", side_effect=lambda _f: (layout, slots())),
            patch.object(farm, "read_reserve_slots", side_effect=slots),
            patch.object(farm, "find_projector", side_effect=lambda *_a, **_k: icon if qty else None),
            patch.object(farm, "read_quantity", side_effect=quantity),
            patch.object(farm, "is_reserve_full", return_value=False),
            patch.object(farm, "find_sell", side_effect=lambda _f: (96, 920) if lifted else None),
            patch.object(farm, "read_gold", side_effect=lambda _f: gold),
        ):
            farm.copy_and_sell(game, frame, slots(), (1160, 398), stats, config=farm.FarmConfig(copy_batch_sell_interval=51))

        self.assertEqual(sales_at, [51, 102, 153, 204])
        self.assertEqual(settled, [(51, 153, 7), (51, 102, 7), (51, 51, 7), (51, 0, 7)])
        self.assertEqual(stats.copies, 204)
        self.assertEqual(stats.effective_gold_per_projector, 7)

    def test_copy_and_sell_stops_immediately_on_delayed_toast_probe_without_extra_drags(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame] * 40)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        stats.record(9900, stage="selling")
        cfg = farm.FarmConfig(
            copy_animation_pause=0.05,
            projector_recheck_pause=0.05,
            sell_full_check_interval=0.05,
            sell_full_check_rounds=2,
            poll_interval=0.01,
            target_gold=10000,
            save_error_screenshots=False,
        )
        icon = vision.Match(1600, 140, 36, 33, 0.95, 1.2)
        full_slots = tuple(reserve.Slot((440 + i * 100, 911), True) for i in range(9))
        empty_slots = tuple(reserve.Slot((440 + i * 100, 911), False) for i in range(9))

        # Drag #1 does not consume a projector (qty stays 100), initial post-drag check misses toast,
        # but immediate probe #1 catches the delayed full-bench toast -> MUST stop copying after ONLY 1 drag!
        toast_seq = iter([False, True])
        reserve_seq = iter([full_slots, full_slots, empty_slots])
        sell_calls = [0]

        def fake_find_sell(_f):
            sell_calls[0] += 1
            return (96, 920) if sell_calls[0] == 1 else None

        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "find_projector", return_value=icon),
            patch.object(farm, "read_quantity", return_value=100),
            patch.object(farm, "is_reserve_full", side_effect=lambda _f: next(toast_seq, False)),
            patch.object(farm, "read_reserve", side_effect=lambda _f: next(reserve_seq)),
            patch.object(farm, "find_sell", side_effect=fake_find_sell),
            patch.object(farm, "read_gold", return_value=10062),
        ):
            reached = farm.copy_and_sell(game, frame, empty_slots, (1160, 398), stats, config=cfg)

        self.assertTrue(reached)
        self.assertGreaterEqual(stats.current_gold or 0, 10000)
        # Exactly 1 copy drag + 9 sell drags = 10 drags (no repeated projector dragging after full!).
        self.assertEqual(len(game.drags), 10)

    def test_copy_and_sell_never_runs_3round_confirm_without_full_toast(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame] * 60)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        stats.record(9900, stage="selling")
        cfg = farm.FarmConfig(
            copy_animation_pause=0.01,
            projector_recheck_pause=0.02,
            sell_full_check_interval=0.05,
            sell_full_check_rounds=3,
            action_retries=1,
            poll_interval=0.01,
            target_gold=10000,
            save_error_screenshots=False,
        )
        icon = vision.Match(1600, 140, 36, 33, 0.95, 1.2)
        full_slots = tuple(reserve.Slot((440 + i * 100, 911), True) for i in range(9))
        empty_slots = tuple(reserve.Slot((440 + i * 100, 911), False) for i in range(9))

        # No full-bench toast ever appears: even when bench is 9/9, confirm_reserve_full MUST NOT run;
        # only after action_retries exhausts on stagnant qty does fallback force-sell directly.
        reserve_seq = iter([full_slots, full_slots, empty_slots])
        sell_calls = [0]

        def fake_find_sell(_f):
            sell_calls[0] += 1
            return (96, 920) if sell_calls[0] == 1 else None

        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "find_projector", return_value=icon),
            patch.object(farm, "find_target", return_value=(1160, 398)),
            patch.object(farm, "read_quantity", return_value=100),
            patch.object(farm, "is_reserve_full", return_value=False),
            patch.object(farm, "read_reserve", side_effect=lambda _f: next(reserve_seq)),
            patch.object(farm, "confirm_reserve_full") as mock_confirm,
            patch.object(farm, "find_sell", side_effect=fake_find_sell),
            patch.object(farm, "read_gold", return_value=10062),
        ):
            reached = farm.copy_and_sell(game, frame, empty_slots, (1160, 398), stats, config=cfg)

        self.assertTrue(reached)
        mock_confirm.assert_not_called()

    def test_batch_sell_invalidates_cached_sell_point_on_zero_progress(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame] * 20)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        cfg = farm.FarmConfig(
            sell_recheck_pause=0.01,
            poll_interval=0.01,
            action_retries=2,
            save_error_screenshots=False,
        )
        two_slots = tuple(reserve.Slot((440 + i * 100, 911), i < 2) for i in range(9))
        empty_slots = tuple(reserve.Slot((440 + i * 100, 911), False) for i in range(9))
        stale_sell_pt = (10, 10)
        fresh_sell_pt = (96, 920)
        board_cache: dict[str, object] = {"sell_point": stale_sell_pt}

        # Batch 1 uses stale_sell_pt -> post-batch scan still sees 2 occupied -> invalidates cache & re-reads ->
        # Batch 2 calls find_sell -> gets fresh_sell_pt -> post-batch scan sees 0/9 empty!
        reserve_reads = iter([two_slots, two_slots, empty_slots])
        find_sell_returns = iter([
            None,           # post-batch #1 check: panel closed
            fresh_sell_pt,  # batch #2 first drag: re-locate sell panel!
            None,           # post-batch #2 check: panel closed
        ])

        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "read_reserve", side_effect=lambda _f: next(reserve_reads)),
            patch.object(farm, "find_projector", return_value=None),
            patch.object(farm, "find_sell", side_effect=lambda _f: next(find_sell_returns)),
            patch.object(farm, "read_gold", return_value=2000),
        ):
            farm.copy_and_sell(
                game, frame, two_slots, (1160, 398), stats, config=cfg, board_cache=board_cache,
            )

        self.assertEqual(board_cache.get("sell_point"), fresh_sell_pt)
        self.assertEqual(stats.sales, 2)
        self.assertEqual(
            game.drags,
            [
                ((440, 911), stale_sell_pt),
                ((540, 911), stale_sell_pt),
                ((440, 911), fresh_sell_pt),
                ((540, 911), fresh_sell_pt),
            ],
        )

    def test_run_sell_only_never_opens_market(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame] * 10)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        cfg = farm.FarmConfig(run_mode="sell_only", poll_interval=0.01, save_error_screenshots=False)
        one_slot = (reserve.Slot((440, 911), True),) + tuple(
            reserve.Slot((440 + i * 100, 911), False) for i in range(1, 9)
        )

        with (
            patch.object(farm, "read_interface", return_value=(None, one_slot)),
            patch.object(farm, "find_projector", return_value=None),
            patch.object(farm, "read_gold", return_value=5000),
            patch.object(farm, "copy_and_sell", return_value=False) as mock_sell,
            patch.object(farm, "buy_until_low") as mock_buy,
        ):
            farm.run(game, shop_open=False, stats=stats, config=cfg)

        mock_sell.assert_called_once()
        mock_buy.assert_not_called()

    def test_read_final_gold_after_sell_self_heals_overread(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame] * 10)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        stats.record(10200, stage="selling")  # Previously over-read
        cfg = farm.FarmConfig(poll_interval=0.01)

        with patch.object(farm, "read_gold", return_value=10050):
            _, gold = farm._read_final_gold_after_sell(game, stats, cfg)
        self.assertEqual(gold, 10050)
        self.assertEqual(stats.current_gold, 10050)

    def test_wait_for_require_new_frame_skips_duplicate_seq(self) -> None:
        frame = self._dummy_frame()
        calls = [0]

        class StaleSeqGame(FakeGame):
            def __init__(self) -> None:
                super().__init__([frame] * 10)
                self._seqs = [1, 1, 1, 2, 2, 3]

            def frame_with_seq(self, *, after_seq=None, fresh_timeout=0.12):
                _ = after_seq, fresh_timeout
                s = self._seqs.pop(0) if self._seqs else 4
                self._seq = s
                return frame, s

        game = StaleSeqGame()
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        stats.record(10200, stage="selling")
        cfg = farm.FarmConfig(poll_interval=0.01)

        def fake_read(_f):
            calls[0] += 1
            return 10050

        with patch.object(farm, "read_gold", side_effect=fake_read):
            _, gold = farm._read_final_gold_after_sell(game, stats, cfg)
        self.assertEqual(gold, 10050)
        # Exactly 3 reads across seq 1, 2, 3 — duplicate seqs were skipped!
        self.assertEqual(calls[0], 3)

    def test_shop_scan_strictly_honors_settle_and_gap_without_extra_extension(self) -> None:
        first, second = self._dummy_frame(10), self._dummy_frame(20)
        title = vision.Match(960, 61, 139, 29, 0.9, 1.2)
        cfg = farm.FarmConfig(shop_refresh_settle=0.08, shop_sample_gap=0.04)
        game = FakeGame([first, first, second])
        capture = game.frame_with_seq
        _, initial_seq = capture()
        start_t = game.active_monotonic()
        samples = []

        def timed_capture(*, after_seq, fresh_timeout):
            samples.append((after_seq, game.active_monotonic() - start_t))
            if len(samples) == 1:
                game.sleep(0.01)
            return capture(after_seq=after_seq, fresh_timeout=fresh_timeout)

        def inspect(_frame, _title):
            game.sleep(0.02)
            return None, shop.OfferReview.NEEDS_REVIEW

        with (
            patch.object(game, "frame_with_seq", side_effect=timed_capture),
            patch.object(farm, "is_shop_title_visible", return_value=True),
            patch.object(farm, "inspect_offer", side_effect=inspect) as mock_inspect,
            patch.object(farm, "find_offer", return_value=(1140, 290)) as mock_offer,
        ):
            offer, matched, in_shop = farm.scan_shop_offer(
                game, title, after_refresh=True, after_seq=initial_seq, config=cfg,
            )

        self.assertTrue(in_shop)
        self.assertEqual(offer, (1140, 290))
        self.assertIs(matched, second)
        mock_inspect.assert_called_once_with(first, title)
        mock_offer.assert_called_once_with(second, title)
        self.assertEqual([seq for seq, _ in samples], [initial_seq, initial_seq + 1])
        self.assertAlmostEqual(samples[0][1], 0.08, places=3)
        self.assertAlmostEqual(samples[1][1], 0.13, places=3)
        self.assertAlmostEqual(game.active_monotonic() - start_t, 0.13, places=3)

    def test_shop_scan_recovers_obscured_prices_from_live_refreshes(self) -> None:
        samples = FIXTURES_DIR / "fast-refresh-phase-sweep"
        if not samples.is_dir():
            self.skipTest("Fast refresh captures not present")
        for first_name, second_name, gap, second_at, expected in (
            ("29_first.png", "29_second.png", 0.12, 0.43, (646, 280)),
            ("14_first.png", "14_later.png", 0.05, 0.40, (1150, 280)),
        ):
            with self.subTest(first=first_name):
                first = cv2.imread(str(samples / first_name))
                second = cv2.imread(str(samples / second_name))
                title = shop.find_shop_title(first)
                assert title is not None
                self.assertEqual(shop.inspect_offer(first, title), (None, shop.OfferReview.PRICE_OBSCURED))

                game = FakeGame([first, second])
                cfg = farm.FarmConfig(shop_refresh_settle=0.31, shop_sample_gap=gap)
                started = game.active_monotonic()
                capture = game.frame_with_seq
                sampled_at = []

                def timed_capture(*, after_seq, fresh_timeout):
                    sampled_at.append(game.active_monotonic() - started)
                    return capture(after_seq=after_seq, fresh_timeout=fresh_timeout)

                with patch.object(game, "frame_with_seq", side_effect=timed_capture):
                    offer, matched, in_shop = farm.scan_shop_offer(game, title, after_refresh=True, config=cfg)

                self.assertTrue(in_shop)
                self.assertEqual(offer, expected)
                self.assertIs(matched, second)
                self.assertEqual(len(sampled_at), 2)
                self.assertAlmostEqual(sampled_at[0], 0.31, places=3)
                self.assertAlmostEqual(sampled_at[1], second_at, places=3)

    def test_buy_until_low_handles_vanished_offer_gracefully_and_refreshes_after_purchase(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame] * 20)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        cfg = farm.FarmConfig(
            shop_refresh_settle=0.01,
            shop_sample_gap=0.01,
            shop_refresh_release_pause=0.03,
            save_error_screenshots=False,
        )
        title = vision.Match(960, 61, 139, 29, 0.9, 1.2)
        refresh_pt = (911, 512)
        offer1 = (645, 280)

        # 1) Initial locate has offer1 -> buy times out -> relocate finds gold unchanged & no offer (vanished #1)
        #    -> MUST NOT crash; refreshes cleanly!
        # 2) Next scan finds offer1 -> buys it (gold drops 20 -> 11) -> immediately clicks refresh (1 offer/page)!
        # 3) Next scan finds offer1 -> buys it (gold drops 11 -> 2 < 9) -> exits!
        locate_returns = [
            (20, title, refresh_pt, offer1, frame),
            (20, title, refresh_pt, None, frame),  # vanished #1 -> recoverable warning + refresh!
        ]
        confirm_returns = [
            farm.WaitTimeout("timeout"),
            (11, frame),
            (2, frame),
        ]

        def fake_confirm(*_a, **_kw):
            item = confirm_returns.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with (
            patch.object(farm, "locate_market", side_effect=locate_returns),
            patch.object(farm, "scan_shop_offer", return_value=(offer1, frame, True)),
            patch.object(farm, "wait_for_purchase_gold", side_effect=fake_confirm),
        ):
            farm.buy_until_low(game, stats, config=cfg)

        self.assertEqual(stats.purchases, 2)
        self.assertEqual(stats.refreshes, 2)
        self.assertEqual(stats.current_gold, 2)
        self.assertEqual(
            game.clicks,
            [
                (offer1, 0.03),
                (refresh_pt, 0.03),
                (offer1, 0.03),
                (refresh_pt, 0.03),
                (offer1, 0.03),
            ],
        )

    def test_buy_until_low_stops_after_three_consecutive_vanished_offers_and_reopens_closed_market(self) -> None:
        frame = self._dummy_frame()
        title = vision.Match(960, 61, 139, 29, 0.9, 1.2)
        refresh_pt = (911, 512)
        offer1 = (645, 280)
        cfg = farm.FarmConfig(
            shop_refresh_settle=0.01,
            shop_sample_gap=0.01,
            shop_refresh_release_pause=0.03,
            save_error_screenshots=False,
        )

        # 1) Three consecutive vanished-offer timeouts without any purchase -> stops safely.
        game1 = FakeGame([frame] * 20)
        stats1 = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        locate_seq = [
            (100, title, refresh_pt, offer1, frame),
            (100, title, refresh_pt, None, frame),
            (100, title, refresh_pt, None, frame),
            (100, title, refresh_pt, None, frame),
        ]
        with (
            patch.object(farm, "locate_market", side_effect=locate_seq),
            patch.object(farm, "scan_shop_offer", return_value=(offer1, frame, True)),
            patch.object(farm, "wait_for_purchase_gold", side_effect=farm.WaitTimeout("timeout")),
        ):
            with self.assertRaises(desktop.Stopped):
                farm.buy_until_low(game1, stats1, config=cfg)

        # 2) Unexpected shop close back to Lv.11 board -> automatically calls set_market(opened=True) and resumes!
        game2 = FakeGame([frame] * 20)
        stats2 = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        empty_slots = tuple(reserve.Slot((440 + i * 100, 911), False) for i in range(9))
        locate_seq2 = [
            (10, title, refresh_pt, None, frame),
            (10, title, refresh_pt, offer1, frame),
        ]
        with (
            patch.object(farm, "locate_market", side_effect=locate_seq2),
            patch.object(farm, "scan_shop_offer", return_value=(None, frame, False)),
            patch.object(farm, "read_reserve", return_value=empty_slots),
            patch.object(farm, "find_market_entry", return_value=(244, 263)),
            patch.object(farm, "set_market") as mock_set_market,
            patch.object(farm, "wait_for_purchase_gold", return_value=(1, frame)),
        ):
            farm.buy_until_low(game2, stats2, config=cfg)
        mock_set_market.assert_called_once()
        self.assertTrue(mock_set_market.call_args.kwargs.get("opened"))
        self.assertEqual(stats2.purchases, 1)

    def test_copy_and_sell_waits_for_projector_after_market_close_instead_of_exiting_early(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame] * 20)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        stats.begin_round_buying()
        stats.record_purchase(100, cost=9)  # round_purchases == 1 -> backpack MUST have projectors!
        cfg = farm.FarmConfig(poll_interval=0.01, copy_animation_pause=0.01, save_error_screenshots=False)
        empty_slots = tuple(reserve.Slot((440 + i * 100, 911), False) for i in range(9))
        icon = vision.Match(1671, 134, 43, 40, 0.96, 1.2)

        # Case 1: First 2 frames occluded by fading modal (None), 3rd frame reveals icon, then 1 drag uses it up.
        proj_seq = iter([None, None, icon, None, None])
        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "read_reserve", return_value=empty_slots),
            patch.object(farm, "find_projector", side_effect=lambda _f, **_kw: next(proj_seq, None)),
            patch.object(farm, "read_quantity", return_value=1),
            patch.object(farm, "is_reserve_full", return_value=False),
        ):
            farm.copy_and_sell(game, frame, empty_slots, (1160, 398), stats, config=cfg)
        self.assertEqual(len(game.drags), 1)
        self.assertEqual(stats.copies, 1)

        # Case 2: If projector NEVER appears after buying in this round -> must raise Stopped (not silently finish!)
        game2 = FakeGame([frame] * 60)
        stats2 = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        stats2.begin_round_buying()
        stats2.record_purchase(100, cost=9)
        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "find_projector", return_value=None),
        ):
            with self.assertRaises(desktop.Stopped):
                farm.copy_and_sell(game2, frame, empty_slots, (1160, 398), stats2, config=cfg)

    def test_confirm_reserve_full_terminates_at_overall_timeout_on_alternating_frames(self) -> None:
        frame = self._dummy_frame()
        full_slots = tuple(reserve.Slot((440 + i * 100, 911), True) for i in range(9))
        merged_slots = (reserve.Slot((440, 911), False),) + full_slots[1:]
        cfg = farm.FarmConfig(sell_full_check_interval=0.50, sell_full_check_rounds=3, poll_interval=0.01)
        game = FakeGame([frame] * 100)
        idx = [0]

        def alternating(_f):
            idx[0] += 1
            return full_slots if idx[0] % 2 == 1 else merged_slots

        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "read_reserve", side_effect=alternating),
            patch.object(farm, "is_reserve_full", return_value=False),
        ):
            _, _, slots, _ = farm.confirm_reserve_full(game, None, cfg)
        self.assertEqual(len(slots), 9)
        # Must terminate near max_wait (~12s) instead of looping forever!
        self.assertGreaterEqual(game.active_monotonic() - 100.0, 12.0)

    def test_batch_sell_checkpoint_polls_delayed_gold_animation_after_standard_speed_copy_retry(self) -> None:
        frame = self._dummy_frame()
        game = FakeGame([frame] * 40)
        stats = metrics.FarmStats(store=metrics.MetricsStore(), persist=False)
        stats.record(1149, stage="selling")
        cfg = farm.FarmConfig(
            copy_animation_pause=0.01,
            projector_recheck_pause=0.02,
            poll_interval=0.01,
            action_retries=2,
            save_error_screenshots=False,
        )
        icon = vision.Match(1671, 134, 43, 40, 0.96, 1.2)
        one_slot = (reserve.Slot((440, 911), True),) + tuple(
            reserve.Slot((440 + i * 100, 911), False) for i in range(1, 9)
        )
        empty_slots = tuple(reserve.Slot((440 + i * 100, 911), False) for i in range(9))

        # Drag #1 fails to consume; #2 consumes one (2 -> 1); #3 consumes the last projector.
        # The sale then waits through delayed gold reads [None, 1149, 1620, 1620].
        qty_seq = iter([2, 2, 2, 2, 1])
        proj_seq = iter([icon, icon, icon, None, None, None])
        reserve_seq = iter([one_slot, empty_slots])
        sell_calls = [0]

        def fake_sell(_f):
            sell_calls[0] += 1
            return (96, 920) if sell_calls[0] == 1 else None

        gold_seq = iter([None, 1149, 1620, 1620])
        with (
            patch.object(farm, "locate_reserve_layout", return_value=None),
            patch.object(farm, "find_projector", side_effect=lambda _f, **_kw: next(proj_seq, None)),
            patch.object(farm, "read_quantity", side_effect=lambda _f, _r: next(qty_seq, None)),
            patch.object(farm, "is_reserve_full", return_value=False),
            patch.object(farm, "read_reserve", side_effect=lambda _f: next(reserve_seq, empty_slots)),
            patch.object(farm, "find_sell", side_effect=fake_sell),
            patch.object(farm, "read_gold", side_effect=lambda _f: next(gold_seq, 1620)),
        ):
            farm.copy_and_sell(game, frame, empty_slots, (1160, 398), stats, config=cfg)

        self.assertEqual(game.drag_slow_flags[:3], [False, False, False])
        self.assertEqual(sum(start == icon.center for start, _ in game.drags), 3)
        # Rejected/stagnant drag #1 was NOT counted in stats.copies!
        self.assertEqual(stats.copies, 2)
        # Delayed batch gold settled cleanly at 1620 instead of +0!
        self.assertEqual(stats.current_gold, 1620)


class LogParserAndSettingsTests(unittest.TestCase):
    def test_log_parser_reads_both_debug_and_info_starts_and_rotated_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "farm.log"
            backup = Path(td) / "farm.log.1"
            backup.write_text(
                "2026-12-05 19:00:00.000+08:00 DEBUG 启动：自动运行\n"
                "2026-12-05 19:05:00.000+08:00 INFO 运行结束，刷金币效率（截至最近一次确认余额）（纯采购）："
                "累计耗时 300.0 秒（买 300.0s / 卖 0.0s）；金币 1000 → 910，现金变化 -90；购买 10 次（30 个）；"
                "综合速率（采购预估）+200.00 金币/min（+12000.00 金币/h）。\n",
                encoding="utf-8",
            )
            base.write_text(
                "2026-12-06 18:00:00.000+08:00 INFO 启动：自动运行\n"
                "2026-12-06 18:10:00.000+08:00 INFO 仅变现模式结束，刷金币效率（纯变现）："
                "累计耗时 600.0 秒（买 0.0s / 卖 600.0s）；金币 1000 → 5000，现金变化 +4000；"
                "综合速率（实际结算）+400.00 金币/min（+24000.00 金币/h）。\n",
                encoding="utf-8",
            )
            sessions = log_parser.parse_farm_log(base)
            self.assertEqual(len(sessions), 2)
            # Reversed chronological order: newest first
            self.assertEqual(sessions[0].started_at, "2026-12-06 18:00:00")
            self.assertEqual(sessions[0].end_gold, 5000)
            self.assertEqual(sessions[1].started_at, "2026-12-05 19:00:00")
            self.assertEqual(sessions[1].purchases, 10)

            # Second call hits cache identically
            sessions_cached = log_parser.parse_farm_log(base)
            self.assertEqual(len(sessions_cached), 2)

            # Signature tracks files cleanly and tiny chunk splits preserve exact line boundaries
            sig1 = log_parser.farm_log_signature(base)
            self.assertEqual(len(sig1), 2)
            log_parser._PARSE_CACHE.clear()
            log_parser._FILE_EVENTS_CACHE.clear()
            with patch.object(log_parser, "_SCAN_CHUNK_BYTES", 32):
                sessions_tiny = log_parser.parse_farm_log(base)
            self.assertEqual(len(sessions_tiny), 2)
            self.assertEqual(sessions_tiny[0].end_gold, 5000)
            self.assertEqual(sessions_tiny[1].purchases, 10)

    def test_log_parser_detects_new_sell_markers_and_accumulates_multi_round_usage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_file = Path(td) / "farm.log"
            log_file.write_text(
                # Session 1: pure sell aborted mid-way before any batch finished -> must be 纯变现, not 待机!
                "2026-12-07 01:01:00.000+08:00 INFO 启动：自动运行\n"
                "2026-12-07 01:01:01.000+08:00 INFO 投影仪数量 200，开始连续复制（缓存图标坐标 (1692, 154)）。\n"
                "2026-12-07 01:01:10.000+08:00 INFO 批量出售完成 5 位角色，待售行剩余 4。\n"
                "2026-12-07 01:01:12.000+08:00 ERROR 停止：已按 F8 停止。\n"
                # Session 2: 2 rounds -> projectors_used must sum (120 + 60 = 180), not overwrite to 60!
                "2026-12-07 02:00:00.000+08:00 INFO 启动：自动运行\n"
                "2026-12-07 02:02:00.000+08:00 INFO 批末结算（待售清零）：本批消耗 120 个，+900 金；当前金币 1000；"
                "累计已用 120 个，剩余 0 个（预计还需 0s），单价 7.50 金/个；结合前序买时 1m00s，综合净速率 +180.00 金币/min（+10800.00 金币/h）。\n"
                "2026-12-07 02:02:01.000+08:00 INFO 本轮结束，刷金币效率（完整轮次）：累计耗时 120.0 秒（买 60.0s / 卖 60.0s）；"
                "金币 400 → 1000，现金变化 +600；购买 40 次（120 个）；综合速率（实际结算）+180.00 金币/min（+10800.00 金币/h）。\n"
                "2026-12-07 02:04:00.000+08:00 INFO 批末结算（待售清零）：本批消耗 60 个，+450 金；当前金币 1200；"
                "累计已用 60 个，剩余 30 个（预计还需 20s），单价 7.50 金/个；结合前序买时 1m00s，综合净速率 +175.00 金币/min（+10500.00 金币/h）。\n",
                encoding="utf-8",
            )
            sessions = log_parser.parse_farm_log(log_file)
            self.assertEqual(len(sessions), 2)
            # Newest first: sessions[0] is Session 2, sessions[1] is Session 1
            self.assertEqual(sessions[0].rounds, 1)
            self.assertEqual(sessions[0].projectors_used, 180)
            self.assertTrue(sessions[1].saw_sell)
            self.assertEqual(sessions[1].run_kind, "纯变现")

    def test_cli_loads_farm_config_from_ui_settings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ui_settings.json"
            self.assertEqual(farm.load_farm_config_from_settings(p), UiSettings.load(p).to_farm_config())
            UiSettings(
                run_mode="sell_first",
                max_purchases_per_round=42,
                shop_refresh_settle=0.33,
                pause_on_focus_loss=False,
            ).save(p)
            cfg = farm.load_farm_config_from_settings(p)
            self.assertEqual(cfg.run_mode, "sell_first")
            self.assertEqual(cfg.max_purchases_per_round, 42)
            self.assertAlmostEqual(cfg.shop_refresh_settle, 0.33)
            self.assertFalse(cfg.pause_on_focus_loss)

    def test_pause_and_stop_hotkeys_ignore_modifiers(self) -> None:
        key_states: dict[int, int] = {desktop.VK_PAUSE_HOTKEY: 0, desktop.VK_STOP_HOTKEY: 0}
        with patch.object(desktop._win, "GetAsyncKeyState", side_effect=lambda vk: key_states.get(vk, 0)):
            ps = desktop.PauseState(allow_hotkey=True)
            # Ctrl+F7 must NOT toggle pause
            key_states[desktop.VK_PAUSE_HOTKEY] = 0x8001
            key_states[0x11] = 0x8000
            self.assertFalse(ps.poll_hotkey())
            self.assertFalse(ps.is_paused)
            # Release both, then bare F7 toggles pause
            key_states[desktop.VK_PAUSE_HOTKEY] = 0
            key_states[0x11] = 0
            self.assertFalse(ps.poll_hotkey())
            key_states[desktop.VK_PAUSE_HOTKEY] = 0x8001
            self.assertTrue(ps.poll_hotkey())
            self.assertTrue(ps.is_paused)

            # Ctrl+F8 must NOT trigger stop in GameWindow._check_stop_only
            gw = desktop.GameWindow.__new__(desktop.GameWindow)
            gw.stop_event = None
            gw._in_pause_wait = False
            gw.hwnd = 1
            key_states[desktop.VK_STOP_HOTKEY] = 0x8001
            key_states[0x11] = 0x8000
            gw._check_stop_only()  # Must not raise!
            # Bare F8 raises Stopped
            key_states[0x11] = 0
            with self.assertRaises(desktop.Stopped):
                gw._check_stop_only()

    def test_settings_roundtrip_and_background_game_signatures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ui_settings.json"
            s = UiSettings(
                run_mode="sell_only",
                max_purchases_per_round=250,
                shop_refresh_release_pause=0.09,
                sell_full_check_interval=0.65,
                sell_full_check_rounds=4,
                save_error_screenshots=False,
                file_log_debug=True,
                hud_x=120,
                hud_y=45,
            )
            s.save(p)
            loaded = UiSettings.load(p)
            self.assertEqual(loaded.run_mode, "sell_only")
            self.assertEqual(loaded.max_purchases_per_round, 250)
            self.assertAlmostEqual(loaded.shop_refresh_release_pause, 0.09)
            self.assertAlmostEqual(loaded.sell_full_check_interval, 0.65)
            self.assertEqual(loaded.sell_full_check_rounds, 4)
            self.assertFalse(loaded.save_error_screenshots)
            self.assertTrue(loaded.file_log_debug)
            self.assertEqual((loaded.hud_x, loaded.hud_y), (120, 45))

            cfg = loaded.to_farm_config()
            self.assertEqual(cfg.run_mode, "sell_only")
            self.assertEqual(cfg.max_purchases_per_round, 250)
            self.assertAlmostEqual(cfg.sell_full_check_interval, 0.65)
            self.assertEqual(cfg.sell_full_check_rounds, 4)

        # Verify probe_background_input method signatures match GameWindow
        import inspect
        sig_check = inspect.signature(probe_background_input.BackgroundGame._check)
        sig_click = inspect.signature(probe_background_input.BackgroundGame.click)
        self.assertIn("allow_pause", sig_check.parameters)
        self.assertIn("release_pause", sig_click.parameters)

    def test_defaults_match_current_user_values_and_global_hotkey_latch(self) -> None:
        from ui.widgets.settings_page import _TIMING_PRESETS

        s = UiSettings()
        self.assertAlmostEqual(s.poll_interval, 0.01)
        self.assertAlmostEqual(s.copy_animation_pause, 0.05)
        self.assertAlmostEqual(s.projector_recheck_pause, 0.30)
        self.assertAlmostEqual(s.sell_full_check_interval, 0.50)
        self.assertEqual(s.sell_full_check_rounds, 3)
        self.assertAlmostEqual(s.sell_recheck_pause, 0.80)
        self.assertAlmostEqual(s.sell_panel_timeout, 1.2)
        self.assertEqual(s.action_retries, 4)
        self.assertAlmostEqual(s.shop_refresh_settle, 0.30)
        self.assertAlmostEqual(s.shop_sample_gap, 0.08)
        self.assertAlmostEqual(s.shop_refresh_release_pause, 0.03)
        self.assertEqual(s.run_mode, "cycle")
        self.assertEqual(s.theme_mode, "light")
        self.assertEqual(s.log_min_level, "DEBUG")
        self.assertEqual(s.hud_opacity, 82)
        self.assertEqual(s.watch_fps, 10)
        # Balanced preset matches defaults exactly.
        for key, val in _TIMING_PRESETS["balanced"].items():
            if isinstance(val, float):
                self.assertAlmostEqual(getattr(s, key), val)
            else:
                self.assertEqual(getattr(s, key), val)

        # GlobalHotkeyLatch triggers on rising edge, debounces repeats, and ignores Ctrl+F5.
        key_states: dict[int, int] = {desktop.VK_START_HOTKEY: 0}
        with patch.object(desktop._win, "GetAsyncKeyState", side_effect=lambda vk: key_states.get(vk, 0)):
            latch = desktop.GlobalHotkeyLatch(desktop.VK_START_HOTKEY, debounce_sec=0.50)
            self.assertFalse(latch.poll())
            # Ctrl+F5 is ignored
            key_states[desktop.VK_START_HOTKEY] = 0x8001
            key_states[0x11] = 0x8000
            self.assertFalse(latch.poll())
            # Release both
            key_states[desktop.VK_START_HOTKEY] = 0
            key_states[0x11] = 0
            self.assertFalse(latch.poll())
            # Bare F5 triggers once
            key_states[desktop.VK_START_HOTKEY] = 0x8001
            self.assertTrue(latch.poll())
            # Holding F5 does not re-trigger
            self.assertFalse(latch.poll())


class GuiBehaviorTests(unittest.TestCase):
    def _make_isolated_window(self, td: str):
        from ui.main_window import MainWindow

        tmp = Path(td)
        return MainWindow(
            settings_path=tmp / "ui_settings.json",
            log_path=tmp / "farm.log",
            metrics_path=tmp / "farm_metrics.json",
        )

    def test_start_updates_ui_switches_to_dashboard_defaults_to_rate_and_global_f5(self) -> None:
        from PySide6.QtWidgets import QApplication
        from ui.controller import StatsSnapshot

        app = QApplication.instance() or QApplication([])
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(desktop, "inspect_game_window", return_value=None),
            patch("ui.controller.inspect_game_window", return_value=None),
        ):
            win = self._make_isolated_window(td)
            try:
                # 1) Dashboard chart defaults to rate, not gold.
                self.assertEqual(win._chart._active_mode, "rate")
                self.assertEqual(win._chart._seg.value, "rate")

                # 2) Settings page lazy-builds advanced section on expand and toggles busy without error.
                win._switch_page(3)
                app.processEvents()
                self.assertEqual(win._active_page, 3)
                self.assertFalse(win._settings_page._adv_built)
                win._settings_page.set_busy(True)
                win._settings_page.set_busy(False)
                win._settings_page._toggle_advanced()
                self.assertTrue(win._settings_page._adv_built)
                win._settings_page.set_busy(True)
                win._settings_page.set_busy(False)

                # 3) Card 3 title updates dynamically during selling vs buying, and new run resets stale KPIs.
                stats_sell = metrics.FarmStats(store=metrics.MetricsStore(path=Path(td) / "m2.json"), persist=False)
                stats_sell.record(5000, stage="any")
                stats_sell.begin_round_selling()
                stats_sell.anchor_board_projectors(50)
                win._apply_dashboard_stats(StatsSnapshot.from_stats(stats_sell))
                self.assertEqual(win._kpi_purchases._label.text(), "棋盘消耗投影仪")

                # 4) Starting farm from Settings page switches to Dashboard (page 0), resets stale KPIs & updates state.
                started_configs = []

                def fake_start_farm(cfg):
                    started_configs.append(cfg)
                    win._controller._set_mode("farming")

                with patch.object(win._controller, "start_farm", side_effect=fake_start_farm):
                    win._on_primary_clicked()
                    app.processEvents()

                self.assertEqual(len(started_configs), 1)
                self.assertEqual(win._active_page, 0)
                self.assertEqual(win._kpi_gold._value.text(), "—")
                self.assertEqual(win._kpi_purchases._label.text(), "累计购买投影仪")
                self.assertEqual(win._btn_primary.text(), "停止运行 (F8)")
                self.assertEqual(win._btn_primary.property("variant"), "danger")
                self.assertTrue(win._btn_pause.isVisibleTo(win))
                self.assertIn("自动运行中", win._mode_badge.text())
                self.assertTrue(win._settings_page._busy)

                # 5) Global F5 does NOT stop an already-running session; when idle, global F5 starts only
                #    when game or assistant window is foreground (blocked in unrelated apps!).
                win._on_global_start_hotkey()
                self.assertEqual(len(started_configs), 1)

                win._controller._set_mode("idle")
                app.processEvents()
                self.assertEqual(win._btn_primary.text(), "开始刷金币 (F5)")
                self.assertFalse(win._settings_page._busy)

                fired = []
                win._controller.start_hotkey_pressed.connect(lambda: fired.append(1))
                with (
                    patch.object(win._controller._start_hotkey, "poll", return_value=True),
                    patch("ui.controller.is_game_or_self_foreground", return_value=False),
                ):
                    win._controller._poll_global_hotkeys()
                self.assertEqual(fired, [])

                with (
                    patch.object(win._controller._start_hotkey, "poll", return_value=True),
                    patch("ui.controller.is_game_or_self_foreground", return_value=True),
                    patch.object(win._controller, "start_farm", side_effect=fake_start_farm),
                ):
                    win._switch_page(3)
                    app.processEvents()
                    win._controller._poll_global_hotkeys()
                    app.processEvents()
                self.assertEqual(len(fired), 1)
                self.assertEqual(len(started_configs), 2)
                self.assertEqual(win._active_page, 0)
                self.assertEqual(win._btn_primary.text(), "停止运行 (F8)")

                # 6) Atomic exclusive mode lock prevents double-entry while busy/farming.
                self.assertFalse(win._controller._try_enter_exclusive_mode("busy"))
            finally:
                win.close()
                app.processEvents()

    def test_floating_hud_restores_negative_multimonitor_coordinates(self) -> None:
        from PySide6.QtCore import QRect
        from PySide6.QtWidgets import QApplication
        from ui.widgets.floating_hud import FloatingHudWindow

        app = QApplication.instance() or QApplication([])

        class FakeScreen:
            def __init__(self, rect: QRect) -> None:
                self._rect = rect

            def availableGeometry(self) -> QRect:  # noqa: N802
                return self._rect

        left_monitor = FakeScreen(QRect(-1920, 0, 1920, 1040))
        primary_monitor = FakeScreen(QRect(0, 0, 1920, 1040))
        hud = FloatingHudWindow()
        try:
            with (
                patch.object(QApplication, "screens", return_value=[left_monitor, primary_monitor]),
                patch.object(QApplication, "primaryScreen", return_value=primary_monitor),
            ):
                hud.restore_position(-1200, 80)
                self.assertEqual(hud.pos().x(), -1200)
                self.assertEqual(hud.pos().y(), 80)

                # Unset sentinel (-1, -1) still defaults to primary screen top-center
                hud.restore_position(-1, -1)
                self.assertGreaterEqual(hud.pos().x(), 0)
        finally:
            hud.close()
            app.processEvents()

    def test_uncommitted_spinbox_edit_flushes_into_farm_config_on_start(self) -> None:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(desktop, "inspect_game_window", return_value=None),
            patch("ui.controller.inspect_game_window", return_value=None),
        ):
            win = self._make_isolated_window(td)
            try:
                win._switch_page(3)
                win._settings_page._toggle_advanced()
                sp = win._settings_page._sp_shop_settle
                sp.setKeyboardTracking(False)
                sp.lineEdit().setText("0.17 s")
                # Without pressing Enter or losing focus, starting via F5 must commit the typed value!
                started_configs = []
                with patch.object(win._controller, "start_farm", side_effect=lambda cfg: started_configs.append(cfg)):
                    win._on_primary_clicked()
                    app.processEvents()
                self.assertEqual(len(started_configs), 1)
                self.assertAlmostEqual(started_configs[0].shop_refresh_settle, 0.17, places=2)
            finally:
                win.close()
                app.processEvents()

    def test_page_switch_performance_guards_history_logs_and_deferred_updates(self) -> None:
        import time
        from PySide6.QtWidgets import QApplication, QHeaderView
        from ui.controller import StatsSnapshot, TelemetryPoint
        from ui.log_parser import HistoricalSession

        app = QApplication.instance() or QApplication([])
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(desktop, "inspect_game_window", return_value=None),
            patch("ui.controller.inspect_game_window", return_value=None),
        ):
            win = self._make_isolated_window(td)
            try:
                win.show()
                app.processEvents()

                # 1) History table must NOT use ResizeToContents (which causes 4-second O(N^2) freezes when visible).
                hdr = win._history_page._table.horizontalHeader()
                for col in range(7):
                    self.assertEqual(hdr.sectionResizeMode(col), QHeaderView.ResizeMode.Interactive)
                self.assertEqual(hdr.sectionResizeMode(7), QHeaderView.ResizeMode.Stretch)

                # Rendering 120 sessions while visible must stay fast and preserve selection across reloads.
                win._switch_page(2)
                app.processEvents()
                fake_sessions = [
                    HistoricalSession(
                        started_at=f"2026-12-07 01:{i // 60:02d}:{i % 60:02d}",
                        ended_at=f"2026-12-07 02:{i // 60:02d}:{i % 60:02d}",
                        run_kind="完整轮次" if i % 2 == 0 else "纯采购",
                        duration_sec=120.0 + i,
                        start_gold=1000,
                        end_gold=1500 + i,
                        gold_change=500 + i,
                        combined_rate_per_min=220.5,
                        rate_source_label="实际结算",
                        purchases=20 + i,
                        rounds=1 if i % 2 == 0 else 0,
                        stop_reason="" if i % 3 else "已按 F8 停止。",
                    )
                    for i in range(120)
                ]
                t0 = time.perf_counter()
                win._history_page.set_sessions(fake_sessions)
                app.processEvents()
                render_ms = (time.perf_counter() - t0) * 1000.0
                self.assertLess(render_ms, 400.0)
                self.assertEqual(win._history_page._table.rowCount(), 120)

                win._history_page._table.selectRow(7)
                win._history_page.set_sessions(fake_sessions)
                self.assertEqual(win._history_page._table.currentRow(), 7)

                # 2) Switching away from Page 0 pauses hidden dashboard preview & defers offscreen updates.
                self.assertFalse(win._controller.dashboard_visible)
                win._on_phase_changed("shopping", "正在黑市采购测试")
                self.assertEqual(win._pending_phase, ("shopping", "正在黑市采购测试"))
                self.assertEqual(win._hud._phase.text(), "黑市采购")

                # 3) Offscreen logs batch in memory without touching QPlainTextEdit until Page 1 is opened.
                win._log_panel.clear()
                for i in range(30):
                    win._on_log_received(f"03:00:{i:02d}.000", "INFO", f"测试批量日志 #{i}")
                self.assertEqual(win._log_panel._editor.toPlainText(), "")
                self.assertEqual(len(win._log_panel._pending_append), 30)

                win._switch_page(1)
                app.processEvents()
                self.assertEqual(len(win._log_panel._pending_append), 0)
                self.assertIn("测试批量日志 #29", win._log_panel._editor.toPlainText())

                # 4) EfficiencyChartWidget defers hidden table writes while in default rate view.
                win._switch_page(0)
                app.processEvents()
                self.assertTrue(win._controller.dashboard_visible)
                self.assertIsNone(win._pending_phase)
                self.assertIn("测试批量日志 #29", win._feed_lbl.text())

                win._chart.clear()
                for i in range(5):
                    win._on_telemetry_added(
                        TelemetryPoint(
                            timestamp=f"03:01:0{i}",
                            elapsed_sec=float(i * 10),
                            gold=2000 + i * 100,
                            est_rate_per_min=200.0,
                            actual_rate_per_min=210.0,
                            combined_rate_per_min=205.0,
                            rate_source="settled",
                            rate_source_label="实际结算",
                            phase_name="selling",
                            purchases=10,
                            rounds=1,
                            remaining_projectors=50 - i,
                            gold_per_projector=7.0,
                            eta_sec=100.0,
                        )
                    )
                self.assertEqual(win._chart._table.rowCount(), 0)
                win._chart._switch("table")
                self.assertEqual(win._chart._table.rowCount(), 5)

                # 5) Switching to Page 2 with unchanged farm.log signature does not re-emit history_loaded.
                emitted: list[int] = []
                win._controller.history_loaded.connect(lambda s: emitted.append(len(s)))
                win._controller._last_history_sig = log_parser.farm_log_signature(win._controller.log_path)
                win._switch_page(2)
                for _ in range(15):
                    app.processEvents()
                    time.sleep(0.01)
                self.assertEqual(emitted, [])
            finally:
                win.close()
                app.processEvents()

    def test_startup_dialogs_render_and_preserve_consent_defaults(self) -> None:
        from PySide6.QtWidgets import QApplication, QDialog, QLabel
        from ui.theme import THEME, build_stylesheet
        from ui.widgets.startup_dialogs import FirstUseNoticeDialog, UsageAgreementDialog

        app = QApplication.instance() or QApplication([])
        original_mode = THEME.mode
        try:
            for mode in ("light", "dark"):
                pal = THEME.set_mode(mode, emit=False)
                app.setStyleSheet(build_stylesheet(pal))

                remote_dlg = UsageAgreementDialog(("usage.example.com", 443))
                try:
                    self.assertEqual(remote_dlg.windowTitle(), "使用数据统计协议")
                    self.assertTrue(remote_dlg._refuse_btn.isDefault())
                    self.assertFalse(remote_dlg._agree_btn.isDefault())
                    labels = [lbl.text() for lbl in remote_dlg.findChildren(QLabel)]
                    self.assertIn("HTTPS 加密上传", labels)
                    self.assertFalse(any("usage.example.com" in text for text in labels))
                    self.assertTrue(any("绝不采集" in text for text in labels))

                    remote_dlg._agree_btn.click()
                    self.assertEqual(remote_dlg.result(), int(QDialog.DialogCode.Accepted))
                    remote_dlg._refuse_btn.click()
                    self.assertEqual(remote_dlg.result(), int(QDialog.DialogCode.Rejected))
                finally:
                    remote_dlg.close()

                local_dlg = UsageAgreementDialog(None)
                try:
                    labels = [lbl.text() for lbl in local_dlg.findChildren(QLabel)]
                    self.assertIn("仅限本机保存", labels)
                finally:
                    local_dlg.close()

                notice_dlg = FirstUseNoticeDialog()
                try:
                    self.assertEqual(notice_dlg.windowTitle(), "首次使用提示")
                    self.assertTrue(notice_dlg._confirm_btn.isDefault())
                    labels = [lbl.text() for lbl in notice_dlg.findChildren(QLabel)]
                    self.assertTrue(any("黑市主理人" in text for text in labels))
                    self.assertTrue(any("晶矿" in text for text in labels))
                    self.assertTrue(any("30% 额外获得" in text for text in labels))
                    notice_dlg._confirm_btn.click()
                    self.assertEqual(notice_dlg.result(), int(QDialog.DialogCode.Accepted))
                finally:
                    notice_dlg.close()
        finally:
            pal = THEME.set_mode(original_mode, emit=False)
            app.setStyleSheet(build_stylesheet(pal))
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
