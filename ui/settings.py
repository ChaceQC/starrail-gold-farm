"""Persistent UI & automation settings stored in ui_settings.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from app_info import DATA_DIR
from farm import (
    ACTION_RETRIES,
    COPY_ANIMATION_PAUSE,
    COPY_BATCH_SELL_INTERVAL,
    COPY_SELL_INTERVAL,
    DEFAULT_RUN_MODE,
    POLL_INTERVAL,
    PROJECTOR_RECHECK_PAUSE,
    RUN_MODES,
    SELL_FULL_CHECK_INTERVAL,
    SELL_FULL_CHECK_ROUNDS,
    SELL_PANEL_TIMEOUT,
    SELL_RECHECK_PAUSE,
    SHOP_REFRESH_RELEASE_PAUSE,
    SHOP_REFRESH_SETTLE,
    SHOP_SAMPLE_GAP,
    FarmConfig,
)

SETTINGS_PATH = DATA_DIR / "ui_settings.json"


@dataclass(slots=True)
class UiSettings:
    # Automation timing & retry parameters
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

    # Run mode, batch limits, stop & safety conditions (0 = unlimited)
    run_mode: str = DEFAULT_RUN_MODE   # "sell_first" | "cycle" | "sell_only" | "buy_only"
    max_purchases_per_round: int = 0   # 0 = no additional purchase count limit
    copy_batch_sell_interval: int = COPY_BATCH_SELL_INTERVAL
    copy_sell_interval: int = COPY_SELL_INTERVAL  # 0 disables selling during copying
    max_rounds: int = 0
    target_gold: int = 0
    projectors_per_purchase: int = 0   # 0 = auto (baseline / auto-calibrate)
    pause_on_focus_loss: bool = True   # Auto-pause instead of stopping when game loses focus
    save_error_screenshots: bool = True
    file_log_debug: bool = False

    # UI preferences
    theme_mode: str = "light"  # "dark" | "light" | "system"
    show_overlays: bool = True
    show_hud_on_run: bool = True
    hud_opacity: int = 82
    hud_x: int = -1
    hud_y: int = -1
    watch_fps: int = 10
    log_min_level: str = "DEBUG"

    def to_farm_config(self) -> FarmConfig:
        return FarmConfig(
            poll_interval=self.poll_interval,
            copy_animation_pause=self.copy_animation_pause,
            projector_recheck_pause=self.projector_recheck_pause,
            sell_full_check_interval=self.sell_full_check_interval,
            sell_full_check_rounds=self.sell_full_check_rounds,
            sell_recheck_pause=self.sell_recheck_pause,
            sell_panel_timeout=self.sell_panel_timeout,
            action_retries=self.action_retries,
            shop_refresh_settle=self.shop_refresh_settle,
            shop_sample_gap=self.shop_sample_gap,
            shop_refresh_release_pause=self.shop_refresh_release_pause,
            run_mode=self.run_mode if self.run_mode in RUN_MODES else DEFAULT_RUN_MODE,
            max_purchases_per_round=max(0, self.max_purchases_per_round),
            copy_batch_sell_interval=self.copy_batch_sell_interval,
            copy_sell_interval=self.copy_sell_interval,
            max_rounds=self.max_rounds,
            target_gold=self.target_gold,
            projectors_per_purchase=self.projectors_per_purchase,
            pause_on_focus_loss=self.pause_on_focus_loss,
            save_error_screenshots=self.save_error_screenshots,
            file_log_debug=self.file_log_debug,
        )

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> UiSettings:
        defaults = cls()
        if not path.exists():
            return defaults
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return defaults
        if not isinstance(raw, dict):
            return defaults
        valid_fields = {f: getattr(defaults, f) for f in defaults.__slots__}
        for key, default_val in valid_fields.items():
            if key not in raw:
                continue
            val = raw[key]
            try:
                if isinstance(default_val, bool):
                    setattr(defaults, key, bool(val))
                elif isinstance(default_val, int):
                    setattr(defaults, key, int(val))
                elif isinstance(default_val, float):
                    setattr(defaults, key, float(val))
                elif isinstance(default_val, str):
                    setattr(defaults, key, str(val))
            except (TypeError, ValueError):
                pass
        if defaults.run_mode not in RUN_MODES:
            defaults.run_mode = DEFAULT_RUN_MODE
        if defaults.copy_batch_sell_interval < 1:
            defaults.copy_batch_sell_interval = COPY_BATCH_SELL_INTERVAL
        defaults.copy_sell_interval = max(0, defaults.copy_sell_interval)
        return defaults

    def save(self, path: Path = SETTINGS_PATH) -> None:
        try:
            path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
