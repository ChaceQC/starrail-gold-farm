"""Fast streaming parser for farm.log supporting both legacy and unified two-stage log formats."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

_TS_PREFIX = r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})[.,]\d+(?:\+08:00)? "

_START_RE = re.compile(_TS_PREFIX + r"(?:DEBUG|INFO) 启动：(.+)$")
_STOP_RE = re.compile(_TS_PREFIX + r"ERROR 停止：(.+)$")

# New unified efficiency summary line
_EFF_NEW_RE = re.compile(
    _TS_PREFIX
    + r"INFO (本轮结束|运行结束|仅变现模式结束)[^：]*（([^）]+)）：累计耗时 ([\d.]+) 秒"
    r"(?:（买 ([\d.]+)s / 卖 ([\d.]+)s）)?；金币 (\d+) → (\d+)，现金变化 ([+-]?\d+)"
)
_EFF_NEW_PROFIT_RE = re.compile(r"等效净收益 ([+-]?\d+)")
_EFF_NEW_RATE_RE = re.compile(r"综合速率（([^）]+)）([+-]?[\d.]+) 金币/min（([+-]?[\d.]+) 金币/h）")
_EFF_NEW_BUY_RE = re.compile(r"购买 (\d+) 次")
_EFF_NEW_SELL_RE = re.compile(r"变现消耗 (\d+) 个，剩余 (\d+) 个（预计还需 [^，]+，单价 ([\d.]+|—) 金/个）")

# Legacy efficiency summary line
_EFF_OLD_RE = re.compile(
    _TS_PREFIX
    + r"INFO (本轮结束|运行结束).*?：累计耗时 ([\d.]+) 秒，金币 (\d+) → (\d+)，余额变化 ([+-]?\d+)"
    r"(?:；启动库存 (\d+) 个，扣除 \d+ 金币，实际净收益 ([+-]?\d+))?"
    r"(?:，平均 ([+-]?[\d.]+) 金币/min（([+-]?[\d.]+) 金币/h）)?"
)

# New & legacy purchase lines
_BUY_NEW_RE = re.compile(
    r"累计买 (\d+) 次（\+(\d+) 个），采购 [\d.]+s，预估卖时 [\d.]+s，预估净收益 ([+-]?\d+) 金，"
    r"预估综合速率 ([+-]?[\d.]+) 金币/min"
)
_BUY_NEW_WARMUP_RE = re.compile(r"累计买 (\d+) 次（\+(\d+) 个），采样预热中")
_BUY_OLD_RE = re.compile(
    r"累计购买 (\d+) 个，预估收益 (\d+) 金币，预估效率 ([\d.]+) 金币/min"
)

# New clean-batch sell line
_BATCH_RE = re.compile(
    r"累计已用 (\d+) 个，剩余 (\d+) 个（预计还需 [^）]+），单价 ([\d.]+|—) 金/个；"
    r".*?(?:综合净速率 ([+-]?[\d.]+) 金币/min|综合速率计算中)"
)


@dataclass(slots=True)
class HistoricalSession:
    started_at: str
    ended_at: str = ""
    mode: str = "自动运行"
    run_kind: str = ""  # "完整轮次" | "买+卖" | "纯采购" | "纯变现" | "待机"
    duration_sec: float = 0.0
    buy_sec: float = 0.0
    sell_sec: float = 0.0
    start_gold: int | None = None
    end_gold: int | None = None
    gold_change: int | None = None
    net_profit: int | None = None
    # Unified full-cycle combined rate (new format, or settled full rounds)
    combined_rate_per_min: float | None = None
    rate_source_label: str = ""
    # Legacy / raw cash-flow fields retained for compatibility & transparent display
    rate_per_min: float | None = None
    rate_per_hour: float | None = None
    purchases: int = 0
    projectors_used: int = 0
    remaining_projectors: int | None = None
    gold_per_projector: float | None = None
    estimated_yield: int = 0
    estimated_rate_per_min: float | None = None
    rounds: int = 0
    saw_sell: bool = False
    is_new_format: bool = False
    stop_reason: str = ""


def _finalize_kind(s: HistoricalSession) -> None:
    if s.run_kind:
        return
    if s.rounds > 0:
        s.run_kind = "完整轮次"
    elif s.purchases > 0 and s.saw_sell:
        s.run_kind = "买+卖"
    elif s.saw_sell or (s.gold_change is not None and s.gold_change > 0 and s.purchases == 0):
        s.run_kind = "纯变现"
    elif s.purchases > 0 or (s.gold_change is not None and s.gold_change < 0):
        s.run_kind = "纯采购"
    else:
        s.run_kind = "待机"


_CACHE_LOCK = Lock()
_PARSE_CACHE: dict[tuple[Path, int], tuple[tuple[tuple[str, int, int], ...], list[HistoricalSession]]] = {}
_FILE_EVENTS_CACHE: dict[Path, tuple[int, int, tuple[str, ...]]] = {}
_EVENT_MARKERS_BYTES = (
    " 启动：".encode("utf-8"),
    "已购买完美投影仪".encode("utf-8"),
    "批末结算（待售清零）".encode("utf-8"),
    "批量出售完成".encode("utf-8"),
    "开始连续复制".encode("utf-8"),
    "已出售角色".encode("utf-8"),
    "准备出售角色".encode("utf-8"),
    "刷金币效率".encode("utf-8"),
    "ERROR 停止：".encode("utf-8"),
)
_SCAN_CHUNK_BYTES = 4 * 1024 * 1024


def _scan_chunk_event_lines(buf: bytes, out: list[str]) -> None:
    """Use C-level bytes.find() per marker to extract matching lines ~7x faster than line-by-line Python loops."""
    hits: list[int] = []
    for marker in _EVENT_MARKERS_BYTES:
        mlen = len(marker)
        pos = buf.find(marker)
        while pos >= 0:
            hits.append(pos)
            pos = buf.find(marker, pos + mlen)
    if not hits:
        return
    hits.sort()
    blen = len(buf)
    last_end = -1
    for pos in hits:
        if pos < last_end:
            continue
        ls = buf.rfind(b"\n", 0, pos) + 1
        le = buf.find(b"\n", pos)
        le = blen if le < 0 else le + 1
        out.append(buf[ls:le].decode("utf-8", errors="replace"))
        last_end = le


def _extract_event_lines(fpath: Path, size: int, mtime_ns: int) -> tuple[str, ...]:
    resolved = fpath.resolve()
    with _CACHE_LOCK:
        cached = _FILE_EVENTS_CACHE.get(resolved)
        if cached is not None and cached[0] == size and cached[1] == mtime_ns:
            return cached[2]

    lines: list[str] = []
    try:
        with fpath.open("rb") as handle:
            rem = b""
            while True:
                chunk = handle.read(_SCAN_CHUNK_BYTES)
                if not chunk:
                    if rem:
                        _scan_chunk_event_lines(rem, lines)
                    break
                buf = rem + chunk if rem else chunk
                last_nl = buf.rfind(b"\n")
                if last_nl < 0:
                    rem = buf
                    continue
                rem = buf[last_nl + 1:]
                _scan_chunk_event_lines(buf[:last_nl + 1], lines)
    except OSError:
        return ()

    result = tuple(lines)
    with _CACHE_LOCK:
        if len(_FILE_EVENTS_CACHE) > 32:
            _FILE_EVENTS_CACHE.clear()
        _FILE_EVENTS_CACHE[resolved] = (size, mtime_ns, result)
    return result


def _log_files_chronological(log_path: Path) -> list[Path]:
    """Return rotated backups (oldest first) followed by the active log_path."""
    files: list[Path] = []
    # RotatingFileHandler names backups farm.log.1, farm.log.2, ... (higher index = older).
    backups: list[tuple[int, Path]] = []
    parent = log_path.parent
    prefix = f"{log_path.name}."
    if parent.exists():
        for entry in parent.iterdir():
            if entry.name.startswith(prefix) and entry.is_file():
                suffix = entry.name[len(prefix):]
                if suffix.isdigit():
                    backups.append((int(suffix), entry))
    backups.sort(key=lambda item: item[0], reverse=True)
    files.extend(p for _, p in backups)
    if log_path.exists():
        files.append(log_path)
    return files


def farm_log_signature(log_path: Path) -> tuple[tuple[str, int, int], ...]:
    """Return a cheap (filename, size, mtime_ns) signature across farm.log and rotated backups."""
    sig_items: list[tuple[str, int, int]] = []
    for fpath in _log_files_chronological(log_path):
        try:
            st = fpath.stat()
            sig_items.append((fpath.name, st.st_size, st.st_mtime_ns))
        except OSError:
            continue
    return tuple(sig_items)


def parse_farm_log(log_path: Path, *, max_sessions: int = 200) -> list[HistoricalSession]:
    """Stream farm.log (and rotated backups) quickly with per-file event caching."""
    files = _log_files_chronological(log_path)
    if not files:
        return []

    file_stats: list[tuple[Path, int, int]] = []
    sig_items: list[tuple[str, int, int]] = []
    for fpath in files:
        try:
            st = fpath.stat()
            file_stats.append((fpath, st.st_size, st.st_mtime_ns))
            sig_items.append((fpath.name, st.st_size, st.st_mtime_ns))
        except OSError:
            continue
    sig = tuple(sig_items)
    cache_key = (log_path.resolve(), max_sessions)
    with _CACHE_LOCK:
        cached = _PARSE_CACHE.get(cache_key)
        if cached is not None and cached[0] == sig:
            return list(cached[1])

    sessions: list[HistoricalSession] = []
    current: HistoricalSession | None = None
    completed_rounds_used = 0
    current_round_used = 0

    try:
        for fpath, fsize, fmtime in file_stats:
            for line in _extract_event_lines(fpath, fsize, fmtime):
                if " 启动：" in line:
                    m = _START_RE.match(line)
                    if m:
                        mode = m.group(2).strip()
                        if mode == "自动运行":
                            if current is not None:
                                _finalize_kind(current)
                            current = HistoricalSession(started_at=m.group(1), ended_at=m.group(1), mode=mode)
                            completed_rounds_used = 0
                            current_round_used = 0
                            sessions.append(current)
                        else:
                            if current is not None:
                                _finalize_kind(current)
                            current = None
                            completed_rounds_used = 0
                            current_round_used = 0
                    continue

                if current is None:
                    continue

                if "已购买完美投影仪" in line:
                    current.ended_at = line[:19]
                    m = _BUY_NEW_RE.search(line)
                    if m:
                        current.is_new_format = True
                        current.purchases = int(m.group(1))
                        current.estimated_yield = int(m.group(3))
                        current.combined_rate_per_min = float(m.group(4))
                        current.rate_source_label = "采购预估"
                        current.estimated_rate_per_min = current.combined_rate_per_min
                        continue
                    m = _BUY_NEW_WARMUP_RE.search(line)
                    if m:
                        current.is_new_format = True
                        current.purchases = int(m.group(1))
                        continue
                    m = _BUY_OLD_RE.search(line)
                    if m:
                        current.purchases = int(m.group(1))
                        current.estimated_yield = int(m.group(2))
                        current.estimated_rate_per_min = float(m.group(3))
                        continue
                    current.purchases += 1
                elif "批末结算（待售清零）" in line:
                    current.saw_sell = True
                    current.is_new_format = True
                    current.ended_at = line[:19]
                    m = _BATCH_RE.search(line)
                    if m:
                        current_round_used = max(current_round_used, int(m.group(1)))
                        current.projectors_used = completed_rounds_used + current_round_used
                        current.remaining_projectors = int(m.group(2))
                        if m.group(3) != "—":
                            current.gold_per_projector = float(m.group(3))
                        if m.group(4) is not None:
                            current.combined_rate_per_min = float(m.group(4))
                            current.rate_source_label = "综合实时"
                elif (
                    "批量出售完成" in line
                    or "开始连续复制" in line
                    or "已出售角色" in line
                    or "准备出售角色" in line
                ):
                    current.saw_sell = True
                    current.ended_at = line[:19]
                elif "刷金币效率" in line:
                    m_new = _EFF_NEW_RE.match(line)
                    if m_new:
                        current.is_new_format = True
                        current.ended_at = m_new.group(1)
                        is_round_end = m_new.group(2) == "本轮结束"
                        if is_round_end:
                            current.rounds += 1
                        current.run_kind = m_new.group(3)
                        current.duration_sec = float(m_new.group(4))
                        if m_new.group(5) is not None:
                            current.buy_sec = float(m_new.group(5))
                        if m_new.group(6) is not None:
                            current.sell_sec = float(m_new.group(6))
                        current.start_gold = int(m_new.group(7))
                        current.end_gold = int(m_new.group(8))
                        current.gold_change = int(m_new.group(9))

                        mp = _EFF_NEW_PROFIT_RE.search(line)
                        if mp:
                            current.net_profit = int(mp.group(1))
                        mb = _EFF_NEW_BUY_RE.search(line)
                        if mb:
                            current.purchases = max(current.purchases, int(mb.group(1)))
                        ms = _EFF_NEW_SELL_RE.search(line)
                        if ms:
                            current.saw_sell = True
                            current_round_used = max(current_round_used, int(ms.group(1)))
                            current.projectors_used = completed_rounds_used + current_round_used
                            current.remaining_projectors = int(ms.group(2))
                            if ms.group(3) != "—":
                                current.gold_per_projector = float(ms.group(3))
                        if is_round_end:
                            completed_rounds_used += current_round_used
                            current_round_used = 0
                        mr = _EFF_NEW_RATE_RE.search(line)
                        if mr:
                            current.rate_source_label = mr.group(1)
                            current.combined_rate_per_min = float(mr.group(2))
                            current.rate_per_min = current.combined_rate_per_min
                            current.rate_per_hour = float(mr.group(3))
                        continue

                    m_old = _EFF_OLD_RE.match(line)
                    if m_old:
                        current.ended_at = m_old.group(1)
                        if m_old.group(2) == "本轮结束":
                            current.rounds += 1
                        current.duration_sec = float(m_old.group(3))
                        current.start_gold = int(m_old.group(4))
                        current.end_gold = int(m_old.group(5))
                        current.gold_change = int(m_old.group(6))
                        if m_old.group(8) is not None:
                            current.net_profit = int(m_old.group(8))
                        if m_old.group(9) is not None:
                            current.rate_per_min = float(m_old.group(9))
                        if m_old.group(10) is not None:
                            current.rate_per_hour = float(m_old.group(10))
                elif "ERROR 停止：" in line:
                    m = _STOP_RE.match(line)
                    if m:
                        current.stop_reason = m.group(1).strip()
                        current.ended_at = line[:19]
    except OSError:
        return []

    if current is not None:
        _finalize_kind(current)

    meaningful = [
        s for s in sessions
        if s.duration_sec > 0 or s.purchases > 0 or s.projectors_used > 0 or s.start_gold is not None or s.stop_reason
    ]
    meaningful.reverse()
    result = meaningful[:max_sessions]
    with _CACHE_LOCK:
        _PARSE_CACHE[cache_key] = (sig, list(result))
    return result
