"""Opt-in desktop usage records and best-effort delivery."""

import json
import winreg
from contextlib import closing
from hashlib import sha256
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from threading import Thread
from time import monotonic
from urllib.parse import urlsplit
from uuid import UUID, uuid4

_SEND_TIMEOUT = 2.0


def usage_destination(endpoint: str) -> tuple[str, int] | None:
    try:
        url = urlsplit(endpoint)
        host = url.hostname
        if (url.scheme == "https" and host and url.path == "/usage"
                and url.username is None and not url.query and not url.fragment):
            return host, url.port if url.port is not None else 443
    except ValueError:
        pass
    return None


def _device_id() -> str | None:
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Cryptography",
            access=winreg.KEY_QUERY_VALUE | winreg.KEY_WOW64_64KEY,
        ) as key:
            value, _ = winreg.QueryValueEx(key, "MachineGuid")
        if not isinstance(value, str):
            return None
        normalized = UUID(value.strip()).hex
    except (OSError, ValueError):
        return None
    return sha256(b"starrail-gold-farm/usage-device\0" + normalized.encode("ascii")).hexdigest()


def _post(path: Path, destination: tuple[str, int]) -> bool:
    try:
        body = path.read_bytes()
        with closing(HTTPSConnection(*destination, timeout=_SEND_TIMEOUT)) as connection:
            connection.request("POST", "/usage", body=body, headers={"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if response.status != 204:
                    return False
        path.unlink(missing_ok=True)
    except FileNotFoundError:
        return True
    except (OSError, HTTPException):
        return False
    return True


class UsageSession:
    """Record one app launch after the user has opted in."""

    def __init__(self, data_dir: Path, destination: tuple[str, int] | None) -> None:
        self._started = monotonic()
        self._device = _device_id()
        self._session_id = uuid4().hex
        self._destination = destination
        scope = sha256(f"{destination[0]}:{destination[1]}".encode("utf-8")).hexdigest() if destination else "local"
        queue = data_dir / "usage_stats" / scope
        self._launch = queue / f"{self._session_id}-0-launch.json"
        self._finish = queue / f"{self._session_id}-1-finish.json"
        if self._device is None:
            return
        self._record(self._launch, None)
        if self._destination is not None:
            Thread(target=self._send_pending, args=(self._destination,), daemon=True).start()

    def finish(self) -> None:
        if self._device is None:
            return
        self._record(self._finish, int(monotonic() - self._started))
        if self._destination is not None:
            sender = Thread(target=_post, args=(self._finish, self._destination), daemon=True)
            sender.start()
            sender.join(_SEND_TIMEOUT)

    def _record(self, path: Path, duration_seconds: int | None) -> None:
        payload = {
            "device_id": self._device,
            "session_id": self._session_id,
            "duration_seconds": duration_seconds,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            temporary.replace(path)
        except OSError:
            pass

    def _send_pending(self, destination: tuple[str, int]) -> None:
        try:
            pending = sorted(self._launch.parent.glob("*.json"), key=lambda path: (path != self._launch, path.name))
        except OSError:
            return
        # This session's finish gets its own attempt, even if replay is still working through an old queue.
        for path in pending:
            if path != self._finish and not _post(path, destination):
                break
