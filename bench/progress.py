"""Lightweight terminal progress bars and colored output (stdlib only)."""

from __future__ import annotations

import os
import shutil
import sys
import time


def enable_ansi() -> bool:
    """Enable ANSI/VT escape processing on Windows consoles. Returns True if color is usable."""
    if not sys.stdout.isatty():
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint()
            if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                return False
            ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING)
            return True
        except Exception:
            return False
    return True


_COLOR = False


class C:
    """ANSI color codes; emptied out when color is disabled."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    CYAN = "\033[36m"
    GRAY = "\033[90m"

    @classmethod
    def disable(cls) -> None:
        for name in ("RESET", "BOLD", "DIM", "RED", "GREEN", "YELLOW", "BLUE", "CYAN", "GRAY"):
            setattr(cls, name, "")


def init_color(use_color: bool) -> None:
    global _COLOR
    _COLOR = use_color and enable_ansi()
    if not _COLOR:
        C.disable()


def term_width(default: int = 80) -> int:
    try:
        return shutil.get_terminal_size((default, 24)).columns
    except Exception:
        return default


class ProgressBar:
    """A carriage-return progress bar with elapsed time and ETA."""

    def __init__(self, total: int, label: str, width: int = 28):
        self.total = max(1, int(total))
        self.label = label
        self.width = width
        self.n = 0
        self.start = time.perf_counter()
        self._last_draw = 0.0
        self._done = False
        self._draw(force=True)

    def update(self, step: int = 1) -> None:
        self.n = min(self.total, self.n + step)
        now = time.perf_counter()
        # Throttle redraws to ~30 fps to avoid flooding slow terminals.
        if now - self._last_draw >= 0.033 or self.n >= self.total:
            self._draw()

    def _draw(self, force: bool = False) -> None:
        self._last_draw = time.perf_counter()
        frac = self.n / self.total
        filled = int(round(self.width * frac))
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = self._last_draw - self.start
        eta = (elapsed / frac - elapsed) if frac > 0 else 0.0
        label = self.label[:24].ljust(24)
        line = (
            f"\r  {C.CYAN}{label}{C.RESET} "
            f"{C.GRAY}[{C.GREEN}{bar}{C.GRAY}]{C.RESET} "
            f"{frac * 100:5.1f}%  "
            f"{C.DIM}{elapsed:5.1f}s elapsed, {eta:4.1f}s left{C.RESET}"
        )
        # Pad to clear any leftover characters from a longer previous line.
        pad = max(0, term_width() - _visible_len(line))
        sys.stdout.write(line + " " * pad)
        sys.stdout.flush()

    def finish(self, summary: str | None = None) -> None:
        if self._done:
            return
        self._done = True
        self.n = self.total
        elapsed = time.perf_counter() - self.start
        label = self.label[:24].ljust(24)
        bar = "#" * self.width
        tail = summary if summary is not None else f"done in {elapsed:.2f}s"
        line = (
            f"\r  {C.CYAN}{label}{C.RESET} "
            f"{C.GRAY}[{C.GREEN}{bar}{C.GRAY}]{C.RESET} "
            f"{C.GREEN}100.0%{C.RESET}  {C.BOLD}{tail}{C.RESET}"
        )
        pad = max(0, term_width() - _visible_len(line))
        sys.stdout.write(line + " " * pad + "\n")
        sys.stdout.flush()

    def __enter__(self) -> "ProgressBar":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finish()
        else:
            sys.stdout.write("\n")
            sys.stdout.flush()


def _visible_len(s: str) -> int:
    """Length of a string ignoring ANSI escape sequences."""
    out = 0
    i = 0
    while i < len(s):
        if s[i] == "\033":
            j = s.find("m", i)
            if j == -1:
                break
            i = j + 1
            continue
        if s[i] != "\r":
            out += 1
        i += 1
    return out


def color_enabled() -> bool:
    return _COLOR


class LiveDisplay:
    """Repaints a fixed block of lines in place (needs VT/ANSI); otherwise
    falls back to periodic snapshots so piped/no-color output stays readable."""

    def __init__(self):
        self.live = sys.stdout.isatty() and _COLOR
        self.lines = 0
        self._last_snapshot = 0.0

    def render(self, lines: list[str]) -> None:
        if self.live:
            if self.lines:
                sys.stdout.write(f"\033[{self.lines}A")  # cursor up to block start
            for ln in lines:
                pad = max(0, term_width() - _visible_len(ln))
                sys.stdout.write("\r" + ln + " " * pad + "\n")
            self.lines = len(lines)
            sys.stdout.flush()
        else:
            now = time.perf_counter()
            if now - self._last_snapshot >= 5.0:
                self._last_snapshot = now
                for ln in lines:
                    print(ln)
                print()


def header(text: str) -> None:
    line = "=" * min(term_width(), 64)
    print(f"\n{C.BOLD}{C.BLUE}{line}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}  {text}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}{line}{C.RESET}")


def section(text: str) -> None:
    print(f"\n{C.BOLD}{text}{C.RESET}")


def info(label: str, value: str) -> None:
    print(f"  {C.GRAY}{label:<22}{C.RESET}{value}")


def warn(text: str) -> None:
    print(f"{C.YELLOW}! {text}{C.RESET}")


def error(text: str) -> None:
    print(f"{C.RED}x {text}{C.RESET}")
