"""Arwen's terminal looks — three skins, one per desktop theme.

  stardrift  a routed circuit board: her name etched on an IC, copper traces
             fanning out to gold vias, one net carrying a live signal
  widow      black and red: a corner web, a hanging widow, a red block cursor
  fernlight  sage and honey: fronds grown from an IFS fern, moss, blossoms

Palettes come from the kitty themes in ~/dotfiles/themes/<name>/kitty.conf.
A skin sets the palette roles, the rail glyphs, the prompt, the spinner and
the logo (a new board / web / fern every launch). Switch with /theme (saved
in config.json); "auto" follows the desktop theme symlink
(~/.local/state/theme/current) when it names one of these.

Pure presentation: no network, nothing stored here.
"""

from __future__ import annotations

import math
import os
import random
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.text import Text
from rich.theme import Theme


def _rgb(hexs: str) -> tuple[int, int, int]:
    h = hexs.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _mix(a: str, b: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    ra, ga, ba = _rgb(a)
    rb, gb, bb = _rgb(b)
    return "#%02X%02X%02X" % (round(ra + (rb - ra) * t), round(ga + (gb - ga) * t),
                              round(ba + (bb - ba) * t))


# ---------------------------------------------------------------------------
# Skins
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Skin:
    name: str
    blurb: str
    # palette roles
    text: str        # prose
    emph: str        # bold prose, her name
    rail: str        # her rail / voice
    node: str        # tool-call glyph
    tool: str        # tool name
    code: str        # inline code and fences
    warn: str        # confirms, warnings (rich "yellow")
    muted: str       # secondary text (rich "blue")
    faint: str       # structure: footers, hints (rich "dim")
    error: str       # rich "red"
    ok: str          # rich "green"
    info: str        # rich "cyan"
    plan: str        # plan-mode colour
    accent: str      # signal / glint / blossom
    # glyphs
    g_rail: str = "│"
    g_tool: str = "◇"
    g_result: str = "┊"
    g_ask: str = "◆"
    mark: str = "✦"
    prompt: tuple = ()                        # ((role, text), ...)
    spin: tuple = ("◜", "◠", "◝", "◞", "◡", "◟")
    think_word: str = "thinking"
    foot: tuple = ("╰ ", "   ", "")           # left, separator, right
    extra: dict = field(default_factory=dict)  # logo-only colours


def _waveform(pattern: str = "▁▁▔▔▁▔▁▁▁▔▔▔▁▔", width: int = 7) -> tuple:
    """Logic-analyzer frames: a clock-ish bit pattern scrolling left."""
    p = pattern * 2
    return tuple(p[i:i + width] for i in range(len(pattern)))


STARDRIFT = Skin(
    name="stardrift",
    blurb="circuit board — her name on an IC, traces routed to gold vias",
    text="#DCDCF5", emph="#F5F3FF", rail="#A68BFF", node="#FFE2A0", tool="#6BE3FF",
    code="#7CF0C5", warn="#FFB36B", muted="#8F93C9", faint="#5D5F8A", error="#FF5C8A",
    ok="#7CF0C5", info="#6BE3FF", plan="#C8B8FF", accent="#7CF0C5",
    g_rail="│", g_tool="◉─", g_result="╎", g_ask="◆", mark="◉",
    prompt=(("node", "  ◉"), ("rail", "─▸ ")),
    spin=_waveform(), think_word="routing",
    foot=("└──[ ", " │ ", " ]"),
    extra={"chip": "#8F93C9", "trace_dim": "#3D3A6A", "silk": "#5D5F8A"},
)

WIDOW = Skin(
    name="widow",
    blurb="black and red — a corner web, a hanging widow, a block cursor",
    text="#D4D4D4", emph="#FFFFFF", rail="#5A5A5A", node="#FF1E3C", tool="#FFFFFF",
    code="#B0C8B0", warn="#C9A66B", muted="#A8A8A8", faint="#6B6B6B", error="#FF5C70",
    ok="#8FA88F", info="#C8C8C8", plan="#D0506A", accent="#FF1E3C",
    g_rail="┃", g_tool="◆", g_result="╏", g_ask="▲", mark="◆",
    prompt=(("node", "  ❯ "),),
    spin=("⠁", "⠉", "⠋", "⠛", "⠟", "⠿", "⠟", "⠛", "⠋", "⠉"), think_word="weaving",
    foot=("┗━ ", " · ", ""),
    extra={"web": "#2E2E2E", "web_hi": "#4A4A4A", "thread": "#5A5A5A", "legs": "#A8A8A8",
           "fly": "#8FA88F"},
)

FERNLIGHT = Skin(
    name="fernlight",
    blurb="sage and honey — fern fronds, moss and blossoms",
    text="#E4E2D0", emph="#F4F1E4", rail="#798C64", node="#9CB380", tool="#8FB8B0",
    code="#A6CDBD", warn="#E6C178", muted="#8A937C", faint="#6B7560", error="#D0675A",
    ok="#9CB380", info="#8FB8B0", plan="#EAA7BA", accent="#EAA7BA",
    g_rail="│", g_tool="❧", g_result="┆", g_ask="◆", mark="❧",
    prompt=(("node", "  ❧ "),),
    spin=("⡀", "⣀", "⣄", "⣤", "⣦", "⣶", "⣷", "⣿", "⣶", "⣤", "⣀"), think_word="growing",
    foot=("╰─ ✿ ", " · ", ""),
    extra={"frond_lo": "#4F5C45", "frond_hi": "#B7C9A8", "moss": "#4A5A3F"},
)

SKINS: dict[str, Skin] = {s.name: s for s in (STARDRIFT, WIDOW, FERNLIGHT)}
DEFAULT_SKIN = "stardrift"


def desktop_theme(link: Path | None = None) -> str | None:
    """The desktop theme (fish `theme` function's symlink), if it's one of ours."""
    link = link or Path.home() / ".local" / "state" / "theme" / "current"
    try:
        name = Path(os.readlink(link)).name
    except OSError:
        return None
    return name if name in SKINS else None


def resolve(choice: str | None, link: Path | None = None) -> str:
    """'auto' → the desktop theme when it's one of ours, else the default."""
    choice = (choice or "auto").strip().lower()
    if choice in SKINS:
        return choice
    return (desktop_theme(link) if choice == "auto" else None) or DEFAULT_SKIN


def _rich_theme(s: Skin) -> Theme:
    # The rest of arwen.py speaks in rich's named colours ([cyan], [yellow]…).
    # Theme entries win over rich's built-in names, so this maps every one of
    # those onto the skin without touching ~200 call sites.
    return Theme({
        "cyan": s.info, "bold cyan": f"bold {s.info}",
        "green": s.ok, "bold green": f"bold {s.ok}",
        "yellow": s.warn, "bold yellow": f"bold {s.warn}",
        "red": s.error, "bold red": f"bold {s.error}",
        "magenta": s.plan, "blue": s.muted,
        "dim": s.faint,
    })


console = Console(highlight=False)
SKIN: Skin = STARDRIFT
_pushed = False

# Role names the rest of the code (and older call sites) use; rebound by apply().
STARLIGHT = TWILIGHT = LAGOON = EMBER = MOON = DUSK = ROSE = ""


def apply(choice: str | None = "auto") -> Skin:
    """Switch the live skin: palette roles, rich theme, rail, prompt, logo."""
    global SKIN, _pushed, STARLIGHT, TWILIGHT, LAGOON, EMBER, MOON, DUSK, ROSE
    SKIN = SKINS[resolve(choice)]
    STARLIGHT, TWILIGHT, LAGOON = SKIN.text, SKIN.rail, SKIN.tool
    EMBER, MOON, DUSK, ROSE = SKIN.warn, SKIN.muted, SKIN.faint, SKIN.error
    if _pushed:
        console.pop_theme()
    console.push_theme(_rich_theme(SKIN))
    _pushed = True
    return SKIN


apply(os.environ.get("ARWEN_THEME", "auto"))


def swatch(s: Skin) -> Text:
    """A row of palette blocks, for /theme."""
    out = Text()
    for c in (s.emph, s.rail, s.node, s.tool, s.code, s.warn, s.accent, s.error, s.faint):
        out.append("██", style=c)
    return out


# ---------------------------------------------------------------------------
# Her name — shared letterforms
# ---------------------------------------------------------------------------
# 8-px-tall letterforms, 1-px strokes. Rendered with half blocks, so one
# terminal row = two pixel rows and a vertical stroke (one column) reads the
# same weight as a horizontal one (half a row).
_GLYPHS = {
    "A": ["...#...",
          "..#.#..",
          "..#.#..",
          ".#...#.",
          ".#...#.",
          "#######",
          "#.....#",
          "#.....#"],
    "R": ["#####.",
          "#....#",
          "#....#",
          "#####.",
          "#.#...",
          "#..#..",
          "#...#.",
          "#....#"],
    "W": ["#.....#",
          "#.....#",
          "#.....#",
          "#..#..#",
          "#..#..#",
          "#.#.#.#",
          "##...##",
          "#.....#"],
    "E": ["######",
          "#.....",
          "#.....",
          "#####.",
          "#.....",
          "#.....",
          "#.....",
          "######"],
    "N": ["#.....#",
          "##....#",
          "#.#...#",
          "#..#..#",
          "#...#.#",
          "#....##",
          "#.....#",
          "#.....#"],
}
_TRACK = 2          # columns between letters
_HALF = {(0, 0): " ", (1, 0): "▀", (0, 1): "▄", (1, 1): "█"}
_BRAILLE_BITS = ((0, 0, 0x01), (0, 1, 0x02), (0, 2, 0x04), (1, 0, 0x08),
                 (1, 1, 0x10), (1, 2, 0x20), (0, 3, 0x40), (1, 3, 0x80))
_BIT = {(dx, dy): b for dx, dy, b in _BRAILLE_BITS}


def _name_bitmap(word: str = "ARWEN") -> list[list[int]]:
    rows = [[] for _ in range(8)]
    for i, ch in enumerate(word):
        for r, line in enumerate(_GLYPHS[ch]):
            if i:
                rows[r].extend([0] * _TRACK)
            rows[r].extend(1 if c == "#" else 0 for c in line)
    return rows


NAME = _name_bitmap()
NAME_W = len(NAME[0])


def _name_cell(row: int, x: int) -> str:
    return _HALF[(NAME[2 * row][x], NAME[2 * row + 1][x])]


def _plain_name(s: Skin, top: str, bottom: str) -> Text:
    out = Text()
    for r in range(4):
        out.append("   ")
        for x in range(NAME_W):
            out.append(_name_cell(r, x), style=f"bold {_mix(top, bottom, r / 3)}")
        out.append("\n")
    return out


class _Dots:
    """A braille canvas: 2×4 dots per cell, one colour per cell."""

    def __init__(self, cols: int, rows: int):
        self.cols, self.rows = cols, rows
        self.bits = [[0] * cols for _ in range(rows)]
        self.colour: dict[tuple[int, int], str] = {}
        self.blocked: set[tuple[int, int]] = set()

    def dot(self, x: float, y: float, colour: str | None = None) -> None:
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < self.cols * 2 and 0 <= yi < self.rows * 4):
            return
        cx, cy = xi // 2, yi // 4
        if (cx, cy) in self.blocked:
            return
        self.bits[cy][cx] |= _BIT[(xi % 2, yi % 4)]
        if colour:
            self.colour[(cx, cy)] = colour

    def line(self, x0: float, y0: float, x1: float, y1: float, colour: str | None = None) -> None:
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for i in range(n + 1):
            t = i / n
            self.dot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, colour)

    def char(self, cx: int, cy: int) -> str | None:
        b = self.bits[cy][cx]
        return chr(0x2800 + b) if b else None


# ---------------------------------------------------------------------------
# stardrift — the board
# ---------------------------------------------------------------------------
_U, _D, _L, _R = 1, 2, 4, 8
_STEP = {_U: (0, -1), _D: (0, 1), _L: (-1, 0), _R: (1, 0)}
_OPP = {_U: _D, _D: _U, _L: _R, _R: _L}
_TRACE_GLYPH = {
    _U | _D: "│", _L | _R: "─", _D | _L: "╮", _D | _R: "╭", _U | _L: "╯", _U | _R: "╰",
    _U: "│", _D: "│", _L: "─", _R: "─",
    _U | _D | _L: "┤", _U | _D | _R: "├", _L | _R | _U: "┴", _L | _R | _D: "┬",
    _U | _D | _L | _R: "┼",
}


class _Board:
    """Grid router: traces leave the chip's pins, run Manhattan legs with
    rounded corners, never cross (a blocked step ends the trace in a via)."""

    def __init__(self, cols: int, rows: int):
        self.cols, self.rows = cols, rows
        self.mask = [[0] * cols for _ in range(rows)]
        self.occ = [[False] * cols for _ in range(rows)]
        self.net: dict[tuple[int, int], int] = {}
        self.marks: dict[tuple[int, int], tuple[str, str]] = {}   # cell → (char, role)
        self.nets = 0

    def free(self, x: int, y: int) -> bool:
        return 0 <= x < self.cols - 1 and 0 <= y < self.rows and not self.occ[y][x]

    def block(self, x0: int, y0: int, x1: int, y1: int) -> None:
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if 0 <= x < self.cols and 0 <= y < self.rows:
                    self.occ[y][x] = True

    def route(self, x: int, y: int, came: int, legs: list[tuple[int, int]]) -> bool:
        """First cell (x, y) next to a pin (`came` points back at it), then legs."""
        if not self.free(x, y):
            return False
        net = self.nets
        self.nets += 1
        self.occ[y][x] = True
        self.mask[y][x] |= came
        self.net[(x, y)] = net
        steps = 1
        for d, n in legs:
            for _ in range(n):
                dx, dy = _STEP[d]
                nx, ny = x + dx, y + dy
                # stop one short of anything already there: keeps a gap
                ahead = (nx + dx, ny + dy)
                if not self.free(nx, ny) or (
                        0 <= ahead[0] < self.cols and 0 <= ahead[1] < self.rows
                        and self.occ[ahead[1]][ahead[0]] and (ahead not in self.net
                                                              or self.net[ahead] != net)):
                    self.marks[(x, y)] = ("●", "via")
                    return True
                self.mask[y][x] |= d
                self.mask[ny][nx] |= _OPP[d]
                self.occ[ny][nx] = True
                self.net[(nx, ny)] = net
                x, y = nx, ny
                steps += 1
        self.marks[(x, y)] = ("●" if steps > 2 else "•", "via")
        return True


def _logo_board(width: int, seed: int | None, s: Skin) -> Text:
    rnd = random.Random(seed)
    left = 2
    bw = NAME_W + 6                       # the IC, borders included
    above, below = 3, 2
    rows = above + 6 + below
    if width < left + bw + 8:
        return _plain_name(s, s.emph, s.rail)
    b = _Board(width, rows)
    x0, x1 = left, left + bw - 1
    y0, y1 = above, above + 5
    b.block(x0, y0, x1, y1)
    pins_top: set[int] = set()
    pins_bot: set[int] = set()
    pins_right: set[int] = set()

    def fan(xs: list[int], up: bool) -> None:
        """Pins on one edge: the left half turn left, the right half turn
        right, the outermost pins turning closest to the chip — no crossings."""
        mid = (x0 + x1) / 2
        lefts = sorted(x for x in xs if x < mid)
        rights = sorted((x for x in xs if x >= mid), reverse=True)
        span = above if up else below
        for group, d in ((lefts, _L), (rights, _R)):
            for i, px in enumerate(group):
                k = min(i, span - 1)              # 0 = turn next to the chip
                run = k + 1 if up else k + 1
                first = (px, y0 - 1) if up else (px, y1 + 1)
                vert = _U if up else _D
                far = rnd.randint(4, 12) if d == _L else rnd.randint(5, 22)
                if b.route(first[0], first[1], _D if up else _U,
                           [(vert, run - 1), (d, far)]):
                    (pins_top if up else pins_bot).add(px)

    cand = list(range(x0 + 3, x1 - 1, 3))
    fan(sorted(rnd.sample(cand, min(len(cand), rnd.randint(6, 8)))), up=True)
    fan(sorted(rnd.sample(cand, min(len(cand), rnd.randint(4, 6)))), up=False)

    # right edge: the upper pins bend up, the lower bend down; the pin nearest
    # the bend direction bends first so the fan never crosses itself
    for i, py in enumerate((y0 + 1, y0 + 2)):
        a = 2 + i * 3 + rnd.randint(0, 2)
        if b.route(x1 + 1, py, _L, [(_R, a), (_U, rnd.randint(1, 4)), (_R, rnd.randint(2, 14))]):
            pins_right.add(py)
    for i, py in enumerate((y1 - 1, y1 - 2)):
        a = 2 + i * 3 + rnd.randint(0, 2)
        if b.route(x1 + 1, py, _L, [(_R, a), (_D, rnd.randint(1, 3)), (_R, rnd.randint(2, 14))]):
            pins_right.add(py)

    # silkscreen and furniture, only where the copper left room
    def silk(x: int, y: int, label: str, role: str = "silk") -> None:
        if all(b.free(x + i, y) for i in range(len(label))) and x + len(label) < width:
            for i, ch in enumerate(label):
                b.marks[(x + i, y)] = (ch, role)
                b.occ[y][x + i] = True

    silk(x0, y0 - 1, "U1")
    for corner in ((width - 3, 0), (width - 3, rows - 1)):
        silk(*corner, "◎", "hole")
    for label in ("TP1", "C7", "R12", "J3"):
        for _ in range(12):
            x, y = rnd.randrange(x1 + 2, width - 5), rnd.randrange(rows)
            if all(b.free(x + i, y) and b.free(x + i, max(0, y - 1)) for i in range(-1, len(label) + 1)):
                silk(x, y, label)
                break

    live = rnd.randrange(b.nets) if b.nets else -1
    trace_lo = s.extra["trace_dim"]
    out = Text()
    for y in range(rows):
        for x in range(width):
            if x0 <= x <= x1 and y0 <= y <= y1:
                out.append(*_chip_cell(x - x0, y - y0, bw, s, pins_top, pins_bot, pins_right,
                                       x, y))
                continue
            if (x, y) in b.marks:
                ch, role = b.marks[(x, y)]
                if role == "via":
                    on = b.net.get((x, y)) == live
                    out.append(ch, style=f"bold {s.accent}" if on else s.node)
                elif role == "hole":
                    out.append(ch, style=s.extra["chip"])
                else:
                    out.append(ch, style=s.extra["silk"])
                continue
            m = b.mask[y][x]
            if not m:
                out.append(" ")
                continue
            if b.net.get((x, y)) == live:
                style = s.accent
            else:
                hue = _mix(s.rail, s.tool, x / width)
                style = _mix(trace_lo, hue, 0.55 + 0.45 * (1 - abs(y - (y0 + y1) / 2) / rows))
            out.append(_TRACE_GLYPH.get(m, "·"), style=style)
        out.append("\n")
    return out


def _chip_cell(cx: int, cy: int, bw: int, s: Skin, top: set, bot: set, right: set,
               x: int, y: int) -> tuple[str, str]:
    """One cell of the IC package: border, pins (gold), pin-1 dot, etched name."""
    border = s.extra["chip"]
    last = bw - 1
    if cy == 0:
        if cx in (0, last):
            return ("┌" if cx == 0 else "┐", border)
        return ("┴", s.node) if x in top else ("─", border)
    if cy == 5:
        if cx in (0, last):
            return ("└" if cx == 0 else "┘", border)
        return ("┬", s.node) if x in bot else ("─", border)
    if cx == 0:
        return ("│", border)
    if cx == last:
        return ("├", s.node) if y in right else ("│", border)
    if cx == 1 and cy == 1:
        return ("•", s.node)                       # pin 1
    nx = cx - 3
    if 0 <= nx < NAME_W:
        row = cy - 1
        return (_name_cell(row, nx), f"bold {_mix(s.emph, s.rail, row / 3.4)}")
    return (" ", "")


# ---------------------------------------------------------------------------
# widow — the web
# ---------------------------------------------------------------------------
def _logo_web(width: int, seed: int | None, s: Skin) -> Text:
    rnd = random.Random(seed)
    left, above, rows = 3, 3, 10
    cursor_w = 3
    band_x1 = left + NAME_W + 2 + cursor_w + 2
    if width < band_x1 + 14:
        return _plain_name(s, s.emph, s.muted)
    c = _Dots(width, rows)
    for cy in range(above - 1, above + 5):          # the name's clear band
        for cx in range(left - 1, band_x1):
            c.blocked.add((cx, cy))

    # spokes from an anchor just past the top-right corner
    ax, ay = width * 2 + rnd.uniform(0, 6), -rnd.uniform(1, 5)
    angles = sorted(math.radians(a + rnd.uniform(-4, 4))
                    for a in (97, 115, 134, 153, 170))
    reach = min(width * 2 - band_x1 * 2 + 16, 76)
    dirs = [(math.cos(a), math.sin(a)) for a in angles]
    web_lo, web_hi = s.extra["web"], s.extra["web_hi"]
    for dx, dy in dirs:
        c.line(ax, ay, ax + dx * reach, ay + dy * reach)
    # rings: catenary-ish sag toward the anchor between neighbouring spokes
    r, k = 8.0, 0
    ring_pts: list[tuple[float, float]] = []
    while r < reach:
        for (dx0, dy0), (dx1, dy1) in zip(dirs, dirs[1:]):
            px, py = ax + dx0 * r, ay + dy0 * r
            qx, qy = ax + dx1 * r, ay + dy1 * r
            mx, my = ax + (dx0 + dx1) / 2 * r * 0.9, ay + (dy0 + dy1) / 2 * r * 0.9
            prev = (px, py)
            for i in range(1, 13):
                t = i / 12
                bx = (1 - t) ** 2 * px + 2 * (1 - t) * t * mx + t ** 2 * qx
                by = (1 - t) ** 2 * py + 2 * (1 - t) * t * my + t ** 2 * qy
                c.line(prev[0], prev[1], bx, by)
                prev = (bx, by)
            ring_pts.append((px, py))
        k += 1
        r += 8.5 + k * 1.6 + rnd.uniform(-1, 1)

    # the widow on her thread
    sx = rnd.randint(max(band_x1 + 2, width - 24), width - 10)
    sy = rows - 3
    for yy in (sy, sy + 1):                       # a little air around her
        for xx in range(sx - 1, sx + 6):
            c.blocked.add((xx, yy))
    thread_x = (sx + 2) * 2
    threads = set()
    for yy in range(0, sy * 4):
        cx, cy = thread_x // 2, yy // 4
        if (cx, cy) not in c.blocked or cy == sy - 1:
            c.bits[cy][cx] |= _BIT[(thread_x % 2, yy % 4)]
            threads.add((cx, cy))
    spider = {(sx + i, sy): ch for i, ch in enumerate("╲╲▀╱╱")}
    spider.update({(sx + i, sy + 1): ch for i, ch in enumerate("╱╱▄╲╲")})

    # dew glints and one caught fly, on the silk
    silk = [(x, y) for y in range(rows) for x in range(width)
            if c.bits[y][x] and (x, y) not in threads and (x, y) not in spider]
    glints = set(rnd.sample(silk, min(4, len(silk))))
    fly = rnd.choice(silk) if silk else None

    out = Text()
    for y in range(rows):
        nrow = y - above
        for x in range(width):
            if 0 <= nrow < 4 and left <= x < left + NAME_W:
                out.append(_name_cell(nrow, x - left),
                           style=f"bold {_mix(s.emph, s.muted, nrow / 3.2)}")
                continue
            if 0 <= nrow < 4 and left + NAME_W + 2 <= x < left + NAME_W + 2 + cursor_w:
                out.append("█", style=s.node)          # her block cursor, no blink
                continue
            if (x, y) in spider:
                ch = spider[(x, y)]
                out.append(ch, style=f"bold {s.node}" if ch in "▀▄" else s.extra["legs"])
                continue
            if (x, y) == fly:
                out.append("•", style=s.extra["fly"])
                continue
            ch = c.char(x, y)
            if ch is None:
                out.append(" ")
                continue
            if (x, y) in threads:
                style = s.extra["thread"]
            elif (x, y) in glints:
                style = s.accent
            else:
                d = math.hypot(x * 2 - ax, (y * 4 - ay) * 1.0) / max(reach, 1)
                style = _mix(web_hi, web_lo, d)
            out.append(ch, style=style)
        out.append("\n")
    return out


# ---------------------------------------------------------------------------
# fernlight — the fern
# ---------------------------------------------------------------------------
def _logo_fern(width: int, seed: int | None, s: Skin) -> Text:
    rnd = random.Random(seed)
    left, above, rows = 3, 3, 10
    band_x1 = left + NAME_W + 3
    if width < band_x1 + 12:
        return _plain_name(s, s.emph, s.node)
    c = _Dots(width, rows)
    for cy in range(above - 1, above + 5):
        for cx in range(left - 1, band_x1):
            c.blocked.add((cx, cy))
    height = {}                                   # cell → highest frond fraction
    H = rows * 4
    lo_x = band_x1 * 2

    def mark(x: float, y: float, t: float) -> None:
        c.dot(x, y)
        cell = (int(round(x)) // 2, int(round(y)) // 4)
        if not (0 <= cell[0] < width and 0 <= cell[1] < rows) or cell in c.blocked:
            return
        if t > height.get(cell, -1):
            height[cell] = t

    def stroke(x0: float, y0: float, x1: float, y1: float, t: float) -> None:
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for i in range(n + 1):
            mark(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n, t)

    def frond(bx: float, size: float, curl: float, lean: float) -> None:
        """A curving stem with paired pinnae that shorten toward the tip."""
        steps = int(size)
        x, y = bx, H - 1.0
        ang = math.pi / 2 + lean
        for i in range(steps):
            t = i / steps
            ang += curl / steps * (0.3 + 1.4 * t)          # straight base, curling tip
            nx, ny = x + math.cos(ang), y - math.sin(ang)
            stroke(x, y, nx, ny, t)
            x, y = nx, ny
            if t > 0.14 and i % 3 == 0:
                plen = size * 0.31 * (1 - t) ** 0.8 * (0.55 + 0.45 * math.sin(math.pi * min(1, t * 1.8)))
                for side in (1, -1):
                    pa = ang + side * math.radians(58)
                    ex, ey = x + math.cos(pa) * plen, y - math.sin(pa) * plen
                    stroke(x, y, ex, ey, t)
                    if plen > 7:                    # leaflets on the longer pinnae
                        for f in (0.5,):
                            lx, ly = x + (ex - x) * f, y + (ey - y) * f
                            la = pa + side * math.radians(40)
                            stroke(lx, ly, lx + math.cos(la) * plen * 0.22,
                                   ly - math.sin(la) * plen * 0.22, t)

    def fiddlehead(bx: float, size: float) -> None:
        x, y = bx, H - 1.0
        for i in range(int(size * 0.6)):
            stroke(x, y, x + 0.15, y - 1, i / size)
            x, y = x + 0.15, y - 1
        cx, cy, r = x + 2.2, y, 2.2
        for k in range(28):                         # the curl
            a = math.pi - k * 0.42
            rr = r * (1 - k / 34)
            mark(cx + math.cos(a) * rr, cy - math.sin(a) * rr, 0.9)

    span = width * 2 - lo_x
    clump = lo_x + span * rnd.uniform(0.5, 0.7)
    flip = rnd.choice((1, -1))
    frond(clump, H * rnd.uniform(1.0, 1.1), -0.55 * flip, -0.1 * flip)
    frond(clump + 14 * flip, H * rnd.uniform(0.62, 0.75), 0.5 * flip, 0.3 * flip)
    fiddlehead(clump - 12 * flip, H * 0.45)

    # moss along the ground
    moss = set()
    for x in range(width):
        if (x, rows - 1) in c.blocked or c.bits[rows - 1][x]:
            continue
        if rnd.random() < (0.5 if x >= band_x1 - 4 else 0.18):
            c.bits[rows - 1][x] |= rnd.choice((0x40, 0x80, 0xC0, 0x44, 0x80 | 0x20))
            moss.add(x)

    fronds = [cell for cell, t in height.items() if t > 0.45 and c.bits[cell[1]][cell[0]]]
    rnd.shuffle(fronds)
    blossoms: set[tuple[int, int]] = set()
    for cell in fronds:                       # spread out, not one bouquet
        if len(blossoms) < 3 and all(abs(cell[0] - b[0]) + abs(cell[1] - b[1]) > 4 for b in blossoms):
            blossoms.add(cell)
    empty = [(x, y) for y in range(rows - 1) for x in range(band_x1, width - 1)
             if not c.bits[y][x] and (x, y) not in c.blocked]
    fireflies = set(rnd.sample(empty, min(4, len(empty))))

    lo, hi = s.extra["frond_lo"], s.extra["frond_hi"]
    out = Text()
    for y in range(rows):
        nrow = y - above
        for x in range(width):
            if 0 <= nrow < 4 and left <= x < left + NAME_W:
                out.append(_name_cell(nrow, x - left),
                           style=f"bold {_mix(s.emph, s.node, nrow / 3.0)}")
                continue
            if (x, y) in blossoms:
                out.append("✿", style=s.accent)
                continue
            if (x, y) in fireflies:
                out.append("·", style=s.warn)
                continue
            ch = c.char(x, y)
            if ch is None:
                out.append(" ")
                continue
            if y == rows - 1 and x in moss:
                out.append(ch, style=s.extra["moss"])
                continue
            out.append(ch, style=_mix(lo, hi, height.get((x, y), 0.0) * 1.15))
        out.append("\n")
    return out


_LOGOS: dict[str, Callable[[int, int | None, Skin], Text]] = {
    "stardrift": _logo_board, "widow": _logo_web, "fernlight": _logo_fern,
}


def logo(width: int | None = None, seed: int | None = None, skin: Skin | None = None) -> Text:
    """The current skin's banner art with her name. Width-adaptive; a narrow
    terminal just gets the name. A new arrangement every launch."""
    s = skin or SKIN
    width = min(width or console.width, 78)
    return _LOGOS[s.name](width, seed, s)


def status_lines(pairs: list[tuple[str, str]]) -> Text:
    """Two quiet columns of label/value under the logo."""
    out = Text()
    half = (len(pairs) + 1) // 2
    left, right = pairs[:half], pairs[half:]
    lw = max((len(v) for _, v in left), default=0)
    for i in range(half):
        k, v = left[i]
        out.append(f"   {k:<9}", style=SKIN.faint).append(f"{v:<{lw + 4}}", style=SKIN.muted)
        if i < len(right):
            k2, v2 = right[i]
            out.append(f"{k2:<10}", style=SKIN.faint).append(v2, style=SKIN.muted)
        out.append("\n")
    return out


def farewell() -> str:
    """Rich markup for the goodbye line."""
    return f"\n  [{SKIN.node}]{SKIN.mark}[/] [dim]Later, boss.[/dim]"


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
def mode_colour(mode: str) -> str:
    return {"chat": SKIN.rail, "plan": SKIN.plan, "build": SKIN.tool,
            "research": SKIN.info, "auto": SKIN.warn}.get(mode, SKIN.rail)


def prompt_message(mode: str):
    from prompt_toolkit.formatted_text import FormattedText
    roles = {"node": SKIN.node, "rail": SKIN.rail}
    parts = [("", "\n")]
    if mode != "chat":
        parts.append((mode_colour(mode), f"  {mode.upper()}"))
        parts.append(("class:modehint", "  · shift+tab to switch\n"))
    for role, text in SKIN.prompt:
        parts.append((f"{roles.get(role, SKIN.rail)} bold", text))
    return FormattedText(parts)


def prompt_style():
    """Dynamic, so /theme recolours the toolbar of a live session."""
    from prompt_toolkit.styles import DynamicStyle, Style

    def current():
        return Style.from_dict({
            "bottom-toolbar": f"noreverse bg:default {SKIN.faint}",
            "bottom-toolbar.key": SKIN.muted,
            "bottom-toolbar.mic": SKIN.info,
            "bottom-toolbar.away": SKIN.warn,
            "bottom-toolbar.mode": SKIN.node,
            "modehint": SKIN.faint,
        })
    return DynamicStyle(current)


def toolbar(model: str, local: bool, think: str, mic: str | None, mode: str = "chat"):
    from prompt_toolkit.formatted_text import FormattedText
    parts = [("", "  "), ("class:bottom-toolbar.key", model),
             ("", "  local" if local else ""), ("class:bottom-toolbar.away", "" if local else "  via 9router"),
             ("", f"   thinking {think}"), ("", f"   {SKIN.name}")]
    if mode != "chat":
        parts += [("", "   "), ("class:bottom-toolbar.mode", mode)]
    parts += [("", "   "), ("class:bottom-toolbar.key", "⇥ mode")]
    if mic:
        parts += [("", "   "), ("class:bottom-toolbar.mic", mic)]
    return FormattedText(parts)


# ---------------------------------------------------------------------------
# The turn rail
# ---------------------------------------------------------------------------
def _ansi(hexs: str, bold: bool = False) -> str:
    r, g, b = _rgb(hexs)
    return f"\033[{'1;' if bold else ''}38;2;{r};{g};{b}m"


_RESET = "\033[0m"


class Rail:
    """Everything Arwen says in one turn hangs off a thin rail (glyphs and
    colours from the live skin; stardrift shown):

        │ On it, boss.
        │
        ◉─ run_shell  pytest -q
        ╎ 12 passed in 0.8s
        │
        │ All green.
        └──[ 14s │ 1 tool │ 320 tokens ]

    Streaming is word-wrapped to the rail; `code`, ``` fences and **bold**
    are rendered rather than shown raw. Plain (no ANSI) when not a TTY.
    """

    def __init__(self, out=None, width: int | None = None, colour: str | None = None):
        self.out = out or sys.stdout
        self.colour_on = getattr(self.out, "isatty", lambda: False)()
        self._width = width
        self._colour = colour        # None = follow the skin's rail
        self.active = False
        self._lock = threading.RLock()
        self._reset_stream()
        self._spin: threading.Thread | None = None
        self._spin_stop = threading.Event()

    @property
    def rail_colour(self) -> str:
        return self._colour or SKIN.rail

    # -- low level ------------------------------------------------------
    @property
    def width(self) -> int:
        """Current usable width: follows terminal resizes, no fixed cap.

        The old 100-column ceiling left a wide pane half empty after closing a
        split. Query the stream's own terminal size first — `shutil` trusts a
        (possibly stale) exported COLUMNS — then fall back for non-TTYs.
        """
        if self._width:
            columns = self._width
        else:
            try:
                columns = os.get_terminal_size(self.out.fileno()).columns
            except (AttributeError, ValueError, OSError):
                columns = shutil.get_terminal_size((100, 24)).columns
        return max(30, columns - 2)

    def _c(self, hexs: str, bold: bool = False) -> str:
        return _ansi(hexs, bold) if self.colour_on else ""

    def _r(self) -> str:
        return _RESET if self.colour_on else ""

    def _w(self, s: str) -> None:
        self.out.write(s)
        self.out.flush()

    def _prefix(self, glyph: str | None = None, colour: str | None = None) -> str:
        return f"  {self._c(colour or self.rail_colour)}{glyph or SKIN.g_rail}{self._r()} "

    def _reset_stream(self) -> None:
        self.col = 0                 # 0 = at line start, rail not yet drawn
        self.word = ""
        self.pending_ticks = 0
        self.pending_star = False
        self.code_block = False
        self.fence_info = False      # swallowing a ```lang tag
        self.inline_code = False
        self.bold = False
        self.blank_run = 0
        self.wrote_text = False

    def _style(self) -> str:
        if not self.colour_on:
            return ""
        if self.code_block or self.inline_code:
            return _RESET + _ansi(SKIN.code)
        if self.bold:
            return _RESET + _ansi(SKIN.emph, bold=True)
        return _RESET + _ansi(SKIN.text)

    def _line_start(self) -> None:
        if self.col == 0:
            self._w(self._prefix(None, SKIN.faint if self.code_block else None) + self._style())
            self.col = 2

    def _newline(self) -> None:
        self._w(self._r() + "\n")
        self.col = 0

    def ensure_line(self) -> None:
        """Finish any half-written line so the next thing starts clean."""
        with self._lock:
            self._stop_spinner()
            self._flush_word()
            if self.col:
                self._newline()

    # -- turn lifecycle ---------------------------------------------------
    def begin(self) -> None:
        with self._lock:
            self.active = True
            self._reset_stream()
            self.t0 = time.monotonic()
            self._w("\n")

    def end(self, tools: int = 0, tokens: int = 0) -> None:
        with self._lock:
            self.ensure_line()
            secs = time.monotonic() - self.t0
            bits = [f"{secs:.0f}s" if secs >= 10 else f"{secs:.1f}s"]
            if tools:
                bits.append(f"{tools} tool{'s' if tools != 1 else ''}")
            if tokens:
                bits.append(f"{tokens / 1000:.1f}k tokens" if tokens >= 1000 else f"{tokens} tokens")
            lft, sep, rgt = SKIN.foot
            self._w(f"  {self._c(SKIN.faint)}{lft}{sep.join(bits)}{rgt}{self._r()}\n")
            self.active = False

    # -- thinking ---------------------------------------------------------
    def thinking(self) -> None:
        """A live 'thinking' line with elapsed time, until the first word."""
        with self._lock:
            self.ensure_line()
            if not self.colour_on:
                return
            stop = threading.Event()
            self._spin_stop = stop
            self._spin = threading.Thread(target=self._spinner, args=(stop,), daemon=True)
            self._spin.start()

    def _spinner(self, stop: threading.Event) -> None:
        frames = SKIN.spin
        word = SKIN.think_word
        t0 = time.monotonic()
        i = 0
        while not stop.wait(0.12):
            if not self._lock.acquire(timeout=0.05):
                continue
            try:
                if stop.is_set():
                    break
                el = time.monotonic() - t0
                self._w(f"\r{self._prefix()}{self._c(SKIN.accent)}{frames[i % len(frames)]}"
                        f"{self._c(SKIN.faint)} {word} {el:.0f}s{self._r()}\033[K")
                i += 1
            finally:
                self._lock.release()

    def _stop_spinner(self) -> None:
        """Caller holds the lock, so the spinner is never mid-frame here."""
        if self._spin is not None:
            self._spin_stop.set()
            self._spin = None
            self._w("\r\033[K")

    # -- streaming prose --------------------------------------------------
    def token(self, text: str) -> None:
        with self._lock:
            self._stop_spinner()
            for ch in text:
                self._char(ch)

    def _emit_word(self, word: str) -> None:
        avail = self.width
        if not self.code_block and self.col > 2 and self.col + len(word) > avail:
            self._newline()
        self._line_start()
        while len(word) > avail - 2:               # one huge token: hard break
            cut = avail - self.col
            self._w(word[:cut])
            word = word[cut:]
            self._newline()
            self._line_start()
        self._w(word)
        self.col += len(word)
        self.wrote_text = True

    def _flush_word(self) -> None:
        if self.pending_star:
            self.word += "*"
            self.pending_star = False
        if self.pending_ticks:
            self.word += "`" * self.pending_ticks
            self.pending_ticks = 0
        if self.word:
            w, self.word = self.word, ""
            self._emit_word(w)

    def _set_style(self) -> None:
        """Style change mid-line: flush the word so far in the old style."""
        self._flush_word_raw()
        if self.col:
            self._w(self._style())

    def _flush_word_raw(self) -> None:
        if self.word:
            w, self.word = self.word, ""
            self._emit_word(w)

    def _char(self, ch: str) -> None:
        # backticks: count a run, decide when it ends
        if ch == "`":
            self.pending_ticks += 1
            return
        if self.pending_ticks:
            n, self.pending_ticks = self.pending_ticks, 0
            if n >= 3 and self.col == 0 and not self.word:
                self.code_block = not self.code_block
                self.fence_info = self.code_block    # swallow "python" etc.
                if not self.code_block:
                    self.fence_info = True           # and the rest of the closing line
                if ch == "\n":
                    self.fence_info = False
                    return
            elif n == 1 and not self.code_block:
                self.inline_code = not self.inline_code
                self._set_style()
            else:
                self.word += "`" * n
        if self.fence_info:
            if ch == "\n":
                self.fence_info = False
            return

        if ch == "*" and not self.code_block and not self.inline_code:
            if self.pending_star:
                self.pending_star = False
                self.bold = not self.bold
                self._set_style()
            else:
                self.pending_star = True
            return
        if self.pending_star:
            self.pending_star = False
            self.word += "*"

        if ch == "\n":
            self._flush_word_raw()
            if self.col == 0:
                self.blank_run += 1
                if self.blank_run > 1 or not self.wrote_text:
                    return                           # collapse blank runs
                self._w(self._prefix() + self._r() + "\n")
                return
            self.blank_run = 0
            self._newline()
            return
        self.blank_run = 0
        if self.code_block:
            self._line_start()
            self._w(ch)
            self.col += 1
            return
        if ch in " \t":
            self._flush_word_raw()
            if self.col > 2:
                self._w(" ")
                self.col += 1
            return
        self.word += ch

    # -- structured lines -------------------------------------------------
    def note(self, markup: str) -> None:
        """A harness notice on the rail (rich markup)."""
        with self._lock:
            self.ensure_line()
            with console.capture() as cap:
                console.print(markup, end="", soft_wrap=True)
            self._w(self._prefix() + cap.get() + "\n")

    def tool(self, name: str, args: dict) -> None:
        with self._lock:
            self.ensure_line()
            g = SKIN.g_tool
            arg = _summarise_args(args, self.width - len(name) - len(g) - 7)
            if self.wrote_text:
                self._w(self._prefix() + "\n")
            self._w(f"  {self._c(SKIN.node, True)}{g}{self._r()} {self._c(SKIN.tool, True)}{name}{self._r()}"
                    f"  {self._c(SKIN.muted)}{arg}{self._r()}\n")
            self.wrote_text = True

    def result(self, text: str, max_lines: int = 6, failed: bool = False) -> None:
        with self._lock:
            self.ensure_line()
            lines = [l.rstrip() for l in text.strip().splitlines()] or ["(no output)"]
            shown = lines[:max_lines]
            colour = SKIN.error if failed else SKIN.faint
            body = SKIN.error if failed else SKIN.muted
            g = SKIN.g_result
            cut = self.width - 4
            for l in shown:
                l = l.expandtabs(4)
                if len(l) > cut:
                    l = l[:cut - 1] + "…"
                self._w(f"  {self._c(colour)}{g}{self._r()} {self._c(body)}{l}{self._r()}\n")
            if len(lines) > max_lines:
                self._w(f"  {self._c(colour)}{g} … {len(lines) - max_lines} more lines{self._r()}\n")
            self._w(self._prefix() + "\n")
            self.wrote_text = False

    def ask(self, question: str) -> bool:
        """Confirm on the rail. Returns True on y/yes."""
        with self._lock:
            self.ensure_line()
            self._w(f"  {self._c(SKIN.warn, True)}{SKIN.g_ask} Arwen wants to: {question}{self._r()}\n")
        try:
            ans = input(f"  {self._c(SKIN.warn)}{SKIN.g_result}{self._r()} allow it? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return ans in ("y", "yes")


def _summarise_args(args: dict, room: int) -> str:
    """The one argument that says what a call does, shown plainly."""
    if not args:
        return ""
    for key in ("command", "cmd", "path", "file", "query", "url", "task", "pattern", "code"):
        if key in args and isinstance(args[key], str):
            v = " ".join(args[key].split())
            rest = len(args) - 1
            s = v + (f"  +{rest}" if rest else "")
            break
    else:
        s = "  ".join(f"{k}={' '.join(str(v).split())}" for k, v in args.items())
    room = max(room, 20)
    return s if len(s) <= room else s[:room - 1] + "…"


_FAIL_RE = re.compile(r"^(Error|\[Blocked\]|Traceback|User declined)", re.I)


def looks_failed(text: str) -> bool:
    return bool(_FAIL_RE.match(text.lstrip()))
