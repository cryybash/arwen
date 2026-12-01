"""Tests for arwen_ui.py — the three skins. Pure presentation: every logo
renders inside the width it's given at any seed, apply() swaps the live
palette, 'auto' follows the desktop theme symlink, and the rail stays plain
text when not a TTY."""

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import arwen_ui as ui


class Logos(unittest.TestCase):
    def test_every_skin_fits_its_width(self):
        for name, skin in ui.SKINS.items():
            for width in (78, 64, 56, 40, 20):
                for seed in range(6):
                    t = ui.logo(width, seed, skin)
                    lines = t.plain.splitlines()
                    self.assertTrue(lines, (name, width))
                    self.assertLessEqual(max(len(l) for l in lines), max(width, ui.NAME_W + 3),
                                         (name, width, seed))

    def test_name_is_in_every_logo(self):
        top_row = "".join(ui._name_cell(0, x) for x in range(ui.NAME_W)).strip()
        for skin in ui.SKINS.values():
            self.assertIn(top_row, ui.logo(78, 3, skin).plain)

    def test_board_never_crosses_traces(self):
        """Routed cells carry at most two directions (a corner or a run)."""
        for seed in range(20):
            b_text = ui.logo(78, seed, ui.STARDRIFT).plain
            self.assertNotIn("┼", b_text)

    def test_new_art_each_launch(self):
        a = ui.logo(78, 1, ui.WIDOW).plain
        b = ui.logo(78, 2, ui.WIDOW).plain
        self.assertNotEqual(a, b)


class Switching(unittest.TestCase):
    def tearDown(self):
        ui.apply("stardrift")

    def test_apply_rebinds_roles(self):
        ui.apply("widow")
        self.assertEqual(ui.SKIN.name, "widow")
        self.assertEqual(ui.TWILIGHT, ui.WIDOW.rail)
        self.assertEqual(ui.EMBER, ui.WIDOW.warn)
        ui.apply("fernlight")
        self.assertEqual(ui.ROSE, ui.FERNLIGHT.error)

    def test_rich_names_follow_the_skin(self):
        ui.apply("fernlight")
        with ui.console.capture() as cap:
            ui.console.print("[yellow]x[/yellow]")
        self.assertEqual(ui.console.get_style("yellow").color.triplet.hex.upper(),
                         ui.FERNLIGHT.warn.upper())

    def test_unknown_falls_back_to_default(self):
        self.assertEqual(ui.resolve("nope"), ui.DEFAULT_SKIN)

    def test_auto_follows_desktop_theme(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "themes" / "widow"
            target.mkdir(parents=True)
            link = Path(d) / "current"
            os.symlink(target, link)
            self.assertEqual(ui.resolve("auto", link), "widow")
            other = Path(d) / "themes" / "moonsilk"
            other.mkdir()
            link2 = Path(d) / "current2"
            os.symlink(other, link2)
            self.assertEqual(ui.resolve("auto", link2), ui.DEFAULT_SKIN)   # not one of ours
            self.assertEqual(ui.resolve("auto", Path(d) / "missing"), ui.DEFAULT_SKIN)

    def test_explicit_beats_auto(self):
        self.assertEqual(ui.resolve("fernlight"), "fernlight")


class RailPlain(unittest.TestCase):
    def test_rail_uses_skin_glyphs_without_ansi(self):
        for name in ui.SKINS:
            ui.apply(name)
            buf = io.StringIO()
            r = ui.Rail(out=buf, width=60)
            r.begin()
            r.token("On it, `boss`.\n")
            r.tool("run_shell", {"command": "pytest -q"})
            r.result("12 passed")
            r.end(tools=1, tokens=320)
            out = buf.getvalue()
            self.assertNotIn("\033[", out)
            self.assertIn(ui.SKIN.g_tool + " run_shell", out)
            self.assertIn(ui.SKIN.g_result + " 12 passed", out)
            self.assertIn("1 tool", out)
        ui.apply("stardrift")


class RailResize(unittest.TestCase):
    """The rail follows the terminal — no fixed ceiling, live on every line."""

    def _width(self, columns, **kw):
        with mock.patch.object(ui.shutil, "get_terminal_size",
                               return_value=os.terminal_size((columns, 50))):
            return ui.Rail(out=io.StringIO(), **kw).width

    def test_tracks_wide_and_narrow_terminals(self):
        self.assertEqual(self._width(240), 238)
        self.assertEqual(self._width(120), 118)
        self.assertEqual(self._width(80), 78)
        self.assertEqual(self._width(20), 30)          # readable floor, not negative

    def test_explicit_width_still_wins(self):
        self.assertEqual(self._width(240, width=60), 58)

    def test_long_prose_is_not_capped_at_100(self):
        buf = io.StringIO()
        r = ui.Rail(out=buf)
        with mock.patch.object(ui.shutil, "get_terminal_size",
                               return_value=os.terminal_size((240, 50))):
            r.begin()
            r.token(("word " * 60).strip() + "\n")
            r.end()
        lines = buf.getvalue().splitlines()
        body = [l for l in lines if l.startswith("  ")]
        self.assertTrue(body)
        self.assertGreater(max(len(l) for l in body), 100)
        self.assertLessEqual(max(len(l) for l in body), 240)


if __name__ == "__main__":
    unittest.main()
