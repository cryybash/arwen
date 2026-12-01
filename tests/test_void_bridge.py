"""void_bridge: Arwen inside the Void editor, against a fake Void on a socketpair.

Standalone behaviour must not change (no VOID_AGENT_FD: attach() is None and
tools.BUFFERS stays None); inside Void her file edits become proposals the user
accepts or rejects, and read_file sees unsaved buffer text.
"""

import ast
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

_TMP = tempfile.mkdtemp(prefix="arwen-test-vb-")
os.environ["ARWEN_CONFIG_DIR"] = str(Path(_TMP) / "cfg")

import tools
import void_bridge
from void_bridge import VoidBridge

REPO = Path(__file__).resolve().parent.parent


class FakeVoid:
    """Void's side: answers buffer/propose with scripted decisions."""

    def __init__(self, sock):
        self.sock = sock
        self.buf = b""
        self.got = []                      # every message from Arwen
        self.decide: Any = None            # fn(params) -> (result, new_lines or None) | ("error", code)
        self.editor_reply: Any = lambda method, params: {}
        self.docs: dict[Any, Any] = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def send(self, msg):
        msg["jsonrpc"] = "2.0"
        self.sock.sendall((json.dumps(msg) + "\n").encode())

    def _loop(self):
        while True:
            try:
                chunk = self.sock.recv(65536)
            except OSError:
                return
            if not chunk:
                return
            self.buf += chunk
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                msg = json.loads(line)
                with self.lock:
                    self.got.append(msg)
                if msg.get("method") == "buffer/propose":
                    self._propose(msg)
                elif msg.get("method") in ("editor/open", "editor/tab", "editor/save",
                                           "editor/term", "editor/ex"):
                    try:
                        res = self.editor_reply(msg["method"], msg.get("params") or {})
                    except Exception:
                        res = {}
                    self.send({"id": msg["id"], "result": res})

    def _propose(self, msg):
        out = self.decide(msg["params"])
        if out[0] == "error":
            self.send({"id": msg["id"], "error": {"code": out[1], "message": "no"}})
            return
        result, new_lines = out
        doc = msg["params"].get("doc")
        if new_lines is not None and doc is not None:
            old = self.docs[doc]
            self.docs[doc] = new_lines
            ver = msg["params"].get("baseVersion", 0) + 1
            self.send({"method": "void/didChange", "params": {
                "doc": doc, "version": ver,
                "changes": [{"start": [0, 0], "end": [len(old) - 1, len(old[-1])],
                             "text": "\n".join(new_lines)}]}})
        self.send({"id": msg["id"], "result": result})

    def handshake(self):
        self.send({"id": 1, "method": "initialize", "params": {"protocolVersion": 2, "root": "/p"}})
        assert wait_for(lambda: any(m.get("id") == 1 and "result" in m for m in self.got))
        self.send({"method": "initialized", "params": {}})

    def open(self, doc_id, path, lines, version=0, access="full", modified=False):
        self.docs[doc_id] = list(lines)
        params: dict[str, Any] = {"doc": {"id": doc_id, "path": str(path), "name": Path(path).name,
                          "version": version, "lines": len(lines), "modified": modified,
                          "access": access}}
        if access == "full":
            params["text"] = "\n".join(lines)
        self.send({"method": "void/didOpen", "params": params})

    def messages(self, method):
        with self.lock:
            return [m for m in self.got if m.get("method") == method]


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="vb-", dir=_TMP)).resolve()
        tools.PROJECT_DIR = str(self.dir)
        a, b = socket.socketpair()
        self.model = ("ollama", "qwen-local")
        self.voice = []
        self.bridge = VoidBridge(a, version="3.0.0", get_model=lambda: self.model,
                                 on_voice=self.voice.append).start()
        self.void = FakeVoid(b)
        self.void.handshake()
        self.assertTrue(wait_for(lambda: self.bridge.connected))
        self.bridge.root = str(self.dir)
        tools.BUFFERS = self.bridge
        tools.add_void_tools()

    def tearDown(self):
        tools.BUFFERS = None
        self.bridge.sock.close()
        self.void.sock.close()

    def file(self, name, text):
        p = self.dir / name
        p.write_text(text)
        return p

    def opened(self, doc_id, p, lines):
        self.void.open(doc_id, p, lines)
        self.assertTrue(wait_for(lambda: doc_id in self.bridge.docs))

    def test_handshake_reports_the_model_honestly(self):
        init = [m for m in self.void.got if m.get("id") == 1][0]["result"]
        self.assertEqual(init["name"], "arwen")
        self.assertEqual(init["model"], {"name": "qwen-local", "local": True})
        self.model = ("9router", "cloud-model")             # /model switches to a cloud model
        self.assertTrue(wait_for(lambda: self.void.messages("agent/model")))
        self.assertEqual(self.void.messages("agent/model")[-1]["params"],
                         {"name": "cloud-model", "local": False})

    def test_no_model_is_reported_as_none(self):
        self.model = ("ollama", "")
        self.assertTrue(wait_for(lambda: self.void.messages("agent/model")))
        self.assertEqual(self.void.messages("agent/model")[-1]["params"],
                         {"name": "", "local": False})
        self.model = ("ollama", "qwen-local")
        self.assertTrue(wait_for(
            lambda: self.void.messages("agent/model")[-1]["params"]["name"] == "qwen-local"))

    def test_model_is_local_requires_an_id(self):
        self.assertFalse(void_bridge.model_is_local(("ollama", "")))
        self.assertTrue(void_bridge.model_is_local(("ollama", "qwen-local")))
        self.assertFalse(void_bridge.model_is_local(("9router", "cloud-model")))

    def test_read_file_sees_unsaved_buffer_text(self):
        p = self.file("a.py", "on disk\n")
        self.opened(7, p, ["in the editor", "unsaved"])
        out = tools.read_file("a.py")
        self.assertIn("in the editor", out)
        self.assertNotIn("on disk", out)
        self.void.send({"method": "void/didChange", "params": {
            "doc": 7, "version": 1, "changes": [{"start": [1, 0], "end": [1, 7], "text": "typed"}]}})
        self.assertTrue(wait_for(lambda: "typed" in tools.read_file("a.py")))

    def test_edit_becomes_a_proposal_and_the_result_says_what_was_accepted(self):
        p = self.file("b.py", "x = 1\ny = 2\n")
        self.opened(3, p, ["x = 1", "y = 2"])
        self.void.decide = lambda params: (
            {"accepted": 1, "rejected": 0, "stale": 0, "saved": True, "version": 1,
             "hunks": [{"index": 0, "status": "accepted", "old": 1, "new": 1}]},
            ["x = 1", "y = 3"])
        out = tools.edit_file("b.py", "y = 2", "y = 3")
        req = self.void.messages("buffer/propose")[-1]["params"]
        self.assertEqual(req["doc"], 3)
        self.assertEqual(req["baseVersion"], 0)
        self.assertEqual(req["text"], "x = 1\ny = 3")       # buffer text: no final newline
        self.assertIn("accepted all 1", out)
        self.assertIn("+y = 3", out)
        self.assertEqual(p.read_text(), "x = 1\ny = 2\n")   # Void writes the file, not her

    def test_partial_and_rejected(self):
        p = self.file("c.txt", "a\nb\nc\n")
        self.opened(4, p, ["a", "b", "c"])
        self.void.decide = lambda params: (
            {"accepted": 1, "rejected": 1, "stale": 0, "saved": False, "version": 1,
             "hunks": [{"index": 0, "status": "accepted"}, {"index": 1, "status": "rejected"}]},
            ["A", "b", "c"])
        out = tools.edit_file("c.txt", edits=[{"old_text": "a", "new_text": "A"},
                                              {"old_text": "c", "new_text": "C"}])
        self.assertIn("accepted 1 of 2", out)
        self.assertIn("change 2 rejected", out)
        self.assertIn("unsaved changes", out)
        self.void.decide = lambda params: (
            {"accepted": 0, "rejected": 1, "stale": 0, "saved": False, "version": 1,
             "hunks": [{"index": 0, "status": "rejected"}]}, None)
        out = tools.edit_file("c.txt", "b", "B")
        self.assertIn("rejected all 1", out)
        self.assertIn("Ask the user why they rejected it", out)
        self.assertNotIn("different approach", out)

    def test_any_rejection_says_stop_and_ask_using_voids_note(self):
        """Owner: after a rejection she must ask why, not write code again at once."""
        p = self.file("n.txt", "a\nb\n")
        self.opened(9, p, ["a", "b"])
        note = "VOID NOTE: ask first."
        self.void.decide = lambda params: (
            {"accepted": 1, "rejected": 1, "stale": 0, "saved": True, "version": 1,
             "note": note,
             "hunks": [{"index": 0, "status": "accepted"}, {"index": 1, "status": "rejected"}]},
            ["A", "b"])
        out = tools.edit_file("n.txt", edits=[{"old_text": "a", "new_text": "A"},
                                              {"old_text": "b", "new_text": "B"}])
        self.assertIn(note, out)                       # partial: Void's own wording
        self.void.decide = lambda params: (
            {"accepted": 1, "rejected": 0, "stale": 0, "saved": True, "version": 2,
             "hunks": [{"index": 0, "status": "accepted"}]}, ["A", "B"])
        out = tools.edit_file("n.txt", "b", "B")
        self.assertNotIn("Ask the user why", out)      # all accepted: nothing to ask
        self.assertNotIn(note, out)

    def test_stale_mirror_refuses_instead_of_overwriting_the_users_typing(self):
        p = self.file("d.txt", "one\n")
        self.opened(5, p, ["one"])
        original = tools._read_text(p)
        self.void.send({"method": "void/didChange", "params": {
            "doc": 5, "version": 1, "changes": [{"start": [0, 3], "end": [0, 3], "text": "!"}]}})
        self.assertTrue(wait_for(lambda: self.bridge.docs[5]["lines"] == ["one!"]))
        out = self.bridge.propose(p, original, "two\n")
        self.assertTrue(out.startswith("Error:"))
        self.assertEqual(self.void.messages("buffer/propose"), [])

    def test_new_file_goes_by_path_and_a_refusal_falls_back_to_the_disk(self):
        self.void.decide = lambda params: (
            {"accepted": 1, "rejected": 0, "stale": 0, "saved": True, "version": 1,
             "hunks": [{"index": 0, "status": "accepted"}]}, None)
        out = tools.write_file("new.py", "print('hi')\n")
        req = self.void.messages("buffer/propose")[-1]["params"]
        self.assertEqual(req["path"], str(self.dir / "new.py"))
        self.assertIn("accepted all", out)
        self.assertFalse((self.dir / "new.py").exists())     # Void saves it on accept
        self.void.decide = lambda params: ("error", void_bridge.ERR_FORBIDDEN)
        out = tools.write_file(".env", "TOKEN=1\n")          # Void won't touch secrets
        self.assertTrue(out.startswith("Written"))
        self.assertEqual((self.dir / ".env").read_text(), "TOKEN=1\n")

    def test_closed_before_deciding(self):
        p = self.file("e.txt", "q\n")
        self.opened(6, p, ["q"])
        self.void.decide = lambda params: (
            {"accepted": 0, "rejected": 1, "stale": 0, "saved": False, "closed": "the buffer was closed",
             "version": 0, "hunks": [{"index": 0, "status": "rejected"}]}, None)
        self.assertIn("closed e.txt", tools.edit_file("e.txt", "q", "r"))

    def test_voice_actions_reach_her_voice_code(self):
        self.void.send({"method": "agent/voice", "params": {"action": "ptt"}})
        self.assertTrue(wait_for(lambda: self.voice == ["ptt"]))

    def test_context_block_says_where_the_user_is(self):
        p = self.file("f.py", "a\n")
        self.opened(8, p, ["a"])
        self.void.send({"method": "void/state", "params": {
            "mode": "visual", "activeDoc": 8, "cursor": [0, 0],
            "selection": {"mode": "line", "start": [0, 0], "end": [0, 0]}, "modified": []}})
        self.assertTrue(wait_for(lambda: self.bridge.state.get("activeDoc") == 8))
        block = self.bridge.context_block()
        self.assertIn("inside the Void editor", block)
        self.assertIn("f.py at line 1", block)
        self.assertIn("selected", block)


    def test_editor_tools_open_switch_save_and_terminal(self):
        p = self.file("a.py", "x\n")
        self.opened(1, p, ["x"])
        seen = []

        def reply(method, params):
            seen.append((method, params))
            if method == "editor/open":
                return {"opened": True, "activeDoc": 2,
                        "doc": {"id": 2, "name": "b.md", "path": str(self.dir / "b.md"),
                                "lines": 3},
                        "tabs": [1, 2]}
            if method == "editor/tab":
                return {"ok": True, "activeDoc": 1, "tabs": [1, 2]}
            if method == "editor/save":
                return {"saved": True, "path": str(self.dir / "b.py"),
                        "doc": {"id": 1, "name": "b.py", "path": str(self.dir / "b.py")}}
            if method == "editor/term":
                return {"ok": True, "action": params.get("action"), "note": ""}
            if method == "editor/ex":
                return {"mode": "normal", "messages": [{"kind": "info", "text": "wrote it"}]}
            return {}

        self.void.editor_reply = reply
        out = tools.open_file("b.md", new_tab=True)
        self.assertIn("new tab", out)
        self.assertEqual(seen[-1], ("editor/open",
                                    {"path": str(self.dir / "b.md"), "newTab": True}))
        out = tools.switch_tab("a.py")
        self.assertEqual(seen[-1], ("editor/tab", {"action": "select", "doc": 1}))
        self.assertIn("a.py", out)
        out = tools.save_file("b.py", tab="a.py")
        self.assertEqual(seen[-1], ("editor/save",
                                    {"doc": 1, "path": str(self.dir / "b.py")}))
        self.assertIn("Saved", out)
        self.assertIn("Save As", out)
        self.assertIn("Terminal", tools.open_terminal("show"))
        self.assertEqual(seen[-1], ("editor/term", {"action": "show"}))
        self.assertIn("wrote it", tools.run_editor_command(":w"))
        self.assertEqual(seen[-1], ("editor/ex", {"command": "w"}))
        self.assertIn("open_file", tools.TOOLS)
        self.assertIn("save_file", tools.TOOLS)

    def test_run_file_refuses_a_buffer_with_unsaved_changes(self):
        p = self.file("dirty.py", "print('disk')\n")
        self.void.open(11, p, ["print('live')"], modified=True)
        self.assertTrue(wait_for(lambda: 11 in self.bridge.docs))
        self.assertIn("unsaved changes", tools.run_file("dirty.py"))

    def test_context_lists_tabs_and_panes(self):
        p1 = self.file("a.py", "x\n")
        p2 = self.file("b.md", "# t\n")
        self.opened(1, p1, ["x"])
        self.opened(2, p2, ["# t"])
        self.void.send({"method": "void/state", "params": {
            "mode": "normal", "activeDoc": 2, "cursor": [0, 0], "selection": None,
            "modified": [], "tabs": [1, 2], "activeTab": 1, "pending": 0,
            "panes": {"terminal": {"visible": True, "running": True},
                      "panel": {"visible": True, "focused": False}}}})
        self.assertTrue(wait_for(lambda: self.bridge.state.get("activeTab") == 1))
        block = self.bridge.context_block()
        self.assertIn("a.py", block)
        self.assertIn("b.md", block)
        self.assertIn("2. b.md (active)", block)
        self.assertIn("terminal pane is visible", block)
        self.assertIn("save_file", block)


class StandaloneTest(unittest.TestCase):
    def test_without_void_nothing_changes(self):
        os.environ.pop("VOID_AGENT_FD", None)
        self.assertIsNone(void_bridge.attach(version="x"))
        self.assertIsNone(void_bridge.active())
        self.assertEqual(void_bridge.context_block(), "")
        self.assertIsNone(tools.BUFFERS)

    def test_wake_word_handler_is_not_replaced(self):
        """arwen.py must build EARS once: a second bare Ears() dropped on_command,
        so 'Arwen ...' was heard but never acted on."""
        tree = ast.parse((REPO / "arwen.py").read_text())
        assigns = [n for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "EARS" for t in n.targets)]
        self.assertEqual(len(assigns), 1)
        src = (REPO / "arwen.py").read_text()
        self.assertIn("EARS.on_command = _on_wake_command", src)


class RunFileTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="vb-run-", dir=_TMP)).resolve()
        tools.PROJECT_DIR = str(self.dir)

    def test_runs_python_in_a_chosen_directory(self):
        (self.dir / "sub").mkdir()
        (self.dir / "hello.py").write_text(
            "import os\nprint('cwd=' + os.path.basename(os.getcwd()))\n")
        out = tools.run_file("hello.py", cwd="sub")
        self.assertIn("cwd=sub", out)

    def test_refuses_a_file_it_cannot_run(self):
        (self.dir / "x.txt").write_text("hi")
        self.assertIn("not executable", tools.run_file("x.txt"))


if __name__ == "__main__":
    unittest.main()
