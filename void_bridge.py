"""Void bridge: Arwen inside the Void editor, with nothing taken away.

There is one Arwen. When Void starts her, it runs this same REPL (chat, slash
commands, modes, subagents, research, skills, memory, model switching, voice
and ears) in a terminal panel, and hands her one extra thing: a private
socket on file descriptor 3 (environment variable VOID_AGENT_FD). Over it
runs the Void Agent Protocol (Void's docs/agent-protocol.md, JSON-RPC, one
JSON object per line). Without that variable this module does nothing and
Arwen is exactly her standalone self.

What the bridge adds while she is in Void:
  * she sees the open buffers live, including unsaved text: read_file and
    edit_file read the buffer, not the stale file on disk;
  * her file edits (edit_file, write_file, from her and her subagents) become
    proposals: Void shows them as hunks the user accepts or rejects, and the
    tool result says what was accepted, rejected or left as it was;
  * the system prompt says where the user is (file, line, selection);
  * Void's voice keys reach her own voice and ears (push-to-talk, spoken
    replies on/off, the wake word on/off, stop talking);
  * Void hears which model she uses, so buffer text is withheld from a model
    that isn't local (Void's privacy rule; 9router models are not local), and
    from a session with no model at all (reported as an empty model name).

Nothing here touches the network; the socket is a socketpair Void made.
"""

from __future__ import annotations

import difflib
import json
import os
import socket
import threading
import time
from pathlib import Path

ENV_FD = "VOID_AGENT_FD"
PROTOCOL_VERSION = 2

# Void's error codes (docs/agent-protocol.md)
ERR_FORBIDDEN = -32001
ERR_CONFLICT = -32002
ERR_METHOD = -32601

_bridge: "VoidBridge | None" = None


class BridgeError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _apply_change(lines: list[str], start, end, text: str) -> None:
    (sr, sc), (er, ec) = start, end
    head = lines[sr][:sc]
    tail = lines[er][ec:]
    lines[sr:er + 1] = (head + text + tail).split("\n")


def model_is_local(model: tuple[str, str]) -> bool:
    """Ollama runs on this machine (or the user's own box); 9router is a cloud gateway.
    No model at all is not local, so Void withholds buffer text."""
    return bool(model[1]) and model[0] == "ollama"


class VoidBridge:
    """The agent side of the Void Agent Protocol over one socket."""

    def __init__(self, sock: socket.socket, *, name: str = "arwen", version: str = "",
                 get_model=None, on_voice=None, log=None):
        self.sock = sock
        self.name = name
        self.version = version
        self.get_model = get_model or (lambda: ("ollama", ""))
        self.on_voice = on_voice
        self.log = log or (lambda text: None)
        self.root = ""
        self.connected = False            # the handshake finished
        self.closed = False
        self.docs: dict = {}              # id -> meta + "lines" (None: no text)
        self.state: dict = {}
        self._lock = threading.Lock()
        self._wlock = threading.Lock()
        self._pending: dict[int, list] = {}
        self._next_id = 0
        self._last_model: tuple | None = None
        self._reader = threading.Thread(target=self._read_loop, name="void-bridge", daemon=True)

    # -- transport -------------------------------------------------------------
    def start(self) -> "VoidBridge":
        self._reader.start()
        return self

    def _send(self, msg: dict) -> None:
        msg["jsonrpc"] = "2.0"
        data = (json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        with self._wlock:
            try:
                self.sock.sendall(data)
            except OSError:
                self.closed = True

    def notify(self, method: str, params: dict) -> None:
        self._send({"method": method, "params": params})

    def request(self, method: str, params: dict, timeout: float | None = None):
        """Send a request and wait for its answer (interruptible with Ctrl-C).
        Raises BridgeError for an error answer or a closed connection."""
        if self.closed:
            raise BridgeError(-1, "Void is not connected")
        ev = threading.Event()
        with self._lock:
            self._next_id += 1
            rid = self._next_id
            self._pending[rid] = [ev, None]
        self._send({"id": rid, "method": method, "params": params})
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            while not ev.wait(0.2):
                if self.closed:
                    raise BridgeError(-1, "Void closed the connection")
                if deadline is not None and time.monotonic() > deadline:
                    raise BridgeError(-2, f"{method}: no answer from Void")
        finally:
            with self._lock:
                slot = self._pending.pop(rid, [None, None])
        msg = slot[1] or {}
        if "error" in msg:
            err = msg["error"] or {}
            raise BridgeError(err.get("code", -1), err.get("message", "error"))
        return msg.get("result")

    def _respond(self, rid, result=None, error: tuple[int, str] | None = None) -> None:
        if rid is None:
            return
        if error:
            self._send({"id": rid, "error": {"code": error[0], "message": error[1]}})
        else:
            self._send({"id": rid, "result": result})

    def _read_loop(self) -> None:
        buf = b""
        while True:
            try:
                chunk = self.sock.recv(65536)
            except OSError:
                chunk = b""
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    try:
                        self._handle(msg)
                    except Exception as e:      # never let one message kill the bridge
                        self.log(f"[dim]void bridge: {e}[/dim]")
        self.closed = True
        self.connected = False
        with self._lock:
            for slot in self._pending.values():
                slot[0].set()

    # -- messages from Void ----------------------------------------------------
    def _handle(self, msg: dict) -> None:
        method = msg.get("method")
        rid = msg.get("id")
        if method is None:                       # an answer to one of our requests
            with self._lock:
                slot = self._pending.get(rid)
            if slot is not None:
                slot[1] = msg
                slot[0].set()
            return
        p = msg.get("params") or {}
        if method == "initialize":
            self.root = p.get("root", "")
            provider, mid = self.get_model()
            self._last_model = (provider, mid)
            self._respond(rid, {"name": self.name, "version": self.version,
                                "model": {"name": mid, "local": model_is_local((provider, mid))}})
        elif method == "initialized":
            self.connected = True
            threading.Thread(target=self._watch_model, name="void-model", daemon=True).start()
        elif method == "void/didOpen":
            meta = dict(p.get("doc") or {})
            text = p.get("text")
            meta["lines"] = text.split("\n") if isinstance(text, str) else None
            with self._lock:
                self.docs[meta.get("id")] = meta
        elif method == "void/didChange":
            with self._lock:
                d = self.docs.get(p.get("doc"))
                if d is not None:
                    d["version"] = p.get("version", d.get("version"))
                    if d.get("lines") is not None and p.get("changes") is not None:
                        for c in p["changes"]:
                            _apply_change(d["lines"], c["start"], c["end"], c["text"])
        elif method == "void/didClose":
            with self._lock:
                self.docs.pop(p.get("doc"), None)
        elif method == "void/state":
            self.state = p
        elif method == "agent/voice":
            if self.on_voice:
                threading.Thread(target=self.on_voice, args=(p.get("action", ""),),
                                 name="void-voice", daemon=True).start()
        elif method in ("agent/cancel", "exit"):
            pass                                 # Ctrl-C reaches her through her terminal
        elif method == "agent/prompt":
            self._respond(rid, error=(ERR_METHOD, "talk to Arwen in her panel (she runs her own REPL)"))
        elif rid is not None:
            self._respond(rid, error=(ERR_METHOD, f"unknown method {method}"))

    def _watch_model(self) -> None:
        """Tell Void when /model switches (it re-sends or withholds the buffers)."""
        while not self.closed:
            try:
                m = tuple(self.get_model())
            except Exception:
                m = self._last_model
            if m is not None and m != self._last_model:
                self._last_model = m
                self.notify("agent/model", {"name": m[1], "local": model_is_local(m)})
            time.sleep(0.5)

    # -- buffers ------------------------------------------------------------------
    def _doc_for(self, path) -> dict | None:
        target = str(Path(path).expanduser().resolve())
        with self._lock:
            for d in self.docs.values():
                if d.get("path") and d["path"] == target:
                    return dict(d, lines=list(d["lines"]) if d.get("lines") is not None else None)
        return None

    def live_text(self, path) -> str | None:
        """The buffer's text as a file (with a final newline) if `path` is open in
        Void with its text shared, else None (read the disk)."""
        if not self.connected:
            return None
        d = self._doc_for(path)
        if d is None or d.get("lines") is None:
            return None
        return "\n".join(d["lines"]) + "\n"

    def buffer_modified(self, path) -> bool:
        """True when `path` is open in Void with unsaved changes."""
        d = self._doc_for(path)
        return bool(d and d.get("modified"))

    def propose(self, path, original: str, content: str, label: str = "") -> str | None:
        """Show `content` (the file's new text) to the user as hunks to accept or
        reject; wait for their decision. Returns the tool result, or None when
        Void won't take it (then the caller writes the file itself)."""
        if not self.connected:
            return None
        p = Path(path).expanduser().resolve()
        d = self._doc_for(p)
        params: dict = {"text": content[:-1] if content.endswith("\n") else content,
                        "label": label}
        if d is not None:
            if d.get("lines") is not None and "\n".join(d["lines"]) + "\n" != original:
                return (f"Error: {p.name} changed in the editor while you were working on it. "
                        "read_file it again and redo the edit. The file was NOT modified.")
            params["doc"] = d["id"]
            params["baseVersion"] = d.get("version")
        else:
            params["path"] = str(p)
        try:
            res = self.request("buffer/propose", params)
        except BridgeError as e:
            if e.code == ERR_FORBIDDEN or e.code < 0:
                return None                       # not Void's to edit: write it as usual
            if e.code == ERR_CONFLICT:
                return (f"Error: {p.name} changed in the editor while you were working on it. "
                        "read_file it again and redo the edit. The file was NOT modified.")
            return f"Error: Void refused the change: {e}. The file was NOT modified."
        return self._describe(p, original, res or {})

    # What she is told whenever the user turns down any of her changes (Void
    # sends its own wording as "note"; this is the fallback). The owner wants
    # her to stop and ask, not to write code again straight away.
    ASK_AFTER_REJECT = ("Stop here: do not write, edit or propose any code again now. "
                        "Ask the user why they rejected it and what they want instead, "
                        "then wait for their answer before changing anything.")

    def _describe(self, p: Path, original: str, res: dict) -> str:
        ask = res.get("note") or self.ASK_AFTER_REJECT
        hunks = res.get("hunks") or []
        n = len(hunks)
        acc = res.get("accepted", 0)
        stale = res.get("stale", 0)
        if n == 0:
            return f"No change: {p.name} already has that content."
        if res.get("closed"):
            return (f"The user closed {p.name} in Void before deciding; none of your "
                    f"{n} change(s) were applied. The file is unchanged. {ask}")
        final = self.live_text(p)
        diff = ""
        if final is not None and acc:
            diff = "\n".join(difflib.unified_diff(original.splitlines(), final.splitlines(),
                                                  lineterm="", n=1))
            if len(diff) > 3000:
                diff = diff[:3000] + "\n[...diff truncated]"
        saved = res.get("saved")
        disk = (" Saved to disk." if saved else
                " The buffer also has unsaved changes of the user's, so the file on disk"
                " is not updated yet." if acc else "")
        if acc == n:
            head = f"Edited {p.name}: the user accepted all {n} change(s) in Void.{disk}"
        elif acc == 0:
            why = (f" ({stale} no longer fitted because the user edited those lines)"
                   if stale else "")
            return (f"The user rejected all {n} of your change(s) to {p.name} in Void{why}. "
                    f"The file is unchanged. {ask}")
        else:
            parts = []
            for h in hunks:
                if h.get("status") != "accepted":
                    parts.append(f"change {h.get('index', 0) + 1} {h.get('status')}")
            head = (f"The user accepted {acc} of {n} change(s) to {p.name} in Void"
                    f" ({', '.join(parts)}).{disk} Only the accepted changes are in the file;"
                    f" the diff below is what changed. {ask}")
        return head + (f"\n{diff}" if diff else "")

    # -- editor control (what the user asked her to do in Void) --------------------
    def _abs(self, path: str) -> str:
        """A path as Void sees it: relative paths are relative to the project root."""
        p = Path(path).expanduser()
        if not p.is_absolute() and self.root:
            p = Path(self.root) / p
        return str(p.resolve())

    def _doc_id_for(self, tab) -> int | None:
        """A doc id from a tab number (1-based), path, file name, id, or 'active'."""
        if tab is None or tab == "" or tab == "active":
            return self.state.get("activeDoc")
        if isinstance(tab, int):
            return tab
        s = str(tab).strip()
        if s in ("", "active"):
            return self.state.get("activeDoc")
        tabs = self.state.get("tabs") or []
        if s.isdigit() and 1 <= int(s) <= len(tabs):
            return tabs[int(s) - 1]
        with self._lock:
            docs = list(self.docs.values())
        if s.isdigit() and any(d.get("id") == int(s) for d in docs):
            return int(s)
        target = self._abs(s)
        for d in docs:
            if d.get("path") == target:
                return d.get("id")
        for d in docs:
            name = d.get("name") or ""
            path = d.get("path") or ""
            if name == s or path.endswith("/" + s):
                return d.get("id")
        return None

    def open_file(self, path: str = "", new_tab: bool = False) -> str:
        """Open a file in Void (a new tab or the file's own tab). A blank path = a new empty tab."""
        if not self.connected:
            return "Error: not running inside Void."
        p = self._abs(str(path)) if str(path).strip() else ""
        params: dict = {"newTab": bool(new_tab or not p)}
        if p:
            params["path"] = p
        try:
            res = self.request("editor/open", params) or {}
        except BridgeError as e:
            return f"Error: Void could not open {p or 'a new tab'}: {e}"
        doc = res.get("doc") or {}
        if not p:
            return "Opened a new empty tab."
        head = ("Opened in a new tab: " if res.get("opened") else "Switched to: ") + \
               (doc.get("name") or p)
        if isinstance(doc.get("lines"), int):
            head += f" ({doc['lines']} lines)"
        return head + "."

    def tab_action(self, action: str, path: str = "", index=None, doc=None,
                   force: bool = False) -> str:
        """editor/tab: new, next, prev, select, close."""
        if not self.connected:
            return "Error: not running inside Void."
        params: dict = {"action": action}
        if path:
            params["path"] = self._abs(str(path))
        if index is not None:
            params["index"] = int(index)
        if doc is not None:
            params["doc"] = int(doc)
        if force:
            params["force"] = True
        try:
            res = self.request("editor/tab", params) or {}
        except BridgeError as e:
            return f"Error: Void could not {action} the tab: {e}"
        if not res.get("ok", False):
            return f"Error: {res.get('note') or 'the tab action failed'}"
        active = res.get("activeDoc")
        with self._lock:
            d = self.docs.get(active) if active is not None else None
        name = (d or {}).get("name") or "[No Name]"
        if action == "close":
            return f"Closed the tab; the active tab is now {name}."
        if action in ("next", "prev", "select"):
            return f"Switched tabs; the active tab is {name}."
        return f"Tab opened; the active tab is {name}."

    def save_file(self, path: str = "", tab="", force: bool = False) -> str:
        """Save a tab's buffer. With `path`: Save As, and the tab takes that path."""
        if not self.connected:
            return "Error: not running inside Void."
        params: dict = {}
        target = self._doc_id_for(tab)
        if target is not None:
            params["doc"] = int(target)
        if str(path).strip():
            params["path"] = self._abs(str(path))
        if force:
            params["force"] = True
        try:
            res = self.request("editor/save", params) or {}
        except BridgeError as e:
            return f"Error: Void could not save: {e}"
        doc = res.get("doc") or {}
        name = doc.get("name") or (os.path.basename(str(path)) if path else "[No Name]")
        if not res.get("saved"):
            return f"Error: could not save {name}: {res.get('note') or 'Void refused'}"
        where = res.get("path") or doc.get("path") or "its file"
        return f"Saved {name} to {where}" + (" (Save As: the tab now uses that path)."
                                            if str(path).strip() else ".")

    def terminal(self, action: str = "toggle") -> str:
        """Show / hide / toggle / stop Void's terminal pane."""
        if not self.connected:
            return "Error: not running inside Void."
        try:
            res = self.request("editor/term", {"action": action}) or {}
        except BridgeError as e:
            return f"Error: Void's terminal: {e}"
        if res.get("ok"):
            return f"Terminal {action}."
        return f"Error: {res.get('note') or 'the terminal action failed'}"

    def editor_command(self, command: str) -> str:
        """Run an ex command in Void (with the user watching)."""
        if not self.connected:
            return "Error: not running inside Void."
        cmd = str(command).strip().lstrip(":")
        if not cmd:
            return "Error: no command."
        try:
            res = self.request("editor/ex", {"command": cmd}) or {}
        except BridgeError as e:
            return f"Error: Void could not run :{cmd}: {e}"
        parts = [m.get("text", "") for m in (res.get("messages") or []) if m.get("text")]
        if res.get("pager"):
            parts.append("\n".join(res["pager"]))
        text = "\n".join(parts).strip()
        if res.get("quitBlocked"):
            text += "\n(Void kept running: it never quits for you.)"
        return text or f"Ran :{cmd}."

    # -- context for the system prompt ---------------------------------------------
    def context_block(self) -> str:
        if not self.connected:
            return ""
        with self._lock:
            docs = list(self.docs.values())
        st = self.state or {}
        active = next((d for d in docs if d.get("id") == st.get("activeDoc")), None)
        lines = ["## You are inside the Void editor",
                 "The user is talking to you from Void, a Vim-style editor, with your full "
                 "REPL in a side panel. Everything works as usual. Your file edits (edit_file, "
                 "write_file) are shown to the user as changes to accept or reject; the tool "
                 "result tells you what they decided. read_file sees unsaved editor text."]
        if docs:
            names = []
            for d in docs:
                rel = d.get("path") or "[No Name]"
                if self.root and rel.startswith(self.root.rstrip("/") + "/"):
                    rel = rel[len(self.root.rstrip("/")) + 1:]
                flag = " (unsaved changes)" if d.get("modified") else ""
                if d.get("access") == "none":
                    flag += " (its text is private: don't ask for it)"
                names.append(rel + flag)
            lines.append("Open files: " + ", ".join(names) + ".")
        if active is not None:
            cur = st.get("cursor") or [0, 0]
            where = f"The user is in {active.get('name')} at line {cur[0] + 1}"
            sel = st.get("selection")
            if sel:
                where += (f", with lines {sel['start'][0] + 1}-{sel['end'][0] + 1} selected "
                          f"({sel.get('mode')} mode)")
            lines.append(where + f", in {st.get('mode', 'normal')} mode.")
        tabs = st.get("tabs") or []
        if tabs:
            by_id = {d.get("id"): d for d in docs}
            parts = []
            for i, did in enumerate(tabs, 1):
                d = by_id.get(did) or {}
                rel = d.get("path") or "[No Name]"
                if self.root and rel.startswith(self.root.rstrip("/") + "/"):
                    rel = rel[len(self.root.rstrip("/")) + 1:]
                flags = []
                if d.get("modified"):
                    flags.append("unsaved")
                if did == st.get("activeDoc"):
                    flags.append("active")
                parts.append(f"{i}. {rel}" + (f" ({', '.join(flags)})" if flags else ""))
            lines.append("Editor tabs, in order: " + "; ".join(parts) + ".")
        term = (st.get("panes") or {}).get("terminal") or {}
        if term:
            where = "visible" if term.get("visible") else "hidden"
            lines.append("Void's terminal pane is " + where +
                         (", and a shell is running in it." if term.get("running") else "."))
        lines.append(
            "You can drive the editor when the user asks: open_file (a new tab or switch to "
            "the file), new_tab, switch_tab, close_tab, save_file (give a path for Save As — "
            "the tab then uses that path), open_terminal, and run_editor_command (any ex "
            "command, e.g. 'tabnew notes.md', 'tabn', 'w'). Treat each tab as its own file "
            "and read/edit/save it by its path. To run a file from a different place use "
            "run_file or run_shell(cwd=...). Their manual tab and terminal changes show up "
            "here as they happen.")
        return "\n".join(lines)


# -- module-level entry points (what arwen.py and tools.py call) ---------------------

def attach(**kwargs) -> VoidBridge | None:
    """Connect to Void if it started us (VOID_AGENT_FD is set); None otherwise."""
    global _bridge
    if _bridge is not None:
        return _bridge
    fd = os.environ.get(ENV_FD, "")
    if not fd.isdigit():
        return None
    try:
        sock = socket.socket(fileno=int(fd))
    except OSError:
        return None
    os.environ.pop(ENV_FD, None)              # child processes (run_shell...) don't inherit it
    os.environ.pop("VOID_AGENT_PROTOCOL", None)
    try:
        os.set_inheritable(int(fd), False)
    except OSError:
        pass
    _bridge = VoidBridge(sock, **kwargs).start()
    return _bridge


def active() -> VoidBridge | None:
    return _bridge if _bridge is not None and _bridge.connected else None


def context_block() -> str:
    b = active()
    return b.context_block() if b else ""
