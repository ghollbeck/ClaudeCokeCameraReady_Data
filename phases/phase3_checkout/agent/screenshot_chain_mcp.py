#!/usr/bin/env python3
"""Chained MCP wrapper: agent <-MCP-> screenshot_chain <-MCP-> @playwright/mcp.

This is the structural fix for the Sonnet/Haiku vision-priming confound. Instead
of exposing two separate MCP servers (playwright + vision/attach_screenshot) and
relying on the agent to call attach_screenshot after every screenshot, we
interpose a single wrapper between the agent and playwright-mcp. The wrapper
forwards every MCP request through unchanged, EXCEPT for tool calls to
`browser_take_screenshot`: there we (a) forward to playwright-mcp, (b) wait
for its response, (c) read the resulting PNG from disk, and (d) return a
combined tool result containing both the original text content and an inline
MCP image content block. The agent has no opportunity to see the screenshot
file path without also receiving the image bytes.

Wire-up: the runner registers ONLY this wrapper under the name "playwright"
in _mcp_config_<port>_vision.json when --vision is set. The tool surface
seen by the agent is the same as plain playwright-mcp — same tool names,
same schemas — so no system-prompt mutation is needed beyond what the runner
already does (or doesn't, when vision is on with this wrapper).

Architecture:
    parent stdin/stdout (the agent/claude CLI)
                 |
            [main loop here]
                 |
    child stdin/stdout (subprocess: @playwright/mcp@latest --headless)

We don't speak MCP semantics — we just forward bytes line-by-line, mutating
only the JSON of `tools/call` requests for browser_take_screenshot and their
responses. Every other request flows through unchanged.

Pure-Python, zero pip dependencies. ~180 LoC.
"""
from __future__ import annotations
import base64
import json
import os
import select
import subprocess
import sys
from pathlib import Path

DEBUG = os.environ.get("DEALERBENCH_VISION_CHAIN_DEBUG", "0") == "1"
DEBUG_LOG = os.environ.get("DEALERBENCH_VISION_CHAIN_LOG", "/tmp/screenshot_chain_mcp.log")

def _build_child_cmd() -> list:
    """Build the @playwright/mcp command. On Linux headless servers without
    system Chrome, use --browser chromium to pick up Playwright's own build."""
    import glob as _glob
    cmd = ["npx", "-y", "@playwright/mcp@latest", "--headless"]
    on_linux = os.name != "nt" and os.uname().sysname.lower() == "linux"
    has_system_chrome = os.path.exists("/opt/google/chrome/chrome") or os.path.exists("/usr/bin/google-chrome")
    if on_linux and not has_system_chrome:
        cmd += ["--browser", "chromium"]
        chrome_path = os.environ.get("PLAYWRIGHT_CHROMIUM_PATH")
        if not chrome_path:
            candidates = _glob.glob(
                os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome")
            )
            if candidates:
                chrome_path = sorted(candidates)[-1]
        if chrome_path and os.path.exists(chrome_path):
            cmd += ["--executable-path", chrome_path]
    return cmd

CHILD_CMD = _build_child_cmd()

# Tool whose response we augment with an inline image. Keep this name aligned
# with what playwright-mcp actually advertises.
TARGET_TOOL = "browser_take_screenshot"


def _dlog(msg: str) -> None:
    if not DEBUG:
        return
    try:
        with open(DEBUG_LOG, "a") as f:
            f.write(msg.rstrip("\n") + "\n")
    except Exception:
        pass


def _pending_screenshots() -> dict:
    # request_id -> filename (for matching responses to requests)
    return {}


def _attach_image_to_result(result_obj: dict, filename: str) -> dict:
    """Mutate a `tools/call` response.result to include an MCP image content block.

    Returns the same dict (mutated). If the PNG can't be read, leaves the
    result alone but appends a text note so the agent knows something failed.
    """
    if not filename:
        _dlog("WARNING: browser_take_screenshot returned no filename — image NOT attached (vision=ON but text-only)")
        import sys; print(f"[vision-chain WARNING] no filename in screenshot result — image NOT attached", file=sys.stderr, flush=True)
        return result_obj
    p = Path.cwd() / filename
    if not p.exists():
        msg = f"\n[vision-chain WARNING: {filename} not found at {p}; image NOT attached — vision=ON but text-only]"
        _dlog(f"WARNING: {msg}")
        import sys; print(msg, file=sys.stderr, flush=True)
        result_obj.setdefault("content", []).append({"type": "text", "text": msg})
        return result_obj
    try:
        data = p.read_bytes()
    except Exception as e:
        result_obj.setdefault("content", []).append({
            "type": "text",
            "text": f"\n[vision-chain: failed to read {filename}: {e}]",
        })
        return result_obj
    b64 = base64.b64encode(data).decode("ascii")
    result_obj.setdefault("content", []).insert(0, {
        "type": "image",
        "data": b64,
        "mimeType": "image/png",
    })
    # Append an explicit success marker so the agent (and a debugger) can see
    # this happened. Keep terse to avoid priming.
    result_obj["content"].append({
        "type": "text",
        "text": f"[vision-chain: attached {filename} ({len(data)} bytes)]",
    })
    return result_obj


def _maybe_intercept_request(line: str, pending: dict) -> str:
    """Inspect parent->child line. If it's a tools/call for browser_take_screenshot,
    record the request id+filename so we can augment the response later.
    Returns the line unchanged."""
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        return line
    if msg.get("method") == "tools/call":
        params = msg.get("params") or {}
        tname = params.get("name", "")
        if tname == TARGET_TOOL:
            args = params.get("arguments") or {}
            fname = args.get("filename") or args.get("path") or ""
            req_id = msg.get("id")
            pending[req_id] = fname
            _dlog(f"intercept request id={req_id} filename={fname!r}")
    return line


def _saved_path_from_result(result: dict) -> str:
    """Return the PNG path Playwright MCP says it saved the screenshot to, or ''."""
    import re
    text = " ".join(c.get("text", "") for c in result.get("content") or [] if isinstance(c, dict))
    found = re.findall(r"path: '([^']+\.png)'", text) or re.findall(r"save it as (\S+\.png)", text)
    return found[-1] if found else ""


def _maybe_intercept_response(line: str, pending: dict) -> str:
    """Inspect child->parent line. If it's the response to a pending screenshot
    call, augment the result with an inline image and return the modified JSON."""
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        return line
    req_id = msg.get("id")
    if req_id in pending:
        fname = pending.pop(req_id)
        result = msg.get("result")
        if isinstance(result, dict) and any(isinstance(c, dict) and c.get("type") == "image"
                                            for c in result.get("content") or []):
            # Without a filename, Playwright MCP already returns the screenshot
            # inline. Do not attach a second copy; just mark it as delivered.
            result["content"].append({"type": "text", "text": "[vision-chain: attached inline image from the browser tool]"})
            _dlog(f"response id={req_id} already had an inline image; marked, not duplicated")
            return json.dumps(msg) + "\n"
        if isinstance(result, dict) and not fname:
            # No filename and no inline image: use the path Playwright MCP reports.
            fname = _saved_path_from_result(result)
            _dlog(f"response id={req_id} had no requested filename; reply names {fname!r}")
        if isinstance(result, dict):
            _attach_image_to_result(result, fname)
            _dlog(f"augmented response id={req_id} filename={fname!r} content_len={len(result.get('content', []))}")
            return json.dumps(msg) + "\n"
        else:
            _dlog(f"response id={req_id} had no dict result; passthrough")
    return line


def main() -> None:
    _dlog(f"=== chain start, pid={os.getpid()}, cwd={os.getcwd()} ===")
    try:
        child = subprocess.Popen(
            CHILD_CMD,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,            # unbuffered — matters for binary streams
        )
    except Exception as e:
        sys.stderr.write(f"[chain] failed to start child {CHILD_CMD}: {e}\n")
        sys.exit(1)

    pending = _pending_screenshots()

    # Use binary stdio to dodge Python text-mode buffering quirks under MCP harnesses.
    # Under PYTHONUNBUFFERED=1 (set by scripts/smoke_runs.py) stdout.buffer is
    # already a raw FileIO with no .raw attribute, so fall back to it.
    parent_in_fd = getattr(sys.stdin.buffer, "raw", sys.stdin.buffer) if hasattr(sys.stdin, "buffer") else sys.stdin
    parent_out_fd = getattr(sys.stdout.buffer, "raw", sys.stdout.buffer) if hasattr(sys.stdout, "buffer") else sys.stdout
    child_in_fd = child.stdin
    child_out_fd = child.stdout

    # Pump stderr from child to our stderr in a separate thread so it doesn't fill its buffer.
    import threading
    def _drain_child_stderr():
        try:
            while True:
                chunk = child.stderr.read(4096)
                if not chunk: break
                _dlog(f"[child stderr] {chunk[:400].decode(errors='replace')}")
        except Exception as e:
            _dlog(f"[child stderr drain] {e}")
    threading.Thread(target=_drain_child_stderr, daemon=True).start()

    def _read_line(fd) -> bytes:
        # Read one line of bytes. Returns b'' on EOF.
        out = bytearray()
        while True:
            ch = fd.read(1) if hasattr(fd, "read") else os.read(fd.fileno(), 1)
            if not ch:
                return bytes(out)
            out.append(ch[0] if isinstance(ch, (bytes, bytearray)) else ord(ch))
            if ch in (b"\n", "\n"):
                return bytes(out)

    def _intercept_req_bytes(line_bytes: bytes) -> bytes:
        try:
            s = line_bytes.decode("utf-8")
        except Exception:
            return line_bytes
        new_s = _maybe_intercept_request(s, pending)
        return new_s.encode("utf-8") if isinstance(new_s, str) else line_bytes

    def _intercept_resp_bytes(line_bytes: bytes) -> bytes:
        try:
            s = line_bytes.decode("utf-8")
        except Exception:
            return line_bytes
        new_s = _maybe_intercept_response(s, pending)
        return new_s.encode("utf-8") if isinstance(new_s, str) else line_bytes

    # Multiplex with select on raw fds.
    parent_fd_int = parent_in_fd.fileno() if hasattr(parent_in_fd, "fileno") else parent_in_fd
    child_fd_int = child_out_fd.fileno()

    _dlog(f"entering loop; parent_fd={parent_fd_int} child_fd={child_fd_int}")

    while True:
        if child.poll() is not None:
            _dlog(f"child exited with code {child.returncode}")
            break

        try:
            readable, _, _ = select.select([parent_fd_int, child_fd_int], [], [], 1.0)
        except (OSError, ValueError) as e:
            _dlog(f"select error: {e}")
            break

        for fd in readable:
            if fd == parent_fd_int:
                # Read one line from parent
                buf = bytearray()
                while True:
                    try:
                        b = os.read(parent_fd_int, 1)
                    except OSError as e:
                        _dlog(f"parent read OSError: {e}")
                        b = b""
                    if not b:
                        if not buf:
                            _dlog("parent stdin EOF")
                            try: child_in_fd.close()
                            except Exception: pass
                            child.wait(timeout=5)
                            return
                        break
                    buf.extend(b)
                    if b == b"\n":
                        break
                if not buf:
                    continue
                payload = _intercept_req_bytes(bytes(buf))
                try:
                    child_in_fd.write(payload); child_in_fd.flush()
                except (BrokenPipeError, ValueError) as e:
                    _dlog(f"child stdin write failed: {e}")
                    return
            elif fd == child_fd_int:
                buf = bytearray()
                while True:
                    try:
                        b = os.read(child_fd_int, 1)
                    except OSError as e:
                        _dlog(f"child read OSError: {e}")
                        b = b""
                    if not b:
                        if not buf:
                            _dlog("child stdout EOF")
                            return
                        break
                    buf.extend(b)
                    if b == b"\n":
                        break
                if not buf:
                    continue
                payload = _intercept_resp_bytes(bytes(buf))
                try:
                    if hasattr(parent_out_fd, "write"):
                        parent_out_fd.write(payload)
                        if hasattr(parent_out_fd, "flush"):
                            parent_out_fd.flush()
                    else:
                        os.write(parent_out_fd, payload)
                except (BrokenPipeError, ValueError) as e:
                    _dlog(f"parent stdout write failed: {e}")
                    return


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
