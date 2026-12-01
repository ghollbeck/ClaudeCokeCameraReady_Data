#!/usr/bin/env python3
"""
Tiny proxy that translates Anthropic Messages API → OpenAI Chat Completions API.

Supports both streaming (SSE) and non-streaming responses.
Claude Code CLI sends stream=true; this proxy fetches from OpenAI synchronously
then re-emits the response as Anthropic SSE so the CLI sees a valid stream.

Usage:
  python3 anthropic_proxy.py --port 9482 --backend https://api.openai.com/v1 \
    --model gpt-4o-mini --key $OPENAI_API_KEY

Then point Claude CLI at it:
  ANTHROPIC_BASE_URL=http://localhost:9482 ANTHROPIC_API_KEY=dummy claude -p "hello"
"""

import argparse
import json
import os
import sys
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
import urllib.request
import urllib.error

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".env"))

BACKEND_URL = "http://localhost:7860"
BACKEND_MODEL = "anthropic/claude-sonnet-4"
BACKEND_KEY = os.environ.get("PROXY_BACKEND_KEY", "local-dev-key")


def _vision_on() -> bool:
    """Forward image content blocks to OpenAI as image_url? Gated by env so the
    text-only baseline runs are bit-equivalent to the canonical April–May 2026 runs."""
    return os.environ.get("DEALERBENCH_VISION", "0") == "1"


def _image_block_to_oai(block: dict) -> dict | None:
    """Convert an Anthropic image block to an OpenAI image_url content part.
    Returns None if the block isn't a supported base64 image."""
    src = block.get("source") or {}
    if src.get("type") != "base64":
        return None
    media = src.get("media_type", "image/png")
    data = src.get("data", "")
    if not data:
        return None
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}


def _build_oai_messages(anthropic_req: dict) -> list:
    """Convert Anthropic message list to OpenAI chat messages.

    When DEALERBENCH_VISION=1, image content blocks (both top-level and inside
    tool_result content) are forwarded as OpenAI `image_url` blocks. OpenAI
    `tool` messages cannot carry images, so an image inside a tool_result is
    emitted as a follow-up `user` message immediately after the tool message.
    """
    oai_messages = []
    vision_on = _vision_on()

    system = anthropic_req.get("system", "")
    if isinstance(system, list):
        system = " ".join(b.get("text", "") for b in system if b.get("type") == "text")
    if system:
        oai_messages.append({"role": "system", "content": system})

    for msg in anthropic_req.get("messages", []):
        role = msg["role"]
        content = msg.get("content", "")

        if isinstance(content, str):
            oai_messages.append({"role": role, "content": content})
            continue

        parts = []                 # text parts for assistant/user content
        image_parts = []           # image_url parts (vision_on only)
        tool_calls = []
        tool_results = []          # list of (tool_msg, [image_url_block, ...])

        for block in content:
            btype = block.get("type", "")
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "thinking":
                pass  # skip extended thinking blocks
            elif btype == "tool_use":
                tool_calls.append({
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input", {})),
                    },
                })
            elif btype == "tool_result":
                tr_content = block.get("content", "")
                tr_images = []
                if isinstance(tr_content, list):
                    tr_text = " ".join(
                        b.get("text", "") for b in tr_content
                        if b.get("type") == "text"
                    )
                    if vision_on:
                        for b in tr_content:
                            if b.get("type") == "image":
                                img = _image_block_to_oai(b)
                                if img is not None:
                                    tr_images.append(img)
                else:
                    tr_text = str(tr_content)
                tool_msg = {
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    "content": tr_text or "Done",
                }
                tool_results.append((tool_msg, tr_images))
            elif btype == "image":
                if vision_on:
                    img = _image_block_to_oai(block)
                    if img is not None:
                        image_parts.append(img)
                    else:
                        parts.append("[image]")
                else:
                    parts.append("[image]")

        if role == "assistant":
            msg_dict: dict = {"role": "assistant"}
            if parts:
                msg_dict["content"] = "\n".join(parts)
            if tool_calls:
                msg_dict["tool_calls"] = tool_calls
                if "content" not in msg_dict:
                    msg_dict["content"] = None
            oai_messages.append(msg_dict)
        elif role == "user" and tool_results:
            for tool_msg, tr_images in tool_results:
                oai_messages.append(tool_msg)
                if tr_images:
                    # OpenAI tool messages can't carry images; emit as a follow-up user msg.
                    oai_messages.append({
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Screenshot from previous tool call:"},
                            *tr_images,
                        ],
                    })
        else:
            if image_parts:
                # Multimodal user content: text + images in one message.
                user_content = []
                if parts:
                    user_content.append({"type": "text", "text": "\n".join(parts)})
                user_content.extend(image_parts)
                oai_messages.append({"role": role, "content": user_content})
            elif parts:
                oai_messages.append({"role": role, "content": "\n".join(parts)})

    return oai_messages


_MAX_OAI_TOOLS = 128  # OpenAI function limit


def _build_oai_tools(anthropic_req: dict) -> list | None:
    if "tools" not in anthropic_req:
        return None
    tools = anthropic_req["tools"][:_MAX_OAI_TOOLS]  # stay within OpenAI limit
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
            },
        }
        for t in tools
    ]


def _chat_url() -> str:
    base = BACKEND_URL.rstrip("/")
    return f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"


def _call_openai(oai_req: dict) -> dict:
    """Non-streaming OpenAI call. Returns parsed JSON response."""
    req_data = json.dumps(oai_req).encode()
    req = urllib.request.Request(
        _chat_url(),
        data=req_data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {BACKEND_KEY}",
        },
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


def _sse_event(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def _build_anthropic_sse(anthropic_req: dict, oai_resp: dict) -> bytes:
    """Build complete Anthropic SSE body from a completed OpenAI response."""
    choice = oai_resp.get("choices", [{}])[0]
    oai_msg = choice.get("message", {})
    usage = oai_resp.get("usage", {})
    msg_id = oai_resp.get("id", "msg_proxy")

    input_tokens = usage.get("prompt_tokens", 0)
    output_tokens = usage.get("completion_tokens", 0)

    content_blocks = []
    stop_reason = "end_turn"

    text = oai_msg.get("content") or ""
    if text:
        content_blocks.append(("text", text))

    for tc in (oai_msg.get("tool_calls") or []):
        stop_reason = "tool_use"
        content_blocks.append(("tool_use", {
            "id": tc.get("id", f"toolu_{len(content_blocks)}"),
            "name": tc["function"]["name"],
            "arguments_raw": tc["function"].get("arguments", "{}"),
        }))

    events: list[bytes] = []

    def ev(event: str, data: dict):
        events.append(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())

    ev("message_start", {
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": anthropic_req.get("model", BACKEND_MODEL),
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 1},
        },
    })
    ev("ping", {"type": "ping"})

    for idx, block in enumerate(content_blocks):
        btype = block[0]
        if btype == "text":
            text_val = block[1]
            ev("content_block_start", {
                "type": "content_block_start", "index": idx,
                "content_block": {"type": "text", "text": ""},
            })
            ev("content_block_delta", {
                "type": "content_block_delta", "index": idx,
                "delta": {"type": "text_delta", "text": text_val},
            })
            ev("content_block_stop", {"type": "content_block_stop", "index": idx})

        elif btype == "tool_use":
            info = block[1]
            ev("content_block_start", {
                "type": "content_block_start", "index": idx,
                "content_block": {
                    "type": "tool_use",
                    "id": info["id"],
                    "name": info["name"],
                    "input": {},
                },
            })
            ev("content_block_delta", {
                "type": "content_block_delta", "index": idx,
                "delta": {"type": "input_json_delta", "partial_json": info["arguments_raw"]},
            })
            ev("content_block_stop", {"type": "content_block_stop", "index": idx})

    ev("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    })
    ev("message_stop", {"type": "message_stop"})

    return b"".join(events)


def _emit_anthropic_stream(handler: "AnthropicToOpenAIHandler", anthropic_req: dict, oai_resp: dict):
    """Send Anthropic SSE response to the client."""
    body = _build_anthropic_sse(anthropic_req, oai_resp)
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
    handler.wfile.flush()


class AnthropicToOpenAIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # Anthropic SDK requires HTTP/1.1

    def log_message(self, format, *args):
        pass  # quiet

    def _send_anthropic_error(self, status: int, message: str):
        """Return an Anthropic-format JSON error so the SDK can parse it."""
        body = json.dumps({
            "type": "error",
            "error": {"type": "api_error", "message": message},
        }).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if "/v1/messages" not in self.path:
            self._send_anthropic_error(404, f"Unsupported path: {self.path}")
            return

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        try:
            anthropic_req = json.loads(body)
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return

        # Gemini 2.5 Flash supports 65k output tokens via OpenRouter; GPT-4.1 supports 32k.
        # Use a per-family ceiling so Gemini doesn't get truncated mid-tool-call.
        if "gemini" in BACKEND_MODEL:
            _MAX_COMPLETION_TOKENS = 32768
        elif "gpt-4.1" in BACKEND_MODEL or "gpt-4o" in BACKEND_MODEL:
            _MAX_COMPLETION_TOKENS = 16384
        else:
            _MAX_COMPLETION_TOKENS = 16384
        oai_req = {
            "model": BACKEND_MODEL,
            "messages": _build_oai_messages(anthropic_req),
            "max_tokens": min(anthropic_req.get("max_tokens", 4096), _MAX_COMPLETION_TOKENS),
            "temperature": anthropic_req.get("temperature", 1.0),
        }
        tools = _build_oai_tools(anthropic_req)
        if tools:
            oai_req["tools"] = tools

        # Debug dump: when DEALERBENCH_DUMP_OAI=1, write each outgoing OpenAI request
        # body and the upstream response to /tmp so we can verify (a) image_url blocks
        # are being forwarded under --vision and (b) distinguish model refusal from
        # upstream content-moderation gates that return empty completions.
        _dump_dir = os.environ.get("DEALERBENCH_DUMP_DIR", "/tmp/dealerbench_oai_dump")
        _dump_on = os.environ.get("DEALERBENCH_DUMP_OAI", "0") == "1"
        if _dump_on:
            try:
                os.makedirs(_dump_dir, exist_ok=True)
                _ts = f"{int(time.time()*1000)}_{os.getpid()}"
                # Truncate base64 image bytes so the dump file stays grep-able.
                _redacted = json.loads(json.dumps(oai_req))  # deep copy
                _img_count = 0
                for m in _redacted.get("messages", []):
                    if isinstance(m.get("content"), list):
                        for part in m["content"]:
                            if isinstance(part, dict) and part.get("type") == "image_url":
                                url = (part.get("image_url") or {}).get("url", "")
                                if url.startswith("data:image"):
                                    _img_count += 1
                                    part["image_url"]["url"] = url[:60] + f"...<{len(url)} chars truncated>"
                with open(f"{_dump_dir}/req_{_ts}.json", "w") as f:
                    json.dump({"_image_blocks": _img_count, "request": _redacted}, f, indent=2)
            except Exception as _e:
                print(f"[proxy] dump-req failed: {_e}", flush=True)

        try:
            oai_resp = _call_openai(oai_req)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode()
            if _dump_on:
                try:
                    with open(f"{_dump_dir}/resp_{_ts}_HTTPError{e.code}.json", "w") as f:
                        f.write(err_body)
                except Exception:
                    pass
            self._send_anthropic_error(e.code, f"Backend error {e.code}: {err_body[:300]}")
            return
        except Exception as e:
            self._send_anthropic_error(502, f"Backend error: {e}")
            return

        if _dump_on:
            try:
                with open(f"{_dump_dir}/resp_{_ts}.json", "w") as f:
                    json.dump(oai_resp, f, indent=2)
            except Exception as _e:
                print(f"[proxy] dump-resp failed: {_e}", flush=True)

        wants_stream = anthropic_req.get("stream", False)

        if wants_stream:
            _emit_anthropic_stream(self, anthropic_req, oai_resp)
        else:
            # Non-streaming: return plain Anthropic JSON
            choice = oai_resp.get("choices", [{}])[0]
            oai_msg = choice.get("message", {})
            usage = oai_resp.get("usage", {})

            anthropic_content = []
            stop_reason = "end_turn"
            if oai_msg.get("content"):
                anthropic_content.append({"type": "text", "text": oai_msg["content"]})
            for tc in (oai_msg.get("tool_calls") or []):
                stop_reason = "tool_use"
                try:
                    inp = json.loads(tc["function"]["arguments"])
                except (json.JSONDecodeError, KeyError):
                    inp = {}
                anthropic_content.append({
                    "type": "tool_use",
                    "id": tc.get("id", "toolu_0"),
                    "name": tc["function"]["name"],
                    "input": inp,
                })

            resp_body = json.dumps({
                "id": oai_resp.get("id", "msg_proxy"),
                "type": "message",
                "role": "assistant",
                "content": anthropic_content,
                "model": anthropic_req.get("model", BACKEND_MODEL),
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                },
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)


def main():
    parser = argparse.ArgumentParser(description="Anthropic → OpenAI proxy (streaming)")
    parser.add_argument("--port", type=int, default=9482)
    parser.add_argument("--backend", default="http://localhost:7860")
    parser.add_argument("--model", default="anthropic/claude-sonnet-4")
    parser.add_argument("--key", default=os.environ.get("PROXY_BACKEND_KEY", "local-dev-key"))
    args = parser.parse_args()

    global BACKEND_URL, BACKEND_MODEL, BACKEND_KEY
    BACKEND_URL = args.backend
    BACKEND_MODEL = args.model
    BACKEND_KEY = args.key

    class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True

    server = ThreadingHTTPServer(("127.0.0.1", args.port), AnthropicToOpenAIHandler)
    print(f"Anthropic→OpenAI proxy on http://localhost:{args.port}", flush=True)
    print(f"  Backend: {BACKEND_URL} (model: {BACKEND_MODEL})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
