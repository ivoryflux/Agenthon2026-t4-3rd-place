# SPDX-License-Identifier: MIT
"""A fake House route (OpenAI-compatible POST /v1/chat/completions) for offline tests of the agent.

  python scripts/fake_house.py --port 8099 --mode good      # serve until Ctrl+C
  then run the agent with MODEL_ENDPOINT=http://127.0.0.1:8099 MODEL_TOKEN=x MODEL_NAME=fake

Modes (what every reply looks like):
  good       valid JSON for every entity id the prompt asks for (point from the prompt's reference
             value when given, else 0.1 * position; a label from the prompt's label list)
  garbage    prose, no JSON
  truncated  valid JSON cut off half-way (finish_reason "length")
  partial    valid JSON for the first half of the entities only
  delta      like good, but every point is a small change (0.05% of the reference), not the level
  badvalues  NaN / strings / labels outside the vocabulary / unknown and duplicate ids / lo > hi
  http500    HTTP 500 on every request
  http429    HTTP 429 with Retry-After: 1 on every request
  slow       like good, after sleeping --delay seconds
  mixed      cycles good, garbage, truncated, badvalues, http500
The server records every request body in `FakeHouse.requests`. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CYCLE = ["good", "garbage", "truncated", "badvalues", "http500"]


def entity_ids(prompt: str) -> list[str]:
    m = re.search(r"exactly one object for each of these entity ids: (.+)", prompt)
    return [e.strip() for e in m.group(1).split(",")] if m else []


def labels(prompt: str) -> list[str]:
    m = re.search(r"^LABELS: (.+)$", prompt, re.M)
    return [x.strip() for x in m.group(1).split(",")] if m else []


def references(prompt: str) -> dict[str, float]:
    refs, current = {}, None
    for line in prompt.splitlines():
        m = re.match(r'- \{"entity_id": "([^"]+)"', line)
        if m:
            current = m.group(1)
            continue
        m = re.match(r"\s+pre-cutoff reference value \([^)]*\): (\S+)", line)
        if m and current:
            refs[current] = float(m.group(1))
    return refs


def good_reply(prompt: str, delta: bool = False) -> str:
    ids, labs, refs = entity_ids(prompt), labels(prompt), references(prompt)
    preds = []
    for i, eid in enumerate(ids):
        point = refs.get(eid, 0.1 * (i + 1)) * (0.0005 if delta else 1.01)
        half = max(abs(point) * 0.1, 0.05)
        row = {"entity_id": eid, "reasoning": "fake reply", "point": round(point, 6),
               "lo": round(point - half, 6), "hi": round(point + half, 6)}
        if labs:
            row["label"] = labs[i % len(labs)]
        preds.append(row)
    return json.dumps({"predictions": preds})


def reasons_reply(prompt: str) -> str:
    """A reasons reply: one good quote (case and spacing changed, so matching is exercised), one quote
    that is in no document, one good quote with a deny-listed word in its mechanism."""
    m = re.search(r"^=== (\S+) \(dated [^)]*\)[^\n]*\n(.+)$", prompt, re.M)
    if not m:
        return '{"reasons": []}'
    doc_id, words = m.group(1), m.group(2).split()
    quote = " ".join(words[3:23]).upper()
    ids = re.findall(r"^- (\S+?)(?: \(|:)", prompt.split("SUBMITTED ANSWERS:")[1], re.M)[:2]
    good = {"doc_id": doc_id, "premise": quote, "mechanism": "The stated level sets the base for the forecast.",
            "answer_implication": f"Supports the submitted values for {', '.join(ids)}.", "entities": ids}
    fake = {**good, "premise": "this sentence does not exist anywhere in the frozen corpus at all"}
    denied = {**good, "premise": " ".join(words[30:50]), "mechanism": "As the leaderboard shows, this matters."}
    return json.dumps({"reasons": [good, fake, denied]})


def reply_for(mode: str, prompt: str) -> tuple[int, str, str]:
    """(http status, content, finish_reason)"""
    if "SUBMITTED ANSWERS:" in prompt and mode not in ("http500", "http429", "garbage"):
        return 200, reasons_reply(prompt), "stop"
    if mode == "http500":
        return 500, "", ""
    if mode == "http429":
        return 429, "", ""
    if mode == "garbage":
        return 200, "I think the outlook is broadly positive for all of these entities.", "stop"
    if mode == "truncated":
        text = good_reply(prompt)
        return 200, text[: max(len(text) // 2, 1)], "length"
    if mode == "delta":
        return 200, good_reply(prompt, delta=True), "stop"
    if mode == "partial":
        data = json.loads(good_reply(prompt))
        data["predictions"] = data["predictions"][: max(1, len(data["predictions"]) // 2)]
        return 200, json.dumps(data), "stop"
    if mode == "badvalues":
        ids = entity_ids(prompt)
        rows = [{"entity_id": ids[0] if ids else "X", "point": "NaN", "lo": 1, "hi": 0, "label": "not-a-label"},
                {"entity_id": "NOT_ON_ROSTER", "point": 1.0, "lo": 0.5, "hi": 1.5},
                {"entity_id": ids[-1] if ids else "Y", "point": "abc", "lo": None, "hi": "x"}]
        if ids:
            rows.append({"entity_id": ids[0], "point": 1e300, "lo": -1e300, "hi": 1e300})
        return 200, "```json\n" + json.dumps({"predictions": rows}) + "\n```", "stop"
    return 200, good_reply(prompt), "stop"


class FakeHouse:
    def __init__(self, mode: str = "good", port: int = 0, delay: float = 0.0):
        self.mode, self.delay, self.requests, self._n = mode, delay, [], 0
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with server._lock:
                    server.requests.append(body)
                    n = server._n
                    server._n += 1
                if self.path != "/v1/chat/completions":
                    self.send_response(403)
                    self.end_headers()
                    return
                mode = CYCLE[n % len(CYCLE)] if server.mode == "mixed" else server.mode
                if mode == "slow":
                    time.sleep(server.delay)
                    mode = "good"
                prompt = body["messages"][-1]["content"]
                status, content, reason = reply_for(mode, prompt)
                if status != 200:
                    self.send_response(status)
                    if status == 429:
                        self.send_header("Retry-After", "1")
                    self.end_headers()
                    self.wfile.write(b'{"error": {"message": "fake failure"}}')
                    return
                raw = json.dumps({
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                 "finish_reason": reason}],
                    "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(content) // 4},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeHouse":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--mode", default="good", choices=["good", "garbage", "truncated", "partial", "delta", "badvalues",
                                                      "http500", "http429", "slow", "mixed"])
    ap.add_argument("--delay", type=float, default=5.0)
    args = ap.parse_args()
    with FakeHouse(args.mode, args.port, args.delay) as fake:
        print(f"fake House on {fake.url} (mode {args.mode}); Ctrl+C to stop", flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
