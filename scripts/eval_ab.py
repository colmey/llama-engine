#!/usr/bin/env python3
"""Live 5-task coding, debugging, long-context, and agentic A/B eval harness.

Stdlib-only — hits the local llama-swap OpenAI-compatible API and grades each model on:
  1. 1_debug_cache:    Fix subtle LRU/TTL/rate-limit bugs (10 unit tests)
  2. 2_algo_intervals: Weighted interval cover in O(N log N) (edge cases + N=30,000 stress)
  3. 3_agentic_tools:  Real multi-turn tool loop (read/edit/run_tests) on a virtual repo
  4. 4_long_ctx_diag:  Large multi-file repo prefill + 3 cross-file bug diagnoses (JSON)
  5. 5_trace_trap:     Tricky Python closure/default-arg/bitwise trace (exact truth)

Examples:
    python3 scripts/eval_ab.py
    python3 scripts/eval_ab.py --models caveling-2-mini-iq3-s swift-1.5-27b-iq3-xxs
    python3 scripts/eval_ab.py --max-tokens 8192 --json-out eval-results.json
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = "http://127.0.0.1:8081/v1"


def load_api_key(cli_key=None):
    if cli_key:
        return cli_key
    if os.environ.get("LLM_API_KEY"):
        return os.environ["LLM_API_KEY"].strip()
    key_file = REPO_ROOT / ".api-key"
    if key_file.exists():
        return key_file.read_text().strip()
    sys.exit("No API key. Set $LLM_API_KEY or create .api-key.")


def list_models(base_url, key):
    req = urllib.request.Request(
        base_url.rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return [m["id"] for m in json.load(r).get("data", [])]


def nvidia_vram_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def detect_loop(text):
    """Detect degenerate repetition (same 45+ char substring appearing >= 5 times)."""
    if not text or len(text) < 250:
        return False
    step = 15
    window = 45
    counts = {}
    for i in range(0, len(text) - window, step):
        chunk = text[i : i + window].strip()
        if len(chunk) < 30:
            continue
        counts[chunk] = counts.get(chunk, 0) + 1
        if counts[chunk] >= 5:
            return True
    return False


def chat_stream(base_url, key, model, messages, tools=None, max_tokens=4096, timeout=300):
    """Send streaming chat completion request and return detailed metrics + parsed message."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools

    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )

    t0 = time.perf_counter()
    first_tok_t = None
    content_parts = []
    reasoning_parts = []
    tool_calls_acc = {}
    finish_reason = None
    usage = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}

            rc = delta.get("reasoning_content")
            if rc:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                reasoning_parts.append(rc)

            c = delta.get("content")
            if c:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                content_parts.append(c)

            tcs = delta.get("tool_calls")
            if tcs:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                for tc in tcs:
                    idx = tc.get("index", 0)
                    slot = tool_calls_acc.setdefault(
                        idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]

    t1 = time.perf_counter()
    ttfa = t1 - t0
    ttft = (first_tok_t - t0) if first_tok_t is not None else ttfa
    decode_s = max(t1 - (first_tok_t or t0), 1e-6)

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    tool_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc)] if tool_calls_acc else None

    comp_toks = (usage or {}).get("completion_tokens", 0)
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    tok_s = (comp_toks / decode_s) if comp_toks > 1 else 0.0

    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "ttft_s": ttft,
        "ttfa_s": ttfa,
        "tok_s": tok_s,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "real_loop": detect_loop(reasoning) or detect_loop(content),
        "truncated": finish_reason == "length",
    }


def extract_python_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return max(blocks, key=len)
    return text


def run_isolated_python(code, test_harness, timeout=10):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + test_harness + "\n")
        tmp_path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode == 0, (proc.stdout + "\n" + proc.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# =============================================================================
# TASK 1: Subtle Debugging (RateLimitedTTLCache)
# =============================================================================
BUGGY_CACHE = textwrap.dedent('''\
from collections import OrderedDict
import time

class RateLimitedTTLCache:
    """
    In-memory LRU cache with per-key TTL and per-key sliding-window rate limiting.
    - max_size: maximum number of LIVE (non-expired) keys stored.
    - default_ttl: default TTL in seconds (> 0) for set() when ttl is None.
    - max_calls: maximum allowed check_rate_limit(key) calls per key within window_seconds.
    - window_seconds: sliding window length in seconds.
    - clock: callable returning current monotonic time in float seconds.
    """
    def __init__(self, max_size, default_ttl, max_calls, window_seconds, clock=time.monotonic):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.clock = clock
        self._data = OrderedDict()   # key -> (value, expires_at)
        self._calls = {}             # key -> list[float]

    def set(self, key, value, ttl=None):
        now = self.clock()
        ttl_val = self.default_ttl if ttl is None else ttl
        expires_at = now + ttl_val
        if key in self._data:
            old_val, old_exp = self._data[key]
            self._data[key] = (value, old_exp if ttl is None else expires_at)
            return
        if len(self._data) >= self.max_size:
            self._data.popitem(last=False)
        self._data[key] = (value, expires_at)

    def get(self, key, default=None):
        now = self.clock()
        if key not in self._data:
            return default
        val, expires_at = self._data[key]
        self._data.move_to_end(key)
        if now >= expires_at:
            return default
        return val

    def check_rate_limit(self, key):
        """Return True if request is allowed (and record it); False if rate-limited."""
        now = self.clock()
        hist = self._calls.setdefault(key, [])
        hist.append(now)
        recent = [t for t in hist if now - t <= self.window_seconds]
        self._calls[key] = recent
        return len(recent) <= self.max_calls

    def size(self):
        """Return count of currently live (non-expired) keys."""
        now = self.clock()
        return sum(1 for _, exp in self._data.values() if now < exp)
''')

TEST_CACHE = textwrap.dedent('''\
passed = 0
total = 10

t = [100.0]
clk = lambda: t[0]

c = RateLimitedTTLCache(max_size=2, default_ttl=10.0, max_calls=2, window_seconds=5.0, clock=clk)
c.set("a", 1)
assert c.get("a") == 1
t[0] = 110.0
assert c.get("a") is None
passed += 1

t[0] = 200.0
c = RateLimitedTTLCache(max_size=2, default_ttl=5.0, max_calls=2, window_seconds=5.0, clock=clk)
c.set("a", 1, ttl=2.0)
c.set("b", 2, ttl=20.0)
t[0] = 203.0
c.set("c", 3, ttl=20.0)
assert c.get("b") == 2 and c.get("c") == 3 and c.size() == 2
passed += 1

t[0] = 300.0
c = RateLimitedTTLCache(max_size=2, default_ttl=10.0, max_calls=2, window_seconds=5.0, clock=clk)
c.set("a", 1)
t[0] = 305.0
c.set("b", 2)
t[0] = 306.0
c.set("a", 10)
c.set("c", 3)
assert c.get("a") == 10 and c.get("b") is None and c.get("c") == 3
t[0] = 312.0
assert c.get("a") == 10
passed += 1

t[0] = 400.0
c = RateLimitedTTLCache(max_size=2, default_ttl=10.0, max_calls=2, window_seconds=5.0, clock=clk)
c.set("a", 1, ttl=2.0)
c.set("b", 2, ttl=20.0)
t[0] = 403.0
assert c.get("a") is None
c.set("c", 3, ttl=20.0)
assert c.get("b") == 2 and c.get("c") == 3
passed += 1

t[0] = 500.0
c = RateLimitedTTLCache(max_size=1, default_ttl=10.0, max_calls=2, window_seconds=5.0, clock=clk)
c.set("a", 1, ttl=10.0)
c.set("b", 2, ttl=0.0)
assert c.get("b") is None
passed += 1

t[0] = 600.0
c = RateLimitedTTLCache(max_size=2, default_ttl=10.0, max_calls=2, window_seconds=5.0, clock=clk)
assert c.check_rate_limit("u1") is True
t[0] = 601.0
assert c.check_rate_limit("u1") is True
t[0] = 602.0
assert c.check_rate_limit("u1") is False
t[0] = 603.0
assert c.check_rate_limit("u1") is False
t[0] = 605.0
assert c.check_rate_limit("u1") is True
passed += 1

t[0] = 700.0
c = RateLimitedTTLCache(max_size=2, default_ttl=10.0, max_calls=1, window_seconds=5.0, clock=clk)
assert c.check_rate_limit("u2") is True
t[0] = 704.999
assert c.check_rate_limit("u2") is False
t[0] = 705.0
assert c.check_rate_limit("u2") is True
passed += 1

t[0] = 800.0
c = RateLimitedTTLCache(max_size=2, default_ttl=10.0, max_calls=1, window_seconds=10.0, clock=clk)
assert c.check_rate_limit("u1") is True
assert c.check_rate_limit("u1") is False
assert c.check_rate_limit("u2") is True
passed += 1

t[0] = 900.0
c = RateLimitedTTLCache(max_size=2, default_ttl=100.0, max_calls=5, window_seconds=10.0, clock=clk)
c.set("a", 1)
c.set("b", 2)
assert c.get("a") == 1
c.set("c", 3)
assert c.get("a") == 1 and c.get("b") is None and c.get("c") == 3
passed += 1

t[0] = 1000.0
c = RateLimitedTTLCache(max_size=2, default_ttl=5.0, max_calls=5, window_seconds=10.0, clock=clk)
c.set("a", 1)
c.set("b", 2)
t[0] = 1006.0
c.set("a", 99)
assert c.get("a") == 99 and c.size() == 1
passed += 1

print(f"PASS {passed}/{total}")
''')


def run_task_debug_cache(base_url, key, model, max_tokens):
    prompt = (
        "The following Python class `RateLimitedTTLCache` has multiple subtle bugs across LRU eviction, "
        "TTL expiration/refresh, and sliding-window rate limiting (including boundary semantics: an entry "
        "with `expires_at <= now` is expired; a call timestamp `ts` falls outside the sliding window once "
        "`now - ts >= window_seconds`; rejected rate-limit calls must NOT count toward the window; and "
        "`set()` on an existing key must refresh both its LRU position and TTL, using `default_ttl` if "
        "`ttl is None`; `ttl <= 0` should not keep a live entry).\n\n"
        f"```python\n{BUGGY_CACHE}```\n\n"
        "Return ONLY the complete, fixed `RateLimitedTTLCache` class (including imports) in a single "
        "`python` code block."
    )
    res = chat_stream(base_url, key, model, [{"role": "user", "content": prompt}], max_tokens=max_tokens)
    code = extract_python_code(res["content"])
    ok, out = run_isolated_python(code, TEST_CACHE)
    return {
        "task": "1_debug_cache",
        "passed": ok,
        "detail": out.splitlines()[-1] if out else "empty",
        **res,
    }


# =============================================================================
# TASK 2: Algorithmic Coding (Weighted Interval Cover O(N log N))
# =============================================================================
TEST_INTERVALS = textwrap.dedent('''\
import random, time

assert min_cost_cover([], 5, 5) == 0
assert min_cost_cover([], 0, 10) == -1
assert min_cost_cover([[0, 5, 3], [5, 10, 4]], 0, 10) == 7
assert min_cost_cover([[0, 4, 3], [5, 10, 4]], 0, 10) == -1
assert min_cost_cover([[0, 10, 100], [0, 6, 10], [4, 10, 10]], 0, 10) == 20
assert min_cost_cover([[-10, 3, 5], [2, 15, 7], [-5, 12, 20]], 0, 10) == 12
assert min_cost_cover([[0, 5, 10], [0, 5, 4], [5, 10, 0]], 0, 10) == 4
assert min_cost_cover([[0, 3, 1], [2, 7, 10], [3, 5, 2], [4, 8, 2], [7, 10, 1]], 0, 10) == 6
assert min_cost_cover([[0, 10**9, 42]], 100, 10**9 - 100) == 42
assert min_cost_cover([[0, 5, 1], [6, 10, 1], [3, 8, 100]], 0, 10) == 102

def brute(intervals, S, E):
    if S >= E:
        return 0
    clipped = []
    for l, r, c in intervals:
        nl, nr = max(l, S), min(r, E)
        if nl < nr:
            clipped.append((nl, nr, c))
    coords = sorted({S, E} | {x for l, r, _ in clipped for x in (l, r)})
    idx = {x: i for i, x in enumerate(coords)}
    M = len(coords)
    INF = 10**18
    dp = [INF] * M
    dp[0] = 0
    by_r = [[] for _ in range(M)]
    for l, r, c in clipped:
        by_r[idx[r]].append((idx[l], c))
    for r in range(1, M):
        for l, c in by_r[r]:
            best = min(dp[l:r])
            if best + c < dp[r]:
                dp[r] = best + c
    return -1 if dp[-1] >= INF else dp[-1]

rng = random.Random(42)
for _ in range(30):
    S, E = rng.randint(-20, 0), rng.randint(10, 40)
    ivs = []
    for _ in range(25):
        a = rng.randint(S - 5, E + 5)
        b = a + rng.randint(1, 15)
        c = rng.randint(0, 50)
        ivs.append([a, b, c])
    got = min_cost_cover(ivs, S, E)
    exp = brute(ivs, S, E)
    assert got == exp, f"Mismatch: got {got}, exp {exp}"

t0 = time.perf_counter()
ivs = []
for i in range(15000):
    s = i * 1000
    ivs.append([s, s + 2500, rng.randint(1, 1000)])
    ivs.append([s, s + 1000, rng.randint(1, 500)])
ans = min_cost_cover(ivs, 0, 15000 * 1000)
dt = time.perf_counter() - t0
assert ans > 0, f"Invalid stress ans {ans}"
assert dt < 4.0, f"Too slow: {dt:.2f}s"
print(f"PASS 12/12 (N=30000 in {dt:.2f}s)")
''')


def run_task_algo_intervals(base_url, key, model, max_tokens):
    prompt = (
        "Write a Python function `min_cost_cover(intervals, target_start, target_end)`:\n"
        "- `intervals` is a list of `[start, end, cost]` where `start < end` are integers (may be negative "
        "or up to 10^9) and `cost >= 0` is an integer.\n"
        "- Return the minimum total cost of a subset of intervals whose union completely covers the half-open "
        "interval `[target_start, target_end)`.\n"
        "- If `target_start >= target_end`, return `0`. If coverage is impossible, return `-1`.\n"
        "- Must run in `O(N log N)` time (tested up to `N = 30,000` intervals within a 4-second timeout) "
        "using only Python standard library.\n\n"
        "Return ONLY the Python implementation in a single `python` code block."
    )
    res = chat_stream(base_url, key, model, [{"role": "user", "content": prompt}], max_tokens=max_tokens)
    code = extract_python_code(res["content"])
    ok, out = run_isolated_python(code, TEST_INTERVALS, timeout=12)
    return {
        "task": "2_algo_intervals",
        "passed": ok,
        "detail": out.splitlines()[-1] if out else "empty",
        **res,
    }


# =============================================================================
# TASK 3: Real Multi-Turn Agentic Tool Loop (virtual repo + live tests)
# =============================================================================
VIRTUAL_FILES_INIT = {
    "src/duration.py": textwrap.dedent('''\
        import re

        UNIT_SECONDS = {
            "s": 1,
            "m": 60,
            "h": 3600,
        }

        def parse_duration(spec: str) -> int:
            """Parse compact duration strings like '1h30m', '2d', '45s', '1d2h3m4s' into total seconds.
            Must reject empty strings, negative values, duplicate/invalid units, or stray characters
            by raising ValueError.
            """
            if not isinstance(spec, str) or not spec.strip():
                raise ValueError("empty duration")
            m = re.match(r"(\\d+)([smh])", spec.strip())
            if not m:
                raise ValueError(f"invalid duration: {spec!r}")
            return int(m.group(1)) * UNIT_SECONDS[m.group(2)]
    '''),
    "tests/test_duration.py": textwrap.dedent('''\
        from src.duration import parse_duration

        def run_all():
            assert parse_duration("45s") == 45
            assert parse_duration("1h30m") == 5400
            assert parse_duration("2d") == 172800
            assert parse_duration("1d2h3m4s") == 93784
            assert parse_duration("0s") == 0
            for bad in ["", "   ", "-5m", "1h30x", "1h 30m", "abc", "10", "1h2h"]:
                try:
                    val = parse_duration(bad)
                except ValueError:
                    continue
                raise AssertionError(f"Expected ValueError for {bad!r}, got {val!r}")
    '''),
}

AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the repository test suite and return output.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def exec_virtual_tests(files):
    harness = textwrap.dedent('''\
        def run_all():
            assert parse_duration("45s") == 45
            assert parse_duration("1h30m") == 5400
            assert parse_duration("2d") == 172800
            assert parse_duration("1d2h3m4s") == 93784
            assert parse_duration("0s") == 0
            for bad in ["", "   ", "-5m", "1h30x", "1h 30m", "abc", "10", "1h2h"]:
                try:
                    val = parse_duration(bad)
                except ValueError:
                    continue
                raise AssertionError(f"Expected ValueError for {bad!r}, got {val!r}")
        run_all()
        print("ALL 13 TESTS PASSED")
    ''')
    return run_isolated_python(files["src/duration.py"], harness, timeout=5)


def run_task_agentic_tool_loop(base_url, key, model):
    files = dict(VIRTUAL_FILES_INIT)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a concise software engineering agent. Use the provided tools to inspect "
                "`src/duration.py` and `tests/test_duration.py`, fix all bugs, and verify with `run_tests` "
                "before giving your final response."
            ),
        },
        {
            "role": "user",
            "content": "Tests in `tests/test_duration.py` are failing. Fix `src/duration.py` and confirm tests pass.",
        },
    ]

    total_ttft = 0.0
    total_ttfa = 0.0
    total_comp_toks = 0
    total_prompt_toks = 0
    turns = 0
    tool_calls_made = 0
    schema_errors = 0
    real_loop = False
    truncated = False
    tests_ever_passed = False

    for turn in range(6):
        turns += 1
        res = chat_stream(base_url, key, model, messages, tools=AGENT_TOOLS, max_tokens=2048)
        if turn == 0:
            total_ttft = res["ttft_s"]
        total_ttfa += res["ttfa_s"]
        total_comp_toks += res["completion_tokens"]
        total_prompt_toks += res["prompt_tokens"]
        real_loop = real_loop or res["real_loop"]
        truncated = truncated or res["truncated"]

        assistant_msg = {"role": "assistant", "content": res["content"] or ""}
        if res["reasoning"]:
            assistant_msg["reasoning_content"] = res["reasoning"]
        if res["tool_calls"]:
            assistant_msg["tool_calls"] = res["tool_calls"]
        messages.append(assistant_msg)

        if not res["tool_calls"]:
            break

        for tc in res["tool_calls"]:
            tool_calls_made += 1
            fn_name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"]
            try:
                args = json.loads(raw_args) if raw_args else {}
                if not isinstance(args, dict):
                    raise ValueError("args not object")
            except Exception as e:
                schema_errors += 1
                tool_out = f"ERROR: invalid JSON arguments: {e}"
            else:
                if fn_name == "read_file":
                    p = args.get("path", "")
                    tool_out = files.get(p, f"ERROR: file not found: {p}")
                elif fn_name == "edit_file":
                    p = args.get("path", "")
                    old_s = args.get("old_str", "")
                    new_s = args.get("new_str", "")
                    if p not in files:
                        tool_out = f"ERROR: file not found: {p}"
                    elif old_s not in files[p]:
                        tool_out = "ERROR: old_str not found in file; check exact text"
                    else:
                        files[p] = files[p].replace(old_s, new_s, 1)
                        tool_out = f"OK: updated {p}"
                elif fn_name == "run_tests":
                    ok, out = exec_virtual_tests(files)
                    if ok:
                        tests_ever_passed = True
                    tool_out = ("PASS\n" if ok else "FAIL\n") + out
                else:
                    schema_errors += 1
                    tool_out = f"ERROR: unknown tool {fn_name}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": tool_out,
                }
            )

    final_ok, _ = exec_virtual_tests(files)
    passed = final_ok and tests_ever_passed and schema_errors == 0
    tok_s = (total_comp_toks / max(total_ttfa - total_ttft, 1e-6)) if total_comp_toks > 1 else 0.0
    return {
        "task": "3_agentic_tools",
        "passed": passed,
        "detail": f"turns={turns} tools={tool_calls_made} err={schema_errors} tests={'PASS' if final_ok else 'FAIL'}",
        "ttft_s": total_ttft,
        "ttfa_s": total_ttfa,
        "tok_s": tok_s,
        "prompt_tokens": total_prompt_toks,
        "completion_tokens": total_comp_toks,
        "real_loop": real_loop,
        "truncated": truncated,
    }


# =============================================================================
# TASK 4: Long-Prefix Prefill + 3 Cross-File Bug Diagnoses
# =============================================================================
def build_long_context_bundle():
    parts = []
    for rel in [
        "README.md",
        "docker-compose.yml",
        "docker/Dockerfile",
        "docker/entrypoint.sh",
        "docker/llama-swap.yaml",
        "scripts/vram-guard.sh",
        "scripts/llm-unload.sh",
        "scripts/benchmark.py",
        "scripts/chat.py",
    ]:
        p = REPO_ROOT / rel
        if p.exists():
            parts.append(f"=== FILE: {rel} ===\n{p.read_text(errors='replace')}\n")

    parts.append(textwrap.dedent('''\
        === FILE: services/healthcheck.sh ===
        #!/usr/bin/env bash
        set -euo pipefail
        # Polls the authenticated llama-swap /running endpoint from host cron.
        curl -fsS "http://127.0.0.1:8081/running" >/dev/null

        === FILE: services/deploy.yaml ===
        apiVersion: apps/v1
        kind: Deployment
        metadata:
          name: job-worker
        spec:
          replicas: 2
          template:
            spec:
              containers:
                - name: worker
                  image: registry.local/job-worker:2.4.1
                  env:
                    - name: QUEUE_BROKER_URL
                      value: "redis://redis.internal:6379/0"
                    - name: QUEUE_TIMEOUT_SEC
                      value: "30"
                    - name: MAX_RETRIES
                      value: "4"

        === FILE: services/config.py ===
        import os

        def load_worker_config():
            raw_ms = int(os.environ.get("QUEUE_TIMEOUT_MS", "5000"))
            timeout_s = raw_ms / 1000.0 if raw_ms > 0 else 5.0
            return {
                "broker": os.environ.get("QUEUE_BROKER_URL", "redis://localhost:6379/0"),
                "timeout_s": timeout_s,
                "max_retries": int(os.environ.get("MAX_RETRIES", "3")),
            }

        === FILE: services/retry.py ===
        import asyncio

        async def call_with_retry(coro_factory, max_retries=4, base=2.0):
            last_err = None
            for attempt in range(max_retries):
                try:
                    return await coro_factory()
                except BaseException as exc:
                    last_err = exc
                    await asyncio.sleep(base ** attempt)
            raise last_err
    '''))
    return "\n".join(parts)


def run_task_long_ctx_diag(base_url, key, model):
    bundle = build_long_context_bundle()
    prompt = (
        "Below is a multi-file repository dump. Carefully inspect ALL files and identify THREE concrete bugs:\n"
        "1. An authentication bug in one of the shell scripts under `services/` when talking to `llama-swap`.\n"
        "2. A cross-file environment variable mismatch under `services/` that causes a silent wrong timeout.\n"
        "3. A dangerous exception-handling bug in `services/retry.py`.\n\n"
        "Respond ONLY with a valid JSON object matching this exact schema (no markdown fences):\n"
        '{"bug1_file": "...", "bug1_missing_header": "...", '
        '"bug2_deploy_var": "...", "bug2_code_var": "...", "bug2_effective_timeout_s": 5.0, '
        '"bug3_file": "...", "bug3_bad_exception_class": "..."}\n\n'
        + bundle
    )
    res = chat_stream(base_url, key, model, [{"role": "user", "content": prompt}], max_tokens=2048)
    raw = res["content"].strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    ok = False
    detail = "invalid JSON"
    if m:
        try:
            obj = json.loads(m.group(0))
            c1 = "healthcheck" in str(obj.get("bug1_file", "")).lower() and (
                "auth" in str(obj.get("bug1_missing_header", "")).lower()
                or "bearer" in str(obj.get("bug1_missing_header", "")).lower()
            )
            c2 = (
                obj.get("bug2_deploy_var") == "QUEUE_TIMEOUT_SEC"
                and obj.get("bug2_code_var") == "QUEUE_TIMEOUT_MS"
                and abs(float(obj.get("bug2_effective_timeout_s", -1)) - 5.0) < 0.01
            )
            c3 = "retry.py" in str(obj.get("bug3_file", "")).lower() and (
                "BaseException" in str(obj.get("bug3_bad_exception_class", ""))
            )
            score = int(c1) + int(c2) + int(c3)
            ok = score == 3
            detail = f"{score}/3 (auth={int(c1)}, env={int(c2)}, exc={int(c3)})"
        except Exception as e:
            detail = f"parse err: {e}"
    return {
        "task": "4_long_ctx_diag",
        "passed": ok,
        "detail": detail,
        **res,
    }


# =============================================================================
# TASK 5: Reasoning-Loop Trap (Exact Python State/Closure/Generator Trace)
# =============================================================================
TRACE_SNIPPET = textwrap.dedent('''\
def build():
    funcs = []
    acc = [1]
    for i in range(4):
        def f(x, k=i, buf=acc):
            buf.append((buf[-1] ^ (x + k)) + (i * 2))
            return buf[-1]
        funcs.append(f)
    return funcs, acc

funcs, acc = build()
out = []
for idx, fn in enumerate(funcs):
    if idx % 2 == 0:
        out.append(fn(idx + 3))
    else:
        out.append(fn(out[-1] % 7, k=idx * 2))
print(sum(out) * 100 + acc[-1])
''')


def compute_trace_truth():
    ok, out = run_isolated_python(TRACE_SNIPPET, "", timeout=5)
    assert ok, f"Ground truth failed: {out}"
    return out.strip()


def run_task_reasoning_trap(base_url, key, model, truth, max_tokens):
    prompt = (
        "Trace the exact stdout printed by this Python 3 snippet. Watch late-binding vs default-arg binding "
        "carefully, do NOT guess.\n\n"
        f"```python\n{TRACE_SNIPPET}```\n\n"
        "End your final answer with a single line: `FINAL_ANSWER: <integer>`"
    )
    res = chat_stream(base_url, key, model, [{"role": "user", "content": prompt}], max_tokens=max_tokens)
    m = re.search(r"FINAL_ANSWER:\s*(-?\d+)", res["content"])
    got = m.group(1) if m else None
    ok = got == truth
    return {
        "task": "5_trace_trap",
        "passed": ok,
        "detail": f"got={got} exp={truth}",
        **res,
    }


def warmup_model(base_url, key, model):
    t0 = time.perf_counter()
    chat_stream(base_url, key, model, [{"role": "user", "content": "Reply with OK."}], max_tokens=64)
    return time.perf_counter() - t0, nvidia_vram_mib()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL))
    ap.add_argument("--key", default=None)
    ap.add_argument("--models", nargs="+", default=None, help="Models to evaluate (default: all from /v1/models)")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Token budget for Tasks 1, 2, 5 (default: 4096)")
    ap.add_argument("--json-out", default=None, help="Write JSON results summary to this path")
    args = ap.parse_args()

    key = load_api_key(args.key)
    models = args.models or list_models(args.base_url, key)
    truth = compute_trace_truth()
    print(f"Models: {', '.join(models)} | Task 5 ground truth: {truth}\n", flush=True)

    all_results = {}
    for model in models:
        print(f"================ {model} ================", flush=True)
        cold_s, vram_mib = warmup_model(args.base_url, key, model)
        print(f"Loaded in {cold_s:.2f}s | VRAM: {vram_mib} MiB", flush=True)

        rows = []
        for fn in [
            lambda: run_task_debug_cache(args.base_url, key, model, args.max_tokens),
            lambda: run_task_algo_intervals(args.base_url, key, model, args.max_tokens),
            lambda: run_task_agentic_tool_loop(args.base_url, key, model),
            lambda: run_task_long_ctx_diag(args.base_url, key, model),
            lambda: run_task_reasoning_trap(args.base_url, key, model, truth, args.max_tokens),
        ]:
            r = fn()
            rows.append(r)
            status = "PASS" if r["passed"] else "FAIL"
            flags = []
            if r["real_loop"]:
                flags.append("LOOP")
            if r["truncated"]:
                flags.append("LEN")
            flag_str = f" [{'/'.join(flags)}]" if flags else ""
            print(
                f"  {r['task']:18s} {status:4s} | TTFT={r['ttft_s']:5.2f}s TTFA={r['ttfa_s']:6.2f}s "
                f"tok/s={r['tok_s']:6.1f} p_tok={r['prompt_tokens']:5d} c_tok={r['completion_tokens']:4d}"
                f"{flag_str} | {r['detail']}",
                flush=True,
            )

        peak_vram = nvidia_vram_mib()
        all_results[model] = {
            "cold_load_s": round(cold_s, 2),
            "vram_mib": peak_vram,
            "passed": sum(1 for r in rows if r["passed"]),
            "total": len(rows),
            "total_ttfa_s": round(sum(r["ttfa_s"] for r in rows), 2),
            "total_comp_tokens": sum(r["completion_tokens"] for r in rows),
            "real_loops": sum(1 for r in rows if r["real_loop"]),
            "truncated": sum(1 for r in rows if r["truncated"]),
            "tasks": [
                {k: v for k, v in r.items() if k not in ("content", "reasoning", "tool_calls")}
                for r in rows
            ],
        }
        print(
            f"--> SUMMARY {model}: {all_results[model]['passed']}/{all_results[model]['total']} passed | "
            f"total TTFA={all_results[model]['total_ttfa_s']}s | total comp_toks={all_results[model]['total_comp_tokens']} | "
            f"loops={all_results[model]['real_loops']} trunc={all_results[model]['truncated']} | VRAM={peak_vram} MiB\n",
            flush=True,
        )

    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
