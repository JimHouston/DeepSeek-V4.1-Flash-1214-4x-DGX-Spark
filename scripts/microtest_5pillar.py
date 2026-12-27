#!/usr/bin/env python3
"""Fast (~44s) 5-pillar microtest for screening zero-compile flag variations
against the live DeepSeek-V4.1-Flash-1214-DERISKED-FP8-Pico server.

Pillars:
  1. C1 Code       (~9.2s): RigMark code#1 1024-tok slice (reasoning_effort=low)
                            + LRU 512-tok no-think (exact 0-ULP SHA parity)
  2. C1 Prose      (~8.5s): RigMark prose#1 1024-tok slice (or 8192 full stop ~11.6s)
  3. C32           (~10.7s): 256-tok C32_ident & C32_uniq (exact bench_lru_c32_c64 protocol)
  4. Cold Prefill  (~8.8s): 1x 64K + 1x 128K exact /tokenize IDs + random cache_salt (cached==0)
  5. Quick Fidelity(~6.5s): /v1/completions echo logprobs on long-codebase-32k + 4 diverse
                            short chunks from fidelity_corpus.json -> exact delta NLL vs baseline

Stdlib only, Python 3.10+ compatible.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import re
import secrets
import sys
import time
import urllib.error
import urllib.request
from typing import Any

# ---------------------------------------------------------------------------
# Verified defaults (from 93-wave36b-blackfrost-v2.conf)
# ---------------------------------------------------------------------------
DEFAULT_BASE_URL = "http://127.0.0.1:18888"
DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1214-DERISKED-FP8-Pico"
DEFAULT_KEY_FILE = pathlib.Path.home() / "api-key"
DEFAULT_PROMPTS_FILE = pathlib.Path.home() / "sparkmodelbench/upstream/rigmark/prompts.json"
DEFAULT_CORPUS_FILE = pathlib.Path.home() / "sparkmodelbench/fidelity_corpus.json"

RIGMARK_NONCE_VERSION = "1.1.0"
RIGMARK_COMPARISON_ID = "sparkmodelbench-v1"
RIGMARK_SEED = 20260905

LRU_PROMPT = (
    "Write a complete, production-quality Python implementation of a thread-safe LRU cache "
    "with TTL expiration, O(1) get/put using a doubly linked list and dict, stats tracking, "
    "and comprehensive unit tests. Code only, no explanation."
)

# 4 diverse, non-memorized short chunks (2 code + 2 prose) + 1 long 32K doc
# Covers 33,490 scored tokens (61% of full 47-chunk lane) in ~6.5s instead of 19.5s.
FIDELITY_SHORT_IDS = (
    "code-bench-1",   # Python bench code   (scored=524, ref_nll=0.828243)
    "code-tools-1",   # Agent tools code    (scored=479, ref_nll=1.529701)
    "prose-proto-1",  # Protocol markdown   (scored=448, ref_nll=2.479417)
    "prose-res-1",    # Results/tables prose(scored=609, ref_nll=2.264564)
)
FIDELITY_LONG_ID = "long-codebase-32k"  # (scored=31430, ref_nll=0.558719)

# Embedded reference metrics from ~/deepseek-1214-derisked-v2/eval_v2_prod_final/
# Used automatically if --baseline is not passed; replace with --save-baseline on clean prod.
V2_PROD_REF_FIDELITY = {
    "chunks": {
        "code-bench-1":      {"scored_tokens": 524,   "nll_sum": 433.999407,  "mean_nll": 0.828243},
        "code-tools-1":      {"scored_tokens": 479,   "nll_sum": 732.726922,  "mean_nll": 1.529701},
        "prose-proto-1":     {"scored_tokens": 448,   "nll_sum": 1110.778870, "mean_nll": 2.479417},
        "prose-res-1":       {"scored_tokens": 609,   "nll_sum": 1379.119701, "mean_nll": 2.264564},
        "long-codebase-32k": {"scored_tokens": 31430, "nll_sum": 17560.52570, "mean_nll": 0.558719},
    },
    "short_mean_nll": 1.775061,
    "long_32k_mean_nll": 0.558719,
    "overall_mean_nll": 0.633537,
}
V2_PROD_REF_LRU_SHA16 = "92401afb728eab96"
V2_PROD_REF_PROSE_FULL_SHA = "f50c526770f7123d5efece0a8f67fd8f0866bd82e4ac67d683dc17273920c174"


def rigmark_nonce(comparison_id: str, *parts: object) -> str:
    src = ":".join((RIGMARK_NONCE_VERSION, comparison_id, *(str(p) for p in parts)))
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:32]


def load_api_key(key_file: pathlib.Path) -> str:
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    if key_file.is_file():
        return key_file.read_text(encoding="utf-8").strip()
    return ""


class Client:
    def __init__(self, base_url: str, api_key: str, timeout: float = 240.0) -> None:
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        self.base_url = base
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, json_body: bool = True) -> dict[str, str]:
        h: dict[str, str] = {}
        if json_body:
            h["Content-Type"] = "application/json"
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        return h

    def get_text(self, path: str, timeout: float = 10.0) -> str:
        req = urllib.request.Request(self.base_url + path, headers=self._headers(False))
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")

    def post_json(self, path: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(True),
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def stream_sse(self, path: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(True),
        )
        t0 = time.monotonic()
        t_first = None
        t_first_vis = None
        t_last = None
        usage: dict[str, Any] = {}
        finish_reason = None
        done_marker = False
        measured_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        output_chunks: list[str] = []

        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    done_marker = True
                    break
                ev = json.loads(data_s)
                if isinstance(ev.get("usage"), dict):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason") is not None:
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = ""
                for rk in ("reasoning", "reasoning_content"):
                    val = delta.get(rk)
                    if isinstance(val, str) and val:
                        rc += val
                content = delta.get("content")
                if not isinstance(content, str):
                    content = ""
                if not content and isinstance(ch.get("text"), str):
                    content = ch["text"]
                measured = rc + content
                if measured:
                    now = time.monotonic()
                    if t_first is None:
                        t_first = now
                    if content and t_first_vis is None:
                        t_first_vis = now
                    t_last = now
                    measured_chunks.append(measured)
                    if rc:
                        reasoning_chunks.append(rc)
                    if content:
                        output_chunks.append(content)

        t1 = time.monotonic()
        if t_first is None or t_last is None:
            raise RuntimeError(f"stream {path} emitted no measurable output")
        if "completion_tokens" not in usage or "prompt_tokens" not in usage:
            raise RuntimeError(f"stream {path} omitted final usage")

        pt = int(usage["prompt_tokens"])
        ct = int(usage["completion_tokens"])
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        dec_s = max(t_last - t_first, 1e-9)
        dec_tps = (ct - 1) / dec_s if ct > 1 else 0.0
        rendered = "".join(measured_chunks)
        output = "".join(output_chunks)
        reasoning = "".join(reasoning_chunks)
        return {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "cached_prompt_tokens": cached,
            "ttft_s": round(t_first - t0, 6),
            "ttfv_s": None if t_first_vis is None else round(t_first_vis - t0, 6),
            "decode_s": round(dec_s, 6),
            "wall_s": round(t1 - t0, 6),
            "decode_tps": round(dec_tps, 3),
            "measured_events": len(measured_chunks),
            "done_marker": done_marker,
            "finish_reason": finish_reason,
            "reasoning_chars": len(reasoning),
            "output_chars": len(output),
            "stream_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            "output_sha256": hashlib.sha256(output.encode("utf-8")).hexdigest(),
            "reasoning_sha256": hashlib.sha256(reasoning.encode("utf-8")).hexdigest(),
        }


# ---------------------------------------------------------------------------
# Preflight & Warmup
# ---------------------------------------------------------------------------
def preflight(client: Client, model: str, require_idle: bool) -> dict[str, Any]:
    t0 = time.monotonic()
    client.get_text("/health", timeout=10.0)
    running = waiting = None
    try:
        metrics = client.get_text("/metrics", timeout=5.0)
        m_run = re.search(r"^tensorfold:requests_running\s+(\S+)", metrics, re.M)
        m_wait = re.search(r"^tensorfold:requests_waiting\s+(\S+)", metrics, re.M)
        if m_run:
            running = float(m_run.group(1))
        if m_wait:
            waiting = float(m_wait.group(1))
    except Exception:
        if require_idle:
            raise
    if require_idle and ((running or 0.0) > 0.0 or (waiting or 0.0) > 0.0):
        raise RuntimeError(f"server busy: running={running}, waiting={waiting}")

    # 8-token warmup (eliminates cold socket / first-step jitter)
    warm_payload = {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {
            "enable_thinking": False,
            "thinking": False,
            "thinking_mode": "disabled",
        },
    }
    w = client.stream_sse("/v1/chat/completions", warm_payload, timeout=60.0)
    return {
        "healthy": True,
        "requests_running": running,
        "requests_waiting": waiting,
        "warmup_ct": w["completion_tokens"],
        "wall_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Pillar 1: C1 Code (~9.2s)
# ---------------------------------------------------------------------------
def run_pillar_code(
    client: Client,
    model: str,
    prompts: dict[str, Any],
    code_think_tokens: int,
    code_nothink_tokens: int,
    effort: str,
) -> dict[str, Any]:
    t0 = time.monotonic()

    # 1a. RigMark code prompt #1 (exact nonce, reasoning_effort=low, sliced to 1024 tok)
    req_nonce = rigmark_nonce(RIGMARK_COMPARISON_ID, "decode", "code", 1)
    p_think: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompts["system"]},
            {"role": "user", "content": f"Request nonce: {req_nonce}\n\n{prompts['workloads']['code']}"},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": RIGMARK_SEED,
        "max_tokens": code_think_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if effort != "default":
        p_think["reasoning_effort"] = effort
    r_think = client.stream_sse("/v1/chat/completions", p_think)

    # 1b. LRU Python no-think 512-tok (exact parity with bench_lru_c32_c64.py)
    p_nothink = {
        "model": model,
        "messages": [{"role": "user", "content": LRU_PROMPT}],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": code_nothink_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {
            "enable_thinking": False,
            "thinking": False,
            "thinking_mode": "disabled",
        },
    }
    r_nothink = client.stream_sse("/v1/chat/completions", p_nothink)
    r_nothink["lru_sha16"] = r_nothink["output_sha256"][:16]

    return {
        "think_rigmark1": r_think,
        "nothink_lru": r_nothink,
        "wall_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Pillar 2: C1 Prose (~8.5s at 1024 tok, ~11.6s at 8192 full stop)
# ---------------------------------------------------------------------------
def run_pillar_prose(
    client: Client,
    model: str,
    prompts: dict[str, Any],
    prose_tokens: int,
    effort: str,
) -> dict[str, Any]:
    t0 = time.monotonic()
    req_nonce = rigmark_nonce(RIGMARK_COMPARISON_ID, "decode", "prose", 1)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompts["system"]},
            {"role": "user", "content": f"Request nonce: {req_nonce}\n\n{prompts['workloads']['prose']}"},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": RIGMARK_SEED,
        "max_tokens": prose_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if effort != "default":
        payload["reasoning_effort"] = effort
    r = client.stream_sse("/v1/chat/completions", payload)
    r["pillar_wall_s"] = round(time.monotonic() - t0, 3)
    return r


# ---------------------------------------------------------------------------
# Pillar 3: C32 Throughput (~10.7s for 256-tok C32_ident & C32_uniq)
# ---------------------------------------------------------------------------
def _c32_wave(
    client: Client,
    model: str,
    n: int,
    max_tokens: int,
    uniq: bool,
) -> dict[str, Any]:
    def _one(i: int) -> dict[str, Any]:
        content = f"[Req {i}] {LRU_PROMPT}" if uniq else LRU_PROMPT
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {
                "enable_thinking": False,
                "thinking": False,
                "thinking_mode": "disabled",
            },
        }
        return client.stream_sse("/v1/chat/completions", payload, timeout=240.0)

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        rows = list(ex.map(_one, range(n)))
    wall = max(time.monotonic() - t0, 1e-9)

    tot_ct = sum(r["completion_tokens"] for r in rows)
    avg_dec = sum(r["decode_s"] for r in rows) / n
    max_ttft = max(r["ttft_s"] for r in rows)
    wall_tps = tot_ct / wall
    dec_tps = tot_ct / max(avg_dec, 1e-9)
    sha_counts = collections.Counter(r["output_sha256"][:16] for r in rows)
    modal_sha, modal_cnt = sha_counts.most_common(1)[0]
    min_ct = min(r["completion_tokens"] for r in rows)
    max_ct = max(r["completion_tokens"] for r in rows)
    return {
        "n": n,
        "max_tokens": max_tokens,
        "tot_ct": tot_ct,
        "min_ct": min_ct,
        "max_ct": max_ct,
        "wall_s": round(wall, 3),
        "wall_tps": round(wall_tps, 2),
        "dec_tps": round(dec_tps, 2),
        "per_str_tps": round(dec_tps / n, 2),
        "max_ttft_s": round(max_ttft, 3),
        "modal_sha16": modal_sha,
        "modal_consensus": f"{modal_cnt}/{n}",
        "unique_shas": len(sha_counts),
    }


def run_pillar_c32(client: Client, model: str, n: int, max_tokens: int) -> dict[str, Any]:
    t0 = time.monotonic()
    ident = _c32_wave(client, model, n=n, max_tokens=max_tokens, uniq=False)
    uniq = _c32_wave(client, model, n=n, max_tokens=max_tokens, uniq=True)
    return {
        "C32_ident": ident,
        "C32_uniq": uniq,
        "wall_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Pillar 4: Cold 64K / 128K Prefill (~8.8s total for both)
# ---------------------------------------------------------------------------
def _exact_token_ids(
    client: Client,
    model: str,
    depth: int,
    unit: str,
    req_nonce: str,
) -> list[int]:
    prefix_tokens = client.post_json(
        "/tokenize",
        {
            "model": model,
            "prompt": f"Unique cold-prefill nonce {req_nonce}.\n",
            "add_special_tokens": False,
        },
        timeout=30.0,
    ).get("tokens") or []
    unit_tokens = client.post_json(
        "/tokenize",
        {"model": model, "prompt": unit, "add_special_tokens": False},
        timeout=30.0,
    ).get("tokens") or []
    if not prefix_tokens or not unit_tokens:
        raise RuntimeError("/tokenize returned empty tokens")
    tokens = list(prefix_tokens[:depth])
    while len(tokens) < depth:
        tokens.extend(unit_tokens[: depth - len(tokens)])
    return tokens


def run_pillar_prefill(
    client: Client,
    model: str,
    prompts: dict[str, Any],
    depths: list[int],
) -> dict[str, Any]:
    t0 = time.monotonic()
    out: dict[str, Any] = {}
    unit = prompts["prefill_unit"]
    for depth in depths:
        req_nonce = rigmark_nonce(RIGMARK_COMPARISON_ID, "prefill", depth, 1)
        tokens = _exact_token_ids(client, model, depth, unit, req_nonce)
        salt = secrets.token_urlsafe(32)
        payload = {
            "model": model,
            "prompt": tokens,
            "add_special_tokens": False,
            "max_tokens": 8,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_salt": salt,
        }
        row = client.stream_sse("/v1/completions", payload, timeout=180.0)
        if row["prompt_tokens"] != depth:
            raise RuntimeError(
                f"prefill {depth}: prompt_tokens mismatch ({row['prompt_tokens']} != {depth})"
            )
        cached = row["cached_prompt_tokens"]
        if cached is not None and cached > 0:
            raise RuntimeError(
                f"prefill {depth}: cold prefill violated (cached_tokens={cached} > 0)"
            )
        eff_tps = depth / max(row["ttft_s"], 1e-9)
        out[str(depth)] = {
            "prompt_tokens": row["prompt_tokens"],
            "cached_prompt_tokens": cached,
            "completion_tokens": row["completion_tokens"],
            "ttft_s": row["ttft_s"],
            "wall_s": row["wall_s"],
            "eff_prefill_tps": round(eff_tps, 2),
            "output_sha256": row["output_sha256"],
            "finish_reason": row["finish_reason"],
        }
    out["wall_s"] = round(time.monotonic() - t0, 3)
    return out


# ---------------------------------------------------------------------------
# Pillar 5: Quick Fidelity (~6.5s: 1x long 32K + 4x diverse short chunks)
# ---------------------------------------------------------------------------
def _score_echo_chunk(
    client: Client,
    model: str,
    text: str,
    skip_tokens: int,
    cache_salt: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": text,
        "max_tokens": 1,
        "temperature": 0,
        "echo": True,
        "logprobs": 1,
    }
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    t0 = time.monotonic()
    data = client.post_json("/v1/completions", payload, timeout=180.0)
    wall_s = time.monotonic() - t0

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("echo completion returned no choices")
    lp = choices[0].get("logprobs")
    raw_lps = None
    if isinstance(lp, dict):
        if isinstance(lp.get("token_logprobs"), list):
            raw_lps = lp["token_logprobs"]
        elif isinstance(lp.get("content"), list):
            raw_lps = [r.get("logprob") for r in lp["content"] if isinstance(r, dict)]
    if not raw_lps:
        raise RuntimeError("echo completion omitted token_logprobs")

    usage = data.get("usage") or {}
    pt = usage.get("prompt_tokens")
    if isinstance(pt, int) and pt > 0 and len(raw_lps) >= pt:
        prompt_lps = raw_lps[:pt]
    elif len(raw_lps) > 1:
        prompt_lps = raw_lps[:-1]
    else:
        raise RuntimeError("echo completion did not echo prompt logprobs")

    tail = prompt_lps[skip_tokens:]
    nll_sum = 0.0
    scored = 0
    non_finite = 0
    for val in tail:
        if val is None:
            continue
        if not isinstance(val, (int, float)) or not math.isfinite(val) or val > 0.01:
            non_finite += 1
            continue
        nll_sum += -min(0.0, float(val))
        scored += 1
    if scored < 32:
        raise RuntimeError(f"too few scored prompt logprobs ({scored})")
    mean_nll = nll_sum / scored
    return {
        "prompt_tokens": int(pt) if isinstance(pt, int) else len(prompt_lps),
        "scored_tokens": scored,
        "nll_sum": round(nll_sum, 6),
        "mean_nll": round(mean_nll, 6),
        "ppl": round(math.exp(min(mean_nll, 50.0)), 4),
        "non_finite": non_finite,
        "wall_s": round(wall_s, 3),
    }


def _agg_fidelity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = sum(r["scored_tokens"] for r in rows)
    nll_sum = sum(r["nll_sum"] for r in rows)
    non_finite = sum(r["non_finite"] for r in rows)
    wall_s = sum(r["wall_s"] for r in rows)
    mean_nll = nll_sum / scored if scored else 0.0
    return {
        "chunks": len(rows),
        "scored_tokens": scored,
        "mean_nll": round(mean_nll, 6),
        "ppl": round(math.exp(min(mean_nll, 50.0)), 4),
        "non_finite": non_finite,
        "wall_s": round(wall_s, 3),
    }


def run_pillar_fidelity(
    client: Client,
    model: str,
    corpus_path: pathlib.Path,
    short_ids: tuple[str, ...],
    use_cache_salt: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    raw_bytes = corpus_path.read_bytes()
    corpus_sha = hashlib.sha256(raw_bytes).hexdigest()
    corpus = json.loads(raw_bytes.decode("utf-8"))
    skip_tokens = int(corpus.get("skip_tokens", 32))

    short_by_id = {item["id"]: item for item in corpus["short"]}
    short_rows: list[dict[str, Any]] = []
    for cid in short_ids:
        item = short_by_id[cid]
        salt = secrets.token_urlsafe(24) if use_cache_salt else None
        rec = _score_echo_chunk(client, model, item["text"], skip_tokens, salt)
        short_rows.append({"id": cid, "bucket": "short", "category": item["category"], **rec})

    long_item = corpus["long_32k"]
    salt = secrets.token_urlsafe(24) if use_cache_salt else None
    long_rec = _score_echo_chunk(client, model, long_item["text"], skip_tokens, salt)
    long_row = {
        "id": long_item["id"],
        "bucket": "long_32k",
        "category": long_item["category"],
        **long_rec,
    }

    all_rows = short_rows + [long_row]
    return {
        "corpus_sha256": corpus_sha,
        "skip_tokens": skip_tokens,
        "short": _agg_fidelity(short_rows),
        "long_32k": {
            "id": long_row["id"],
            "prompt_tokens": long_row["prompt_tokens"],
            "scored_tokens": long_row["scored_tokens"],
            "mean_nll": long_row["mean_nll"],
            "ppl": long_row["ppl"],
            "non_finite": long_row["non_finite"],
            "wall_s": long_row["wall_s"],
        },
        "overall": _agg_fidelity(all_rows),
        "chunks": all_rows,
        "wall_s": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Baseline Comparison, Gate Verdict & Scorecard Printer
# ---------------------------------------------------------------------------
def compare_with_baseline(
    res: dict[str, Any],
    base: dict[str, Any] | None,
    max_abs_dnll: float,
) -> dict[str, Any]:
    deltas: dict[str, Any] = {}
    gates: list[str] = []

    # Helper for pct delta
    def _pct(cur: float, ref: float) -> float:
        return round((cur - ref) / ref * 100.0, 2) if ref else 0.0

    # 1. C1 Code
    if "code" in res["pillars"]:
        c = res["pillars"]["code"]
        bc = (base or {}).get("pillars", {}).get("code")
        ct_think = c["think_rigmark1"]
        ct_lru = c["nothink_lru"]
        deltas["code_think_tps_pct"] = (
            _pct(ct_think["decode_tps"], bc["think_rigmark1"]["decode_tps"]) if bc else None
        )
        deltas["code_think_parity"] = (
            ("EXACT" if ct_think["stream_sha256"] == bc["think_rigmark1"]["stream_sha256"] else "DIFF")
            if bc else "NO_BASE"
        )
        deltas["code_lru_tps_pct"] = (
            _pct(ct_lru["decode_tps"], bc["nothink_lru"]["decode_tps"]) if bc else None
        )
        if bc:
            deltas["code_lru_parity"] = "EXACT" if ct_lru["lru_sha16"] == bc["nothink_lru"]["lru_sha16"] else "DIFF"
        elif ct_lru["completion_tokens"] == 512:
            deltas["code_lru_parity"] = "EXACT" if ct_lru["lru_sha16"] == V2_PROD_REF_LRU_SHA16 else "DIFF"
        else:
            deltas["code_lru_parity"] = "NO_BASE"
        if not ct_think["done_marker"] or not ct_lru["done_marker"]:
            gates.append("FAIL:code_missing_DONE")

    # 2. C1 Prose
    if "prose" in res["pillars"]:
        pr = res["pillars"]["prose"]
        bp = (base or {}).get("pillars", {}).get("prose")
        deltas["prose_tps_pct"] = _pct(pr["decode_tps"], bp["decode_tps"]) if bp else None
        if bp:
            deltas["prose_parity"] = "EXACT" if pr["stream_sha256"] == bp["stream_sha256"] else "DIFF"
        elif pr["finish_reason"] == "stop":
            deltas["prose_parity"] = (
                "EXACT" if pr["stream_sha256"] == V2_PROD_REF_PROSE_FULL_SHA else "DIFF"
            )
        else:
            deltas["prose_parity"] = "NO_BASE"
        if not pr["done_marker"]:
            gates.append("FAIL:prose_missing_DONE")

    # 3. C32
    if "c32" in res["pillars"]:
        c32 = res["pillars"]["c32"]
        b32 = (base or {}).get("pillars", {}).get("c32")
        for k in ("C32_ident", "C32_uniq"):
            if b32 and k in b32:
                deltas[f"{k}_wall_pct"] = _pct(c32[k]["wall_tps"], b32[k]["wall_tps"])
                deltas[f"{k}_dec_pct"] = _pct(c32[k]["dec_tps"], b32[k]["dec_tps"])
            if c32[k]["min_ct"] < c32[k]["max_tokens"]:
                gates.append(f"WARN:{k}_short_ct={c32[k]['min_ct']}/{c32[k]['max_tokens']}")
        if c32["C32_ident"]["unique_shas"] != 1:
            gates.append(f"WARN:C32_ident_consensus={c32['C32_ident']['modal_consensus']}")

    # 4. Prefill
    if "prefill" in res["pillars"]:
        pf = res["pillars"]["prefill"]
        bpf = (base or {}).get("pillars", {}).get("prefill")
        for depth, row in pf.items():
            if depth == "wall_s":
                continue
            if bpf and depth in bpf:
                deltas[f"pf_{depth}_tps_pct"] = _pct(row["eff_prefill_tps"], bpf[depth]["eff_prefill_tps"])
                deltas[f"pf_{depth}_parity"] = (
                    "EXACT" if row["output_sha256"] == bpf[depth]["output_sha256"] else "DIFF"
                )

    # 5. Fidelity (uses --baseline if supplied, else embedded v2-prod reference)
    if "fidelity" in res["pillars"]:
        fid = res["pillars"]["fidelity"]
        bfid = (base or {}).get("pillars", {}).get("fidelity")
        if bfid:
            ref_short = bfid["short"]["mean_nll"]
            ref_long = bfid["long_32k"]["mean_nll"]
            ref_overall = bfid["overall"]["mean_nll"]
            ref_chunks = {c["id"]: c["mean_nll"] for c in bfid["chunks"]}
            ref_src = "baseline"
        else:
            ref_short = V2_PROD_REF_FIDELITY["short_mean_nll"]
            ref_long = V2_PROD_REF_FIDELITY["long_32k_mean_nll"]
            ref_overall = V2_PROD_REF_FIDELITY["overall_mean_nll"]
            ref_chunks = {k: v["mean_nll"] for k, v in V2_PROD_REF_FIDELITY["chunks"].items()}
            ref_src = "v2_prod_ref"

        dnll_short = round(fid["short"]["mean_nll"] - ref_short, 6)
        dnll_long = round(fid["long_32k"]["mean_nll"] - ref_long, 6)
        dnll_overall = round(fid["overall"]["mean_nll"] - ref_overall, 6)
        chunk_deltas = {
            c["id"]: round(c["mean_nll"] - ref_chunks[c["id"]], 6)
            for c in fid["chunks"]
            if c["id"] in ref_chunks
        }
        max_abs_chunk = max((abs(v) for v in chunk_deltas.values()), default=0.0)
        deltas["fidelity_ref"] = ref_src
        deltas["dnll_short"] = dnll_short
        deltas["dnll_long_32k"] = dnll_long
        deltas["dnll_overall"] = dnll_overall
        deltas["max_abs_chunk_dnll"] = round(max_abs_chunk, 6)
        deltas["chunk_dnll"] = chunk_deltas

        if fid["overall"]["non_finite"] > 0:
            gates.append(f"FAIL:non_finite={fid['overall']['non_finite']}")
        if abs(dnll_overall) > max_abs_dnll:
            gates.append(f"FAIL:dnll_overall={dnll_overall:+.6f}")
        if abs(dnll_long) > max_abs_dnll:
            gates.append(f"FAIL:dnll_32k={dnll_long:+.6f}")

    verdict = "FAIL" if any(g.startswith("FAIL:") for g in gates) else (
        "WARN" if any(g.startswith("WARN:") for g in gates) else "PASS"
    )
    return {"verdict": verdict, "gates": gates, "deltas": deltas}


def print_scorecard(res: dict[str, Any]) -> None:
    d = res["comparison"]["deltas"]
    p = res["pillars"]
    print("=" * 84)
    print(
        f"MICROTEST [{res['tag']}]  total_wall={res['total_wall_s']:.2f}s  "
        f"verdict={res['comparison']['verdict']}  gates={res['comparison']['gates'] or ['OK']}"
    )
    print("-" * 84)
    if "code" in p:
        t = p["code"]["think_rigmark1"]
        l = p["code"]["nothink_lru"]
        tp = f" ({d['code_think_tps_pct']:+.2f}%)" if d.get("code_think_tps_pct") is not None else ""
        lp = f" ({d['code_lru_tps_pct']:+.2f}%)" if d.get("code_lru_tps_pct") is not None else ""
        print(
            f"1a. C1 Code Think   : {t['decode_tps']:6.2f} tok/s{tp:10s} "
            f"ct={t['completion_tokens']:4d} ttft={t['ttft_s']:.3f}s "
            f"sha={t['stream_sha256'][:12]} [{d.get('code_think_parity')}]"
        )
        print(
            f"1b. C1 Code LRU     : {l['decode_tps']:6.2f} tok/s{lp:10s} "
            f"ct={l['completion_tokens']:4d} ttft={l['ttft_s']:.3f}s "
            f"sha={l['lru_sha16']} [{d.get('code_lru_parity')}]"
        )
    if "prose" in p:
        pr = p["prose"]
        pp = f" ({d['prose_tps_pct']:+.2f}%)" if d.get("prose_tps_pct") is not None else ""
        print(
            f"2.  C1 Prose        : {pr['decode_tps']:6.2f} tok/s{pp:10s} "
            f"ct={pr['completion_tokens']:4d} ttfv={pr['ttfv_s'] or 0:.2f}s "
            f"sha={pr['stream_sha256'][:12]} [{d.get('prose_parity')}]"
        )
    if "c32" in p:
        for k in ("C32_ident", "C32_uniq"):
            r = p["c32"][k]
            wp = f" ({d[k + '_wall_pct']:+.2f}%)" if (k + "_wall_pct") in d else ""
            dp = f" ({d[k + '_dec_pct']:+.2f}%)" if (k + "_dec_pct") in d else ""
            print(
                f"3.  {k:15s} : wall={r['wall_tps']:7.1f}{wp:10s} "
                f"dec={r['dec_tps']:7.1f}{dp:10s} ({r['per_str_tps']:5.1f}/str) "
                f"cons={r['modal_consensus']} {r['wall_s']:.2f}s"
            )
    if "prefill" in p:
        for depth, r in p["prefill"].items():
            if depth == "wall_s":
                continue
            pp = f" ({d['pf_' + depth + '_tps_pct']:+.2f}%)" if ("pf_" + depth + "_tps_pct") in d else ""
            par = d.get("pf_" + depth + "_parity", "NO_BASE")
            print(
                f"4.  Cold PF {int(depth)//1024:3d}K    : {r['eff_prefill_tps']:8.1f} tok/s{pp:10s} "
                f"ttft={r['ttft_s']:.3f}s cached={r['cached_prompt_tokens']} "
                f"sha={r['output_sha256'][:12]} [{par}]"
            )
    if "fidelity" in p:
        f = p["fidelity"]
        print(
            f"5.  Fidelity ({d['fidelity_ref']}): "
            f"overall={f['overall']['mean_nll']:.6f} ({d['dnll_overall']:+.6f})  "
            f"32K={f['long_32k']['mean_nll']:.6f} ({d['dnll_long_32k']:+.6f})  "
            f"short4={f['short']['mean_nll']:.6f} ({d['dnll_short']:+.6f})  "
            f"max|d|={d['max_abs_chunk_dnll']:.6f} nf={f['overall']['non_finite']} "
            f"{f['wall_s']:.2f}s"
        )
    print("=" * 84)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="run", help="label for this flag configuration")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--key-file", type=pathlib.Path, default=DEFAULT_KEY_FILE)
    ap.add_argument("--prompts", type=pathlib.Path, default=DEFAULT_PROMPTS_FILE)
    ap.add_argument("--corpus", type=pathlib.Path, default=DEFAULT_CORPUS_FILE)
    ap.add_argument("--effort", choices=("low", "medium", "xhigh", "default"), default="low")
    ap.add_argument(
        "--pillars",
        default="code,prose,c32,prefill,fidelity",
        help="comma-separated subset of: code,prose,c32,prefill,fidelity",
    )
    ap.add_argument("--code-think-tokens", type=int, default=1024)
    ap.add_argument("--code-nothink-tokens", type=int, default=512)
    ap.add_argument("--prose-tokens", type=int, default=1024, help="1024 (~8.5s) or 8192 (full ~11.6s)")
    ap.add_argument("--c32-n", type=int, default=32)
    ap.add_argument("--c32-tokens", type=int, default=256)
    ap.add_argument("--prefill-depths", default="65536,131072")
    ap.add_argument("--fidelity-cache-salt", action="store_true")
    ap.add_argument("--max-abs-dnll", type=float, default=0.005)
    ap.add_argument(
        "--fail-fast-min-ratio",
        type=float,
        default=0.0,
        help="if >0 and --baseline is set, abort immediately after Pillar 1/2 if C1 Code or Prose < ratio * baseline",
    )
    ap.add_argument("--no-idle-check", action="store_true")
    ap.add_argument("--baseline", type=pathlib.Path, help="baseline JSON to diff against")
    ap.add_argument("--save-baseline", type=pathlib.Path, help="write result as baseline JSON")
    ap.add_argument("--out", type=pathlib.Path, help="write full JSON result")
    ap.add_argument("--jsonl", type=pathlib.Path, help="append compact summary line to JSONL sweep log")
    args = ap.parse_args()

    wanted = [x.strip() for x in args.pillars.split(",") if x.strip()]
    depths = [int(x.strip()) for x in args.prefill_depths.split(",") if x.strip()]
    key = load_api_key(args.key_file)
    client = Client(args.base_url, key)
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    base = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None

    t_all = time.monotonic()
    pf_info = preflight(client, args.model, require_idle=not args.no_idle_check)

    pillars: dict[str, Any] = {}
    aborted_reason: str | None = None
    ff_ratio = args.fail_fast_min_ratio if (args.fail_fast_min_ratio > 0.0 and base) else 0.0

    if "code" in wanted:
        pillars["code"] = run_pillar_code(
            client, args.model, prompts,
            args.code_think_tokens, args.code_nothink_tokens, args.effort,
        )
        if ff_ratio > 0.0 and "code" in base.get("pillars", {}):
            b_th = base["pillars"]["code"]["think_rigmark1"]["decode_tps"]
            c_th = pillars["code"]["think_rigmark1"]["decode_tps"]
            b_lr = base["pillars"]["code"]["nothink_lru"]["decode_tps"]
            c_lr = pillars["code"]["nothink_lru"]["decode_tps"]
            if c_th < b_th * ff_ratio:
                aborted_reason = f"FAIL_FAST_SPEED:code_think={c_th:.2f}<{b_th*ff_ratio:.2f} (base={b_th:.2f})"
            elif c_lr < b_lr * ff_ratio:
                aborted_reason = f"FAIL_FAST_SPEED:code_lru={c_lr:.2f}<{b_lr*ff_ratio:.2f} (base={b_lr:.2f})"
    if not aborted_reason and "prose" in wanted:
        pillars["prose"] = run_pillar_prose(
            client, args.model, prompts, args.prose_tokens, args.effort,
        )
        if ff_ratio > 0.0 and "prose" in base.get("pillars", {}):
            b_pr = base["pillars"]["prose"]["decode_tps"]
            c_pr = pillars["prose"]["decode_tps"]
            if c_pr < b_pr * ff_ratio:
                aborted_reason = f"FAIL_FAST_SPEED:prose={c_pr:.2f}<{b_pr*ff_ratio:.2f} (base={b_pr:.2f})"
    if not aborted_reason and "c32" in wanted:
        pillars["c32"] = run_pillar_c32(client, args.model, args.c32_n, args.c32_tokens)
    if not aborted_reason and "prefill" in wanted:
        pillars["prefill"] = run_pillar_prefill(client, args.model, prompts, depths)
    if not aborted_reason and "fidelity" in wanted:
        pillars["fidelity"] = run_pillar_fidelity(
            client, args.model, args.corpus, FIDELITY_SHORT_IDS, args.fidelity_cache_salt,
        )

    result: dict[str, Any] = {
        "schema": "microtest_5pillar_v1",
        "tag": args.tag,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": client.base_url,
        "model": args.model,
        "settings": {
            "effort": args.effort,
            "code_think_tokens": args.code_think_tokens,
            "code_nothink_tokens": args.code_nothink_tokens,
            "prose_tokens": args.prose_tokens,
            "c32_n": args.c32_n,
            "c32_tokens": args.c32_tokens,
            "prefill_depths": depths,
            "fidelity_short_ids": list(FIDELITY_SHORT_IDS),
            "fidelity_long_id": FIDELITY_LONG_ID,
            "fail_fast_min_ratio": ff_ratio,
        },
        "preflight": pf_info,
        "pillars": pillars,
        "total_wall_s": round(time.monotonic() - t_all, 3),
    }
    result["comparison"] = compare_with_baseline(result, base, args.max_abs_dnll)
    if aborted_reason:
        result["comparison"]["gates"].append(f"FAIL:{aborted_reason}")
        result["comparison"]["verdict"] = "FAIL"

    print_scorecard(result)

    if args.save_baseline:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.jsonl:
        args.jsonl.parent.mkdir(parents=True, exist_ok=True)
        flat = {
            "tag": result["tag"],
            "ts": result["timestamp_utc"],
            "wall_s": result["total_wall_s"],
            "verdict": result["comparison"]["verdict"],
            "gates": result["comparison"]["gates"],
            "code_think_tps": pillars.get("code", {}).get("think_rigmark1", {}).get("decode_tps"),
            "code_lru_tps": pillars.get("code", {}).get("nothink_lru", {}).get("decode_tps"),
            "prose_tps": pillars.get("prose", {}).get("decode_tps"),
            "c32_ident_wall": pillars.get("c32", {}).get("C32_ident", {}).get("wall_tps"),
            "c32_uniq_wall": pillars.get("c32", {}).get("C32_uniq", {}).get("wall_tps"),
            "pf_64k_tps": pillars.get("prefill", {}).get("65536", {}).get("eff_prefill_tps"),
            "pf_128k_tps": pillars.get("prefill", {}).get("131072", {}).get("eff_prefill_tps"),
            "fid_overall_nll": pillars.get("fidelity", {}).get("overall", {}).get("mean_nll"),
            "fid_32k_nll": pillars.get("fidelity", {}).get("long_32k", {}).get("mean_nll"),
            "deltas": result["comparison"]["deltas"],
        }
        with args.jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(flat) + "\n")

    return 0 if result["comparison"]["verdict"] != "FAIL" else 2


if __name__ == "__main__":
    sys.exit(main())
