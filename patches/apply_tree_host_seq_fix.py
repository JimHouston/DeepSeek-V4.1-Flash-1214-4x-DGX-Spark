#!/usr/bin/env python3
"""
Wave 37.0 Critical Bugfix — Eliminate stale TreeHostOut ring aliasing that corrupts/truncates
Engram slot history in Model::Impl::wait() and Model::Impl::engram_late() (strictly 0-ULP,
zero runtime overhead).

Root cause:
  ops::tree_rt().out_h is a kOutSlots=4 ring indexed by `step % ops::kOutSlots`, written ONLY
  by solo spec k_spec_next (model/spec.cu) and never cleared by non-solo-spec steps
  (prefill_batch, prefill, launch, launch_batch, launch_spec_batch, launch_sample_hidden).
  Additionally, k_sample (spec == kSpecOff) and k_stamp_nohead never write o.pos0, leaving
  out_h[n % 4].pos0 stale from an earlier spec step.

  Once any solo tree-verify step sets tree_rt().out_h[m].was_tree = 1, any subsequent
  non-solo-spec step n with n % 4 == m enters Model::Impl::wait(n) (model/model.cu) and
  executes:
      if (th.was_tree && o.pos0 >= 0 && o.rows >= 1 && o.pos0 + 1 <= (int)hist.size()) {
        hist.resize(o.pos0 + 1);
        for (int j = 0; j < o.rows - 1; ++j) hist.push_back(o.row[j].token);
      }
  truncating cur_slot's Engram history to (stale o.pos0 + o.rows) and crashing the next
  engram_rows() with: "model: slot <unit>'s history ends at <len>, a row at <pos>" (rc 134).
  Model::Impl::engram_late() also reads tree_rt().out_h[last_n % kOutSlots] without checking
  whether last_n actually executed k_spec_next.

Fix (4 surgical edits, strictly 0-ULP, zero GPU/CPU overhead):
1. model/ops.h:
   - Add `uint32_t seq;` (= step + 1 stamped by k_spec_next) and `int32_t unit;` (= in->slot[0])
     to `struct TreeHostOut`.
2. model/spec.cu:
   - In `k_spec_next`, stamp `th.seq = in->step + 1;` and `th.unit = in->slot[0];` before
     `__threadfence_system(); st_release_sys_u32(&o.seq, in->step + 1);`.
3. model/model.cu:
   - In `Model::Impl::wait(n)`: guard tree hist sync with `first_wait` (`n >= n_done`),
     `th.seq == want`, and update `hist_of(th.unit)` instead of blind `hist`.
   - In `Model::Impl::engram_late(...)`: guard tree ancestor hashing with
     `th.seq == (uint32_t)last_n + 1 && th.unit == cur_unit`.
4. model/sample.cu:
   - Defense-in-depth: write `o.pos0 = in->pos[0];` in non-spec `k_sample` and `k_stamp_nohead`
     so `SampleOut::pos0` is never stale either.

Usage:
  python3 apply_w37_0_fix_batch_hist.py --check --root <engine_dir>
  python3 apply_w37_0_fix_batch_hist.py --apply --root <engine_dir>
  python3 apply_w37_0_fix_batch_hist.py <engine_dir> [--check | --apply]

2-pass idempotent.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, List, Tuple

MARK_OPS_H = "WAVE37_0_TREE_HOST_OUT_SEQ"
MARK_SPEC_CU = "WAVE37_0_TREE_HOST_OUT_SEQ"
MARK_MODEL_CU = "WAVE37_0_TREE_HOST_OUT_SEQ"
MARK_SAMPLE_CU = "WAVE37_0_SAMPLE_POS0_SYNC"


def replace_exact(src: str, target: str, replacement: str, label: str, expected_count: int = 1) -> str:
    cnt = src.count(target)
    if cnt != expected_count:
        raise RuntimeError(f"{label}: expected {expected_count} occurrence(s) of anchor, found {cnt}")
    return src.replace(target, replacement, expected_count)


def transform_ops_h(src: str) -> str:
    old = """struct TreeHostOut {
  int32_t was_tree;        // 1 iff step n itself executed as a tree (sync hist in wait())
  int32_t next_active;     // 1 iff step n + 1 will execute as a tree (engram_late ancestor hashing)
  int32_t next_pos0;
  int32_t next_rows;
  int32_t next_parent[8];
  int32_t next_pos[8];
  int32_t next_tok[8];
};"""
    new = """// WAVE37_0_TREE_HOST_OUT_SEQ: tag each TreeHostOut ring slot with step seq and unit
struct TreeHostOut {
  uint32_t seq;            // in->step + 1 stamped by k_spec_next (0 = invalid / non-solo-spec step)
  int32_t unit;            // in->slot[0] (Engram history unit of this solo spec step)
  int32_t was_tree;        // 1 iff step n itself executed as a tree (sync hist in wait())
  int32_t next_active;     // 1 iff step n + 1 will execute as a tree (engram_late ancestor hashing)
  int32_t next_pos0;
  int32_t next_rows;
  int32_t next_parent[8];
  int32_t next_pos[8];
  int32_t next_tok[8];
};"""
    return replace_exact(src, old, new, "model/ops.h:TreeHostOut")


def transform_spec_cu(src: str) -> str:
    old = """  if (tree_out_h) {
    ops::TreeHostOut& th = tree_out_h[in->step % ops::kOutSlots];
    th.was_tree = (tree_cur && tree_cur->active) ? 1 : 0;"""
    new = """  if (tree_out_h) {
    // WAVE37_0_TREE_HOST_OUT_SEQ: stamp seq & unit before release store of o.seq
    ops::TreeHostOut& th = tree_out_h[in->step % ops::kOutSlots];
    th.seq = in->step + 1;
    th.unit = in->slot[0];
    th.was_tree = (tree_cur && tree_cur->active) ? 1 : 0;"""
    return replace_exact(src, old, new, "model/spec.cu:k_spec_next")


def transform_model_cu(src: str) -> str:
    old_late = """  if (ops::tree_verify_enabled() && ops::tree_rt().out_h && R <= kMaxSessRows) {
    const ops::TreeHostOut& th = ops::tree_rt().out_h[last_n % ops::kOutSlots];
    if (th.next_active && th.next_pos0 == pos0 && th.next_rows == R) {"""
    new_late = """  if (ops::tree_verify_enabled() && ops::tree_rt().out_h && R <= kMaxSessRows) {
    const ops::TreeHostOut& th = ops::tree_rt().out_h[last_n % ops::kOutSlots];
    // WAVE37_0_TREE_HOST_OUT_SEQ: verify exact step seq & unit match before using tree metadata
    if (th.seq == (uint32_t)last_n + 1 && th.unit == cur_unit && th.next_active && th.next_pos0 == pos0 &&
        th.next_rows == R) {"""
    s = replace_exact(src, old_late, new_late, "model/model.cu:engram_late")

    old_wait = """  n_done = std::max(n_done, n + 1);
  last_n = n;
  if (ops::tree_verify_enabled() && ops::tree_rt().out_h) {
    const ops::TreeHostOut& th = ops::tree_rt().out_h[n % ops::kOutSlots];
    if (th.was_tree && o.pos0 >= 0 && o.rows >= 1 && o.pos0 + 1 <= (int)hist.size()) {
      hist.resize(o.pos0 + 1);
      for (int j = 0; j < o.rows - 1; ++j) hist.push_back(o.row[j].token);
    }
  }"""
    new_wait = """  const bool first_wait = n >= n_done;
  n_done = std::max(n_done, n + 1);
  last_n = n;
  if (first_wait && ops::tree_verify_enabled() && ops::tree_rt().out_h) {
    const ops::TreeHostOut& th = ops::tree_rt().out_h[n % ops::kOutSlots];
    if (th.seq == want && th.was_tree && th.unit >= 0 && th.unit < kMaxUnits && o.pos0 >= 0 && o.rows >= 1) {
      std::vector<int32_t>& h = hist_of(th.unit);
      if (o.pos0 + 1 <= (int)h.size()) {
        h.resize(o.pos0 + 1);
        for (int j = 0; j < o.rows - 1; ++j) h.push_back(o.row[j].token);
      }
    }
  }"""
    s = replace_exact(s, old_wait, new_wait, "model/model.cu:wait")
    return s


def transform_sample_cu(src: str) -> str:
    old_nonspec = """      o.rows = R;
      __threadfence_system();
      st_release_sys_u32(&o.seq, in->step + 1);
      return;"""
    new_nonspec = """      o.rows = R;
      o.pos0 = in->pos[0];  // WAVE37_0_SAMPLE_POS0_SYNC: never leave stale pos0 in SampleOut ring
      __threadfence_system();
      st_release_sys_u32(&o.seq, in->step + 1);
      return;"""
    s = replace_exact(src, old_nonspec, new_nonspec, "model/sample.cu:k_sample_nonspec")

    old_nohead = """  SampleOut& o = outs[in->step % kOutSlots];
  o.rows = in->rows;
  o.ctl = 0;"""
    new_nohead = """  SampleOut& o = outs[in->step % kOutSlots];
  o.rows = in->rows;
  o.pos0 = in->pos[0];
  o.ctl = 0;"""
    s = replace_exact(s, old_nohead, new_nohead, "model/sample.cu:k_stamp_nohead")
    return s


def process_file(
    path: Path,
    marker: str,
    transform: Callable[[str], str],
    apply: bool,
) -> Tuple[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing target file: {path}")
    cur = path.read_text()
    if marker in cur:
        return ("already_applied", str(path))
    nxt = transform(cur)
    if marker not in nxt:
        raise RuntimeError(f"Post-transform marker {marker} missing for {path}")
    if apply:
        path.write_text(nxt)
        return ("applied", str(path))
    return ("ready", str(path))


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Wave 37.0 Fix stale TreeHostOut ring aliasing in wait()/engram_late()"
    )
    ap.add_argument("pos_root", nargs="?", default=None, help="Engine root directory")
    ap.add_argument("--root", dest="opt_root", default=None, help="Engine root directory")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Dry-run check only (default)")
    mode.add_argument("--apply", action="store_true", help="Apply patch in-place")
    args = ap.parse_args(argv)

    root_str = args.opt_root or args.pos_root
    if not root_str:
        ap.error("Specify engine root directory via --root <dir> or positional <dir>")
    root = Path(root_str).resolve()
    if not root.is_dir():
        print(f"ERROR: engine root does not exist: {root}", file=sys.stderr)
        return 2

    apply = bool(args.apply)
    plan = [
        (root / "model/ops.h", MARK_OPS_H, transform_ops_h),
        (root / "model/spec.cu", MARK_SPEC_CU, transform_spec_cu),
        (root / "model/model.cu", MARK_MODEL_CU, transform_model_cu),
        (root / "model/sample.cu", MARK_SAMPLE_CU, transform_sample_cu),
    ]

    for path, marker, fn in plan:
        status, pstr = process_file(path, marker, fn, apply)
        print(f"[{status:15s}] {pstr}")

    print(f"OK ({'apply' if apply else 'check'}): {len(plan)} targets verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
