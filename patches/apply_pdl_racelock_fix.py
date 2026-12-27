#!/usr/bin/env python3
"""Pure 2-file Quality-Lock Patcher for exp-rd-mega36b-fix -> exp-rd-mega36b-racelock.

Touches ONLY model/sample.cu and dspark/dspark.cu (ZERO changes to prefill, MoE, or attention!):
  1. model/sample.cu:
     - Eliminate GPU PDL data race on shared samp_ctr across k_sample ->
       k_sample_maximal_phase2 -> k_sample_tree_phase2 (cures T>0 long solo corruption).
     - Guard o.rows / ss->count / ss->bonus with if (!defer_solo_mv) in k_sample.
     - Remove unsafe i_star residual-scan skip under top_p < 1.0 in k_sample_tree_phase2.
  2. dspark/dspark.cu:
     - Fix in-place warp top-3 shuffle mutation in tree_top3_scan_kernel.
"""

from __future__ import annotations

import pathlib
import sys


def patch_file(path: pathlib.Path, edits: list[tuple[str, str, str]]) -> None:
    src = path.read_text(encoding="utf-8")
    changed = False
    for name, old, new in edits:
        if new in src:
            print(f"  [OK/ALREADY] {path.name}: {name}")
            continue
        cnt = src.count(old)
        if cnt != 1:
            raise RuntimeError(f"Anchor mismatch in {path} for '{name}': count={cnt}")
        src = src.replace(old, new, 1)
        changed = True
        print(f"  [PATCHED]    {path.name}: {name}")
    if changed:
        path.write_text(src, encoding="utf-8")


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <engine_dir>")
        return 1
    root = pathlib.Path(sys.argv[1])

    patch_file(
        root / "model/sample.cu",
        [
            (
                "tree_phase2_remove_istar_skip",
                """        if (b - 1 >= i_star) {
          rc = scan_residual_row(b, b, b, g_at, mk_res_base((uint32_t)(100 + b)), 0, 0.f, 0.f, 0.f, 0.f);
        }""",
                """        // RACELOCK: always scan residual row so top_p<1.0 zr==0 edge case never reads skipped INT_MAX
        (void)i_star;
        rc = scan_residual_row(b, b, b, g_at, mk_res_base((uint32_t)(100 + b)), 0, 0.f, 0.f, 0.f, 0.f);""",
            ),
            (
                "tree_phase2_pdl_inside_last_cta",
                """    mctx.q_valid[0] = 0;
    __threadfence();
  }
  __syncthreads();
  pdl_launch_dependents();
}""",
                """    mctx.q_valid[0] = 0;
    __threadfence();
    pdl_launch_dependents();  // RACELOCK: release dependents only after last-CTA writes & counter=0
  }
}""",
            ),
            (
                "maximal_phase2_remove_early_pdl",
                """  }  // end if (any_need_res)
  if constexpr (Fast) pdl_launch_dependents();
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {""",
                """  }  // end if (any_need_res)
  // RACELOCK: defer pdl_launch_dependents() until after last-CTA finalizer & counter=0
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {""",
            ),
            (
                "maximal_phase2_pdl_inside_last_cta",
                """        if (mv_sess_active(*in, en, mctx, max_mode)) finalize_session(en, r0, nk);
        r0 += nk;
      }
    }
  }
}""",
                """        if (mv_sess_active(*in, en, mctx, max_mode)) finalize_session(en, r0, nk);
        r0 += nk;
      }
    }
    if constexpr (Fast) {
      __threadfence();
      pdl_launch_dependents();  // RACELOCK: race-free dependent release
    }
  }
}""",
            ),
            (
                "k_sample_remove_early_pdl",
                """  const bool defer_pdl_tree =
      (tree != nullptr && tree->active != 0 && ss != nullptr && in->spec == kSpecVerify && in->sbatch == 0 &&
       !(in->samp[0].temperature > 0.f));
  if (mv2_fast && !defer_pdl_tree) pdl_launch_dependents();
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {""",
                """  // RACELOCK: never fire pdl_launch_dependents() before atomicAdd(counter) & *counter=0
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {""",
            ),
            (
                "k_sample_pdl_on_spec_off_return",
                """      o.pos0 = in->pos[0];  // WAVE37_0_SAMPLE_POS0_SYNC: never leave stale pos0 in SampleOut ring
      __threadfence_system();
      st_release_sys_u32(&o.seq, in->step + 1);
      return;""",
                """      o.pos0 = in->pos[0];  // WAVE37_0_SAMPLE_POS0_SYNC: never leave stale pos0 in SampleOut ring
      __threadfence_system();
      st_release_sys_u32(&o.seq, in->step + 1);
      if (mv2_fast) pdl_launch_dependents();
      return;""",
            ),
            (
                "k_sample_pdl_on_sbatch_return",
                """      o.rows = R;
      o.pos0 = in->pos[0];
      o.step_rows = R;
      return;""",
                """      o.rows = R;
      o.pos0 = in->pos[0];
      o.step_rows = R;
      __threadfence();
      if (mv2_fast) pdl_launch_dependents();
      return;""",
            ),
            (
                "k_sample_guard_defer_solo_mv_and_pdl",
                """    o.rows = n + 1;
    o.pos0 = in->pos[0];
    o.step_rows = R;
    ss->count = n + 1;
    ss->pos0 = in->pos[0];
    ss->bonus = in->force >= 0 ? in->force : vfb[n];
    if (greedy_tree) __threadfence();
    if (mv2_fast && defer_pdl_tree) pdl_launch_dependents();
  }""",
                """    o.pos0 = in->pos[0];
    o.step_rows = R;
    ss->pos0 = in->pos[0];
    if (!defer_solo_mv) {
      o.rows = n + 1;
      ss->count = n + 1;
      ss->bonus = in->force >= 0 ? in->force : vfb[n];
    }
    __threadfence();
    if (mv2_fast) pdl_launch_dependents();  // RACELOCK: release dependents after last-CTA writes
  }""",
            ),
        ],
    )

    patch_file(
        root / "dspark/dspark.cu",
        [
            (
                "tree_top3_warp_reduce_snapshot",
                """  // Warp reduce top-3
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const float osc = __shfl_xor_sync(0xffffffffu, tsc[k], o);
      const int32_t oid = __shfl_xor_sync(0xffffffffu, tid3[k], o);
      const float oraw = __shfl_xor_sync(0xffffffffu, traw[k], o);
      if (oid != tid3[0] && oid != tid3[1] && oid != tid3[2]) ins3(osc, oid, oraw);
    }
  }""",
                """  // Warp reduce top-3 (RACELOCK: snapshot all 3 peer entries before mutating local arrays)
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float osc[3], oraw[3];
    int32_t oid[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      osc[k]  = __shfl_xor_sync(0xffffffffu, tsc[k], o);
      oid[k]  = __shfl_xor_sync(0xffffffffu, tid3[k], o);
      oraw[k] = __shfl_xor_sync(0xffffffffu, traw[k], o);
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      if (oid[k] != tid3[0] && oid[k] != tid3[1] && oid[k] != tid3[2]) ins3(osc[k], oid[k], oraw[k]);
    }
  }""",
            ),
        ],
    )

    print("PURE 2-FILE RACELOCK PATCH APPLIED CLEANLY.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
