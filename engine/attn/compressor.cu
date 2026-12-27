// The compressor of the kv-source layers: projections, pooling, norm, and the two things each
// completed entry produces (an index key for the indexer and an fp4 KV entry for attention).
#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "attn/compressor.cuh"
#include "common/check.h"

namespace attn {
namespace {

// One 128-thread CTA per row (compressor.cuh emit_row), into the row's session's state.
__global__ void __launch_bounds__(128) emit_kernel(const float* kv, const float* score, const int* pos, int rows,
                                                   CompressorWeights w, CompressorCarry carry, const float2* table,
                                                   Compressed ckv, IndexKeys ik, uint16_t* dbg_latent, int dbg_base,
                                                   const int* nrows, int row_base) {
  const int r = blockIdx.x;
  if (nrows && r >= *nrows - row_base) return;  // wide64: a pad row
  emit_row(r, r > 0 && same_session(carry.slot, r - 1, r), kv, score, pos, w, carry_at(carry, r), table, ckv_at(ckv, r),
           ik_at(ik, r), dbg_latent, dbg_base);
}

// keep the last (up to) 16 rows' ratio-2 projections, by position
__global__ void carry_kernel(const float* kv, const float* score, const int* pos, int rows, CompressorCarry carry,
                             const int* nrows, int row_base) {
  if (nrows) rows = min(rows, *nrows - row_base);  // wide64: the real rows only (the last 16 of them)
  int r = rows - 1 - blockIdx.x;
  if (r < 0) return;
  carry_row(r, kv, score, pos, carry_at(carry, r));
}

}  // namespace

void compressor_project(const uint16_t* x, const CompressorWeights& w, float* kv, float* score, int rows,
                        cudaStream_t s) {
  gemv_bf16(x, rows, kDim, w.wkv, w.wgate, kHead, w.ratio > 1 ? 2 * kHead : kHead, kv, score, w.ratio == 1, s);
}

void compressor_emit(const float* kv, const float* score, const int* pos, int rows, const CompressorWeights& w,
                     CompressorCarry carry, const float2* table, Compressed ckv, IndexKeys ik,
                     uint16_t* debug_latent, int debug_base, cudaStream_t s, const int* nrows, int row_base) {
  // the carry keeps a call's last 16 rows, so with session slots every row (no two rows of a session on one slot)
  if (carry.slot && rows > 16) die("compressor_emit: %d rows with session slots", rows);
  check_slots(carry, "compressor_emit");
  check_slots(ckv, "compressor_emit");
  check_slots(ik, "compressor_emit");
  emit_kernel<<<rows, 128, 0, s>>>(kv, score, pos, rows, w, carry, table, ckv, ik, debug_latent, debug_base, nrows,
                                   row_base);
  CUDA_CHECK(cudaGetLastError());
  if (w.ratio > 1) {
    carry_kernel<<<rows < 16 ? rows : 16, 128, 0, s>>>(kv, score, pos, rows, carry, nrows, row_base);
    CUDA_CHECK(cudaGetLastError());
  }
}

namespace {

__global__ void __launch_bounds__(128)
emit_tree_kernel(const float* kv, const float* score, const int* pos, int rows, CompressorWeights w,
                 CompressorCarry carry, const float2* table, Compressed ckv, IndexKeys ik,
                 const TreeDevMeta* tree, const int* nrows, int row_base) {
  const int r = blockIdx.x;
  if (nrows && r >= *nrows - row_base) return;
  if (tree && tree->active) {
    const int pr = (r < 8) ? tree->parent[r] : -1;
    const int out_j = (tree->pos0 / w.ratio) + r;
    emit_row(r, false, kv, score, pos, w, carry_at(carry, r), table, ckv_at(ckv, r), ik_at(ik, r), nullptr, 0,
             pr, out_j);
  } else {
    emit_row(r, r > 0 && same_session(carry.slot, r - 1, r), kv, score, pos, w, carry_at(carry, r), table,
             ckv_at(ckv, r), ik_at(ik, r), nullptr, 0);
  }
}

__global__ void __launch_bounds__(128)
carry_tree_kernel(const float* kv, const float* score, const int* pos, int rows, CompressorCarry carry,
                  const TreeDevMeta* tree, float* save_ckv, float* save_csc, const int* nrows, int row_base) {
  if (nrows) rows = min(rows, *nrows - row_base);
  if (tree && tree->active) {
    // Save per-row projections into L2-hot scratch buffer; canonical carry is committed post-verify for win_path only.
    const int r = blockIdx.x;
    if (r >= rows || r >= 8 || !save_ckv || !save_csc) return;
    for (int c = threadIdx.x; c < kHead; c += blockDim.x) {
      save_ckv[(size_t)r * kHead + c] = kv[(size_t)r * kHead + c];
      save_csc[(size_t)r * kHead + c] = score[(size_t)r * kHead + c];
    }
    return;
  }
  const int r = rows - 1 - blockIdx.x;
  if (r < 0) return;
  carry_row(r, kv, score, pos, carry_at(carry, r));
}

// Post-verify in-place commit of winning path [0..win_tau] across all 40 window layers + 4 kv-source layers + 3 carries.
// Topological ordering guarantees win_path[k] >= k and (pos0 + k)/ratio <= (pos0/ratio) + win_path[k] for all k,
// so ascending k copy NEVER overwrites an unread source entry!
__global__ void __launch_bounds__(128)
tree_commit_kv_kernel(TreeCommitArgs a, const TreeDevMeta* tree) {
  if (!tree || !tree->active) return;
  const int pos0 = tree->pos0;
  const int tau = tree->win_tau;
  const int t = threadIdx.x;
  const int b = blockIdx.x;
  if (b < a.n_layers) {
    // Window KV ring: copy (pos0 + win_path[k]) -> (pos0 + k) for k = 1..tau (k = 0 is root, already at pos0).
    const Window w = win_at(a.win[b], 0);
    for (int k = 1; k <= tau; ++k) {
      const int src_r = tree->win_path[k];
      if (src_r == k) continue;
      const int src_slot = (pos0 + src_r - w.base) & w.mask;
      const int dst_slot = (pos0 + k - w.base) & w.mask;
      // 512 bytes kv = 32 x uint4; 16 bytes sc = 1 x uint4
      if (t < 32) {
        reinterpret_cast<uint4*>(w.kv + (size_t)dst_slot * kHead)[t] =
            reinterpret_cast<const uint4*>(w.kv + (size_t)src_slot * kHead)[t];
      }
      if (t == 32) {
        *reinterpret_cast<uint4*>(w.sc + (size_t)dst_slot * 16) =
            *reinterpret_cast<const uint4*>(w.sc + (size_t)src_slot * 16);
      }
      __syncthreads();
    }
    return;
  }
  const int s = b - a.n_layers;
  if (s >= a.n_kv_slots) return;
  const int ratio = a.kv_ratio[s];
  const int j_base = pos0 / ratio;
  const Compressed ckv = ckv_at(a.ckv[s], 0);
  const IndexKeys ik = ik_at(a.ik[s], 0);
  const CompressorCarry carry = carry_at(a.carry[s], 0);
  for (int k = 0; k <= tau; ++k) {
    const int p = pos0 + k;
    const int src_r = tree->win_path[k];
    if ((p + 1) % ratio == 0) {
      const int dst_j = p / ratio;
      const int src_j = j_base + src_r;
      if (dst_j != src_j) {
        // ckv.kv: 256B (16 uint4), ckv.sc: 32B (2 uint4), ik.k: 64B (4 uint4), ik.sc: 4B (1 uint32)
        if (t < 16) {
          reinterpret_cast<uint4*>(ckv.kv + (size_t)dst_j * (kHead / 2))[t] =
              reinterpret_cast<const uint4*>(ckv.kv + (size_t)src_j * (kHead / 2))[t];
        } else if (t < 18) {
          const int u = t - 16;
          reinterpret_cast<uint4*>(ckv.sc + (size_t)dst_j * 32)[u] =
              reinterpret_cast<const uint4*>(ckv.sc + (size_t)src_j * 32)[u];
        } else if (t < 22) {
          const int u = t - 18;
          reinterpret_cast<uint4*>(ik.k + (size_t)dst_j * (kIdxDim / 2))[u] =
              reinterpret_cast<const uint4*>(ik.k + (size_t)src_j * (kIdxDim / 2))[u];
        } else if (t == 22) {
          *reinterpret_cast<uint32_t*>(ik.sc + (size_t)dst_j * 4) =
              *reinterpret_cast<const uint32_t*>(ik.sc + (size_t)src_j * 4);
        }
        __syncthreads();
      }
    }
    if (ratio > 1 && a.save_ckv[s] && a.save_csc[s]) {
      const int cslot = p & 15;
      for (int c = t; c < kHead; c += blockDim.x) {
        carry.kv[(size_t)cslot * kHead + c] = a.save_ckv[s][(size_t)src_r * kHead + c];
        carry.score[(size_t)cslot * kHead + c] = a.save_csc[s][(size_t)src_r * kHead + c];
      }
      __syncthreads();
    }
  }
}

}  // namespace

void compressor_emit_tree(const float* kv, const float* score, const int* pos, int rows, const CompressorWeights& w,
                          CompressorCarry carry, const float2* table, Compressed ckv, IndexKeys ik,
                          const TreeDevMeta* tree, float* save_ckv, float* save_csc, cudaStream_t s,
                          const int* nrows, int row_base) {
  if (carry.slot && rows > 16) die("compressor_emit_tree: %d rows with session slots", rows);
  check_slots(carry, "compressor_emit_tree");
  check_slots(ckv, "compressor_emit_tree");
  check_slots(ik, "compressor_emit_tree");
  emit_tree_kernel<<<rows, 128, 0, s>>>(kv, score, pos, rows, w, carry, table, ckv, ik, tree, nrows, row_base);
  CUDA_CHECK(cudaGetLastError());
  if (w.ratio > 1) {
    carry_tree_kernel<<<rows < 16 ? rows : 16, 128, 0, s>>>(kv, score, pos, rows, carry, tree, save_ckv, save_csc,
                                                            nrows, row_base);
    CUDA_CHECK(cudaGetLastError());
  }
}

void tree_commit_kv(const TreeCommitArgs& args, const TreeDevMeta* tree, cudaStream_t s) {
  if (!tree) return;
  const int grid = args.n_layers + args.n_kv_slots;
  if (grid <= 0) return;
  tree_commit_kv_kernel<<<grid, 128, 0, s>>>(args, tree);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace attn
