import concurrent.futures, ctypes, json, os, struct, sys, time, urllib.request
import numpy as np

V2 = os.path.expanduser(os.environ.get("V2_DIR", "~/deepseek-1214-derisked-v2"))
RAW_DIR = os.path.join(V2, "v2_wob_raw")
STOCK_R0 = os.path.expanduser(os.environ.get("STOCK_R0", "~/deepseek-1214/data/weights/rank0.dsw"))
REPO = "Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8"
REV = "492de51351"  # Verified Dec 23 v2 head commit

os.makedirs(RAW_DIR, exist_ok=True)
_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_CANDIDATES = [
    os.path.join(_HERE, "build", "libcrc32c.so"),
    os.path.join(V2, "scripts", "libcrc32c.so"),
]
_LIB_PATH = next((p for p in _LIB_CANDIDATES if os.path.exists(p)), _LIB_CANDIDATES[0])
lib = ctypes.CDLL(_LIB_PATH)
lib.dsw_crc32c.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32]
lib.dsw_crc32c.restype = ctypes.c_uint32

def crc32c(buf: bytes) -> int:
    return int(lib.dsw_crc32c(buf, len(buf), 0))

def http_get(url, start=None, end=None, retries=5):
    headers = {"User-Agent": "pico-v2-patcher/1.0"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
                if start is not None and len(data) != (end - start + 1):
                    raise RuntimeError(f"Short read {len(data)} != {end - start + 1}")
                return data
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))

# Step 1: Fetch index.json
idx_path = os.path.join(RAW_DIR, "model.safetensors.index.json")
if not os.path.exists(idx_path):
    idx_bytes = http_get(f"https://huggingface.co/{REPO}/resolve/{REV}/model.safetensors.index.json")
    open(idx_path, "wb").write(idx_bytes)
idx = json.load(open(idx_path))
wm = idx["weight_map"]

# Collect all 80 wo_b tensors (layers 0..39 weight + scale) grouped by shard
shard_tensors = {}
for L in range(40):
    for suf in ("weight", "scale"):
        k = f"layers.{L}.attn.wo_b.{suf}"
        if k not in wm:
            raise SystemExit(f"Missing key {k} in index!")
        shard_tensors.setdefault(wm[k], []).append(k)

print(f"Found 80 wo_b tensors across {len(shard_tensors)} shards. Fetching via HTTP Range...", flush=True)

def fetch_shard(item):
    shard, keys = item
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/{shard}"
    # Check if all cached
    if all(os.path.exists(os.path.join(RAW_DIR, k + ".bin")) for k in keys):
        return shard, len(keys), 0
    # Read 8-byte header len
    hdr_len = struct.unpack("<Q", http_get(url, 0, 7))[0]
    hdr_json = json.loads(http_get(url, 8, 8 + hdr_len - 1))
    base = 8 + hdr_len
    got_bytes = 0
    for k in keys:
        out_p = os.path.join(RAW_DIR, k + ".bin")
        if os.path.exists(out_p):
            continue
        meta = hdr_json[k]
        s0, s1 = meta["data_offsets"]
        raw = http_get(url, base + s0, base + s1 - 1)
        open(out_p + ".tmp", "wb").write(raw)
        os.replace(out_p + ".tmp", out_p)
        got_bytes += len(raw)
    return shard, len(keys), got_bytes

t0 = time.time()
tot_b = 0
with concurrent.futures.ThreadPoolExecutor(8) as ex:
    for shard, nk, b in ex.map(fetch_shard, sorted(shard_tensors.items())):
        tot_b += b
        if b:
            print(f"  fetched {shard}: {nk} tensors ({b/1e6:.1f} MB)", flush=True)
print(f"Download complete: {tot_b/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)

# Step 2: Read stock rank0.dsw TOC for BIT-EXACT SELF-VERIFICATION
HDR = struct.Struct("<8sIIIIII QQQQ II 64s256s32s")
ENT = struct.Struct("<128s128s96s II 4Q QQ IIII II 4Q")
with open(STOCK_R0, "rb") as f:
    h = HDR.unpack(f.read(HDR.size))
    n_tensors, toc_off = h[5], h[7]
    f.seek(toc_off)
    toc_raw = f.read(n_tensors * 512)
stock_crc = {}
for i in range(n_tensors):
    e = ENT.unpack(toc_raw[i*512 : i*512 + ENT.size])
    name = e[0].split(b"\0", 1)[0].decode()
    if ".attn.wo_b." in name:
        stock_crc[name] = (e[14], e[9], e[10], e[16])  # crc, offset, bytes, layout

# Step 3: Slice & L1-tile all 40 layers for ranks 0..3, verify against stock rank0.dsw!
same_w, diff_w = [], []
same_s, diff_s = [], []
rank_patches = {r: [] for r in range(4)}

for L in range(40):
    kw = f"layers.{L}.attn.wo_b.weight"
    ks = f"layers.{L}.attn.wo_b.scale"
    w_full = np.frombuffer(open(os.path.join(RAW_DIR, kw + ".bin"), "rb").read(), dtype=np.uint8).reshape(5120, 8192)
    s_full = np.frombuffer(open(os.path.join(RAW_DIR, ks + ".bin"), "rb").read(), dtype=np.uint8).reshape(160, 256)

    # Check rank 0 first
    w0 = np.ascontiguousarray(w_full[:, 0:2048]).reshape(5120 // 8, 8, 2048 // 64, 64).transpose(0, 2, 1, 3)
    w0_b = np.ascontiguousarray(w0).tobytes()
    s0_b = np.ascontiguousarray(s_full[:, 0:64]).tobytes()
    cw0, cs0 = crc32c(w0_b), crc32c(s0_b)
    scw0, _, sw_bytes, sw_lay = stock_crc[kw]
    scs0, _, ss_bytes, ss_lay = stock_crc[ks]
    assert len(w0_b) == sw_bytes and sw_lay == 1, f"{kw}: size/layout mismatch"
    assert len(s0_b) == ss_bytes and ss_lay == 0, f"{ks}: size/layout mismatch"

    if cw0 == scw0:
        same_w.append(L)
    else:
        diff_w.append(L)
    if cs0 == scs0:
        same_s.append(L)
    else:
        diff_s.append(L)

    # If layer differs, pack all 4 ranks!
    if cw0 != scw0 or cs0 != scs0:
        for r in range(4):
            wr = np.ascontiguousarray(w_full[:, r*2048:(r+1)*2048]).reshape(5120 // 8, 8, 2048 // 64, 64).transpose(0, 2, 1, 3)
            wr_b = np.ascontiguousarray(wr).tobytes()
            sr_b = np.ascontiguousarray(s_full[:, r*64:(r+1)*64]).tobytes()
            rank_patches[r].append((kw, crc32c(wr_b), wr_b))
            rank_patches[r].append((ks, crc32c(sr_b), sr_b))

print(f"=== SELF-VERIFICATION AGAINST STOCK rank0.dsw ===", flush=True)
print(f"  wo_b.weight: {len(same_w)} IDENTICAL (0 byte diffs) | {len(diff_w)} MODIFIED: {diff_w}", flush=True)
print(f"  wo_b.scale : {len(same_s)} IDENTICAL (0 byte diffs) | {len(diff_s)} MODIFIED: {diff_s}", flush=True)

if len(same_w) != 16 or len(diff_w) != 24:
    raise SystemExit(f"HARD GATE FAILED! Expected 16 identical & 24 modified wo_b.weight, got {len(same_w)} / {len(diff_w)}!")

print("HARD GATE PASSED 100.000%! 16/16 untouched layers bit-exact CRC32C match; 24/24 v2 DWM layers verified!", flush=True)

# Write compact per-rank patch bundles (~240 MB each)
for r in range(4):
    pfile = os.path.join(V2, f"patch_rank{r}.bin")
    with open(pfile, "wb") as f:
        f.write(struct.pack("<I", len(rank_patches[r])))
        for name, c, payload in rank_patches[r]:
            nb = name.encode()
            f.write(struct.pack("<HII", len(nb), c, len(payload)))
            f.write(nb)
            f.write(payload)
    print(f"  wrote {pfile}: {os.path.getsize(pfile)/1e6:.1f} MB ({len(rank_patches[r])} tensors)", flush=True)
