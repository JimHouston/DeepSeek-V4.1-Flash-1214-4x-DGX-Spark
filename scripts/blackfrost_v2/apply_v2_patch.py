import ctypes, os, shutil, struct, sys, time

RANK = int(sys.argv[1])
V2 = os.path.expanduser(os.environ.get("V2_DIR", "~/deepseek-1214-derisked-v2"))
STOCK = os.path.expanduser(os.environ.get("STOCK_DSW", f"~/deepseek-1214/data/weights/rank{RANK}.dsw"))
OUT_DIR = os.path.join(V2, "weights")
OUT = os.path.join(OUT_DIR, f"rank{RANK}.dsw")
PATCH = os.path.join(V2, f"patch_rank{RANK}.bin")
_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_CANDIDATES = [
    os.path.join(_HERE, "build", "libcrc32c.so"),
    os.path.join(V2, "scripts", "libcrc32c.so"),
]
LIB = next((p for p in _LIB_CANDIDATES if os.path.exists(p)), _LIB_CANDIDATES[0])

os.makedirs(OUT_DIR, exist_ok=True)
lib = ctypes.CDLL(LIB)
lib.dsw_crc32c.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32]
lib.dsw_crc32c.restype = ctypes.c_uint32
def crc32c(buf: bytes) -> int:
    return int(lib.dsw_crc32c(buf, len(buf), 0))

t0 = time.time()
print(f"[rank {RANK}] Copying stock {STOCK} -> {OUT} ...", flush=True)
# Fast copy (sparse/reflink if fs supports, else streaming 16MB chunks)
rc = os.system(f"cp --reflink=auto \"{STOCK}\" \"{OUT}\"")
if rc != 0:
    raise SystemExit(f"cp failed rc={rc}")
print(f"[rank {RANK}] Copy done in {time.time()-t0:.1f}s ({os.path.getsize(OUT)/2**30:.2f} GiB)", flush=True)

HDR = struct.Struct("<8sIIIIII QQQQ II 64s256s32s")
ENT = struct.Struct("<128s128s96s II 4Q QQ IIII II 4Q")

# Load patch bundle
patches = {}
with open(PATCH, "rb") as pf:
    (cnt,) = struct.unpack("<I", pf.read(4))
    for _ in range(cnt):
        nlen, c, plen = struct.unpack("<HII", pf.read(10))
        name = pf.read(nlen).decode()
        payload = pf.read(plen)
        assert crc32c(payload) == c, f"Patch bundle corrupt for {name}"
        patches[name] = (c, payload)
assert len(patches) == 48, f"Expected 48 tensors, got {len(patches)}"

with open(OUT, "r+b") as f:
    hdr_raw = bytearray(f.read(4096))
    h = list(HDR.unpack(hdr_raw[:HDR.size]))
    magic, version, hbytes, rank, world, n_tensors, ent_bytes, toc_off, data_off, data_bytes, file_bytes, align, toc_crc, model_b, src_b, created_b = h
    assert magic == b"DSGB10W1" and rank == RANK, f"Header mismatch: magic={magic} rank={rank}"

    f.seek(toc_off)
    toc_raw = bytearray(f.read(n_tensors * 512))
    assert crc32c(bytes(toc_raw)) == toc_crc, "Stock TOC CRC32C mismatch!"

    patched = 0
    verify_list = []
    for i in range(n_tensors):
        off_i = i * 512
        e = list(ENT.unpack(toc_raw[off_i : off_i + ENT.size]))
        name = e[0].split(b"\0", 1)[0].decode()
        if name in patches:
            new_crc, payload = patches[name]
            t_off, t_bytes = e[9], e[10]
            assert len(payload) == t_bytes, f"{name}: len {len(payload)} != {t_bytes}"
            # Write tensor data in-place at exact 4K-aligned offset
            f.seek(t_off)
            f.write(payload)
            # Update TocEntry.crc32c (field index 14)
            e[14] = new_crc
            toc_raw[off_i : off_i + ENT.size] = ENT.pack(*e)
            verify_list.append((name, t_off, t_bytes, new_crc))
            patched += 1

    assert patched == 48, f"Expected 48 patched tensors, patched {patched}"
    new_toc_crc = crc32c(bytes(toc_raw))
    h[12] = new_toc_crc
    # Mark source field cleanly as Blackfrost-v2
    src_str = b"Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8@492de51351"
    h[14] = src_str.ljust(256, b"\0")[:256]
    hdr_raw[:HDR.size] = HDR.pack(*h)

    f.seek(toc_off)
    f.write(toc_raw)
    f.seek(0)
    f.write(hdr_raw)
    f.flush()
    os.fsync(f.fileno())

# Independent read-back verification!
with open(OUT, "rb") as f:
    h2 = HDR.unpack(f.read(HDR.size))
    f.seek(h2[7])
    toc2 = f.read(h2[5] * 512)
    assert crc32c(toc2) == h2[12], "POST-WRITE TOC CRC32C FAILED!"
    for name, t_off, t_bytes, exp_crc in verify_list:
        f.seek(t_off)
        got = f.read(t_bytes)
        assert crc32c(got) == exp_crc, f"POST-WRITE TENSOR CRC32C FAILED for {name}!"

print(f"[rank {RANK}] VERIFIED 100%! 48/48 tensors + TOC CRC32C ({new_toc_crc:08x}) PASS in {time.time()-t0:.1f}s -> {OUT}", flush=True)
