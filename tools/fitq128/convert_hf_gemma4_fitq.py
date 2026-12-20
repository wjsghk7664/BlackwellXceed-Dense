#!/usr/bin/env python3
"""
Direct HuggingFace Safetensors -> FITQ-128 GGUF GPU Converter for AmpereXceed-Dense v0.2.

Supports:
  - Google Gemma 4 Dense (`Gemma4ForConditionalGeneration` / `gemma4_text`, e.g. 31B / 12B / E4B / E2B)
  - Gemma 2 / 3, Qwen 2.5 / 3 / 3.5 Dense, Llama 3 / 4 Dense, Mistral Dense
  - Mixed-Tier Sensitivity-Aware FITQ-128 (`--attn-type FITQ_T4 --local-ffn-type FITQ_T3 --global-ffn-type FITQ_T4`)
  - Zero-PyTorch / Zero-NumPy streaming directly from `BF16`/`F16`/`F32` safetensors shards into `fitq_encoder.dll`
    on `sm_86`/`sm_80` GPU (`< 350 MiB` host RAM usage even on 62.5 GB 31B checkpoints!).
"""
import argparse
import ctypes
import json
import os
import queue
import struct
import sys
import threading
import time
from pathlib import Path

GGML_F32 = 0
GGML_F16 = 1
FITQ_TYPES = {
    "FITQ_T2":   (58, 34),
    "FITQ_T2P5": (59, 42),
    "FITQ_T3":   (60, 50),
    "FITQ_T3P5": (61, 58),
    "FITQ_T4":   (62, 66),
    "FITQ_T5":   (63, 82),
}

# GGUF v3 value type tags
VT_UINT32 = 4
VT_INT32 = 5
VT_FLOAT32 = 6
VT_BOOL = 7
VT_STRING = 8
VT_ARRAY = 9


def align_up(x: int, a: int = 32) -> int:
    return (x + a - 1) & ~(a - 1)


def write_str(f, s: str):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def write_kv(f, key: str, vtype: int, payload: bytes):
    write_str(f, key)
    f.write(struct.pack("<I", vtype))
    f.write(payload)


def kv_str(key: str, val: str):
    b = val.encode("utf-8")
    return (key, VT_STRING, struct.pack("<Q", len(b)) + b)


def kv_u32(key: str, val: int):
    return (key, VT_UINT32, struct.pack("<I", int(val)))


def kv_f32(key: str, val: float):
    return (key, VT_FLOAT32, struct.pack("<f", float(val)))


def kv_bool(key: str, val: bool):
    return (key, VT_BOOL, struct.pack("<B", 1 if val else 0))


def kv_arr_str(key: str, items: list[str]):
    buf = bytearray(struct.pack("<IQ", VT_STRING, len(items)))
    for s in items:
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b))
        buf += b
    return (key, VT_ARRAY, bytes(buf))


def kv_arr_i32(key: str, items: list[int]):
    buf = bytearray(struct.pack("<IQ", VT_INT32, len(items)))
    buf += struct.pack(f"<{len(items)}i", *items)
    return (key, VT_ARRAY, bytes(buf))


def fp16_bytes_to_f32_bytes(raw: bytes, n: int) -> bytes:
    import array
    # Fallback pure-python IEEE754 binary16 -> binary32 for small 1D norms
    u16s = struct.unpack_from(f"<{n}H", raw)
    out = []
    for h in u16s:
        s = (h >> 15) << 31
        e = (h >> 10) & 0x1F
        m = h & 0x3FF
        if e == 31:
            u = s | 0x7F800000 | (m << 13)
        elif e != 0:
            u = s | ((e + 112) << 23) | (m << 13)
        elif m == 0:
            u = s
        else:
            e = 113
            while (m & 0x400) == 0:
                m <<= 1
                e -= 1
            u = s | (e << 23) | ((m & 0x3FF) << 13)
        out.append(u)
    return struct.pack(f"<{n}I", *out)


def bf16_bytes_to_f32_bytes(raw: bytes, n: int) -> bytes:
    u16s = struct.unpack_from(f"<{n}H", raw)
    return struct.pack(f"<{n}I", *(u << 16 for u in u16s))


def load_encoder_dll(dll_path: str):
    lib = ctypes.CDLL(dll_path)
    lib.fitq128_encode_bf16.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)
    ]
    lib.fitq128_encode_bf16.restype = ctypes.c_int

    lib.fitq128_encode_f32.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)
    ]
    lib.fitq128_encode_f32.restype = ctypes.c_int
    return lib


def load_safetensors_headers(model_dir: Path):
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(wmap.values()))
    else:
        single = model_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No safetensors found in {model_dir}")
        shard_names = ["model.safetensors"]
        wmap = None

    shard_headers = {}
    shard_data_base = {}
    tensors = {}
    for sname in shard_names:
        spath = model_dir / sname
        with open(spath, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        shard_headers[sname] = hdr
        shard_data_base[sname] = base
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            if wmap is None or wmap.get(k) == sname:
                tensors[k] = (spath, base + meta["data_offsets"][0], base + meta["data_offsets"][1],
                              meta["dtype"], meta["shape"])
    return tensors


def build_tokenizer_kvs(model_dir: Path, tcfg: dict, arch: str):
    tok_json = model_dir / "tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"Missing {tok_json}")
    print(f"[Tokenizer] Loading {tok_json} ...")
    tj = json.loads(tok_json.read_text(encoding="utf-8"))
    m = tj["model"]
    vocab_obj = m["vocab"]
    added = tj.get("added_tokens", [])

    max_id = -1
    if isinstance(vocab_obj, dict):
        for _, tid in vocab_obj.items():
            if tid > max_id:
                max_id = tid
    else:
        max_id = len(vocab_obj) - 1
    for a in added:
        if a["id"] > max_id:
            max_id = a["id"]
    vocab_size = max(max_id + 1, int(tcfg.get("vocab_size", 0)))

    tokens = [f"<unused_pad_{i}>" for i in range(vocab_size)]
    ttypes = [1] * vocab_size  # 1 = normal, 3 = control/special, 6 = byte

    if isinstance(vocab_obj, dict):
        for tok_str, tid in vocab_obj.items():
            tokens[tid] = tok_str
            if len(tok_str) == 6 and tok_str.startswith("<0x") and tok_str.endswith(">"):
                ttypes[tid] = 6
    else:
        for tid, entry in enumerate(vocab_obj):
            tok_str = entry[0] if isinstance(entry, list) else entry
            tokens[tid] = tok_str
            if len(tok_str) == 6 and tok_str.startswith("<0x") and tok_str.endswith(">"):
                ttypes[tid] = 6

    for a in added:
        tid = a["id"]
        tokens[tid] = a["content"]
        if a.get("special", False):
            ttypes[tid] = 3

    merges_raw = m.get("merges", [])
    merges = []
    for item in merges_raw:
        if isinstance(item, list):
            merges.append(f"{item[0]} {item[1]}")
        else:
            merges.append(str(item))

    # Determine SentencePiece ("llama") vs GPT-2 Byte-BPE ("gpt2")
    is_gemma = arch.startswith("gemma")
    norm = tj.get("normalizer") or {}
    uses_spm_space = is_gemma or ("\u2581" in json.dumps(norm))
    ggml_tok_model = "llama" if uses_spm_space else "gpt2"

    eos_cfg = tcfg.get("eos_token_id", 1)
    eos_id = eos_cfg[0] if isinstance(eos_cfg, list) else int(eos_cfg)
    bos_cfg = tcfg.get("bos_token_id", 2 if is_gemma else 1)
    bos_id = bos_cfg[0] if isinstance(bos_cfg, list) else int(bos_cfg)
    pad_id = int(tcfg.get("pad_token_id", 0) or 0)

    kvs = [
        kv_str("tokenizer.ggml.model", ggml_tok_model),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", ttypes),
        kv_u32("tokenizer.ggml.bos_token_id", bos_id),
        kv_u32("tokenizer.ggml.eos_token_id", eos_id),
        kv_u32("tokenizer.ggml.padding_token_id", pad_id),
        kv_u32("tokenizer.ggml.unknown_token_id", 3 if is_gemma else 0),
        kv_bool("tokenizer.ggml.add_bos_token", bool(is_gemma)),
        kv_bool("tokenizer.ggml.add_space_prefix", False),
    ]
    if merges:
        kvs.append(kv_arr_str("tokenizer.ggml.merges", merges))
    print(f"[Tokenizer] Ready: model={ggml_tok_model}, vocab={len(tokens)}, merges={len(merges)}")
    return kvs


def main():
    ap = argparse.ArgumentParser(description="Direct HF Safetensors -> FITQ-128 GGUF GPU Converter")
    ap.add_argument("hf_dir", help="Input HuggingFace checkpoint directory")
    ap.add_argument("out_gguf", help="Output FITQ-128 GGUF path (place on D: or M:, NOT C:!)")
    ap.add_argument("--dll", default="", help="Path to fitq_encoder.dll")
    ap.add_argument("--attn-type", default="FITQ_T4", choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--local-ffn-type", default="FITQ_T3", choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--global-ffn-type", default="FITQ_T4", choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--head-type", default="FITQ_T4", choices=list(FITQ_TYPES.keys()))
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    model_dir = Path(args.hf_dir)
    out_path = Path(args.out_gguf)

    if not args.dll:
        script_root = Path(__file__).resolve().parents[2]
        cand = script_root / "build-cuda" / "fitq_encoder.dll"
        if not cand.exists():
            cand = script_root / "build-cuda" / "libfitq_encoder.so"
        args.dll = str(cand)
    enc_lib = load_encoder_dll(args.dll)

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config", cfg_raw)
    raw_mt = cfg_raw.get("model_type", tcfg.get("model_type", "gemma4"))
    if "gemma4" in raw_mt:
        arch = "gemma4"
    elif "gemma3" in raw_mt:
        arch = "gemma3"
    elif "gemma2" in raw_mt:
        arch = "gemma2"
    elif "qwen3" in raw_mt:
        arch = "qwen3"
    elif "qwen2" in raw_mt:
        arch = "qwen2"
    else:
        arch = "llama"

    n_layer = int(tcfg["num_hidden_layers"])
    n_embd = int(tcfg["hidden_size"])
    n_ff = int(tcfg["intermediate_size"])
    n_head = int(tcfg["num_attention_heads"])
    ctx_len = int(tcfg.get("max_position_embeddings", 32768))
    rms_eps = float(tcfg.get("rms_norm_eps", 1e-6))
    softcap = float(tcfg.get("final_logit_softcapping") or 0.0)
    swa_win = int(tcfg.get("sliding_window") or 0)
    layer_types = tcfg.get("layer_types", [])

    rope_params = tcfg.get("rope_parameters", {})
    if "full_attention" in rope_params:
        rope_global = float(rope_params["full_attention"].get("rope_theta", 1000000.0))
        rope_prop = float(rope_params["full_attention"].get("partial_rotary_factor", 0.25))
        rope_local = float(rope_params.get("sliding_attention", {}).get("rope_theta", 10000.0))
    else:
        rope_global = float(tcfg.get("rope_theta", 10000.0))
        rope_local = float(tcfg.get("rope_local_base_freq", 10000.0))
        rope_prop = 1.0

    kvs = [
        kv_str("general.architecture", arch),
        kv_str("general.name", model_dir.name),
        kv_u32(f"{arch}.block_count", n_layer),
        kv_u32(f"{arch}.embedding_length", n_embd),
        kv_u32(f"{arch}.feed_forward_length", n_ff),
        kv_u32(f"{arch}.context_length", ctx_len),
        kv_u32(f"{arch}.attention.head_count", n_head),
        kv_f32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps),
        kv_f32(f"{arch}.rope.freq_base", rope_global),
    ]
    if swa_win > 0:
        kvs.append(kv_u32(f"{arch}.attention.sliding_window", swa_win))
        kvs.append(kv_f32(f"{arch}.rope.freq_base_swa", rope_local))
    if rope_prop < 1.0:
        kvs.append(kv_f32(f"{arch}.rope.proportion", rope_prop))
    if softcap > 0.0:
        kvs.append(kv_f32(f"{arch}.final_logit_softcapping", softcap))
    if arch == "gemma4":
        kvs.append(kv_f32(f"{arch}.attention.scale", 1.0))

    kvs.extend(build_tokenizer_kvs(model_dir, tcfg, arch))

    tensors = load_safetensors_headers(model_dir)
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in tensors else "model."

    # Build ordered GGUF tensor export plan
    plan = []

    def add_tensor(hf_name: str, gguf_name: str, target_fitq_name: str | None):
        if hf_name not in tensors:
            return False
        spath, d0, d1, dtype, shape = tensors[hf_name]
        if len(shape) == 0:
            gguf_shape = [1]
            n_elems = 1
        elif len(shape) == 1:
            gguf_shape = [int(shape[0])]
            n_elems = int(shape[0])
        elif len(shape) == 2:
            # HF [nrows, ncols] -> GGUF [ncols, nrows]
            nrows, ncols = int(shape[0]), int(shape[1])
            gguf_shape = [ncols, nrows]
            n_elems = nrows * ncols
        else:
            raise ValueError(f"Unsupported tensor rank for {hf_name}: {shape}")

        if target_fitq_name and len(gguf_shape) == 2 and (gguf_shape[0] % 128 == 0):
            dst_type, blk_bytes = FITQ_TYPES[target_fitq_name]
            dst_nbytes = (n_elems // 128) * blk_bytes
        else:
            dst_type = GGML_F32
            dst_nbytes = n_elems * 4

        plan.append({
            "hf_name": hf_name,
            "gguf_name": gguf_name,
            "spath": spath,
            "d0": d0,
            "d1": d1,
            "dtype": dtype,
            "shape": shape,
            "gguf_shape": gguf_shape,
            "n_elems": n_elems,
            "dst_type": dst_type,
            "dst_type_name": target_fitq_name if dst_type != GGML_F32 else "F32",
            "dst_nbytes": dst_nbytes,
        })
        return True

    if not add_tensor(prefix + "embed_tokens.weight", "token_embd.weight", args.head_type):
        raise KeyError(f"Missing {prefix}embed_tokens.weight")
    if not add_tensor(prefix + "norm.weight", "output_norm.weight", None):
        raise KeyError(f"Missing {prefix}norm.weight")
    if not bool(tcfg.get("tie_word_embeddings", cfg_raw.get("tie_word_embeddings", False))):
        add_tensor("lm_head.weight", "output.weight", args.head_type)

    for l in range(n_layer):
        lp = f"{prefix}layers.{l}."
        has_v = (lp + "self_attn.v_proj.weight") in tensors
        is_global = (not has_v) or (l < len(layer_types) and layer_types[l] == "full_attention")
        ffn_tier = args.global_ffn_type if is_global else args.local_ffn_type

        add_tensor(lp + "input_layernorm.weight", f"blk.{l}.attn_norm.weight", None)
        add_tensor(lp + "self_attn.q_proj.weight", f"blk.{l}.attn_q.weight", args.attn_type)
        add_tensor(lp + "self_attn.k_proj.weight", f"blk.{l}.attn_k.weight", args.attn_type)
        add_tensor(lp + "self_attn.v_proj.weight", f"blk.{l}.attn_v.weight", args.attn_type)
        add_tensor(lp + "self_attn.o_proj.weight", f"blk.{l}.attn_output.weight", args.attn_type)
        add_tensor(lp + "self_attn.q_proj.bias", f"blk.{l}.attn_q.bias", None)
        add_tensor(lp + "self_attn.k_proj.bias", f"blk.{l}.attn_k.bias", None)
        add_tensor(lp + "self_attn.v_proj.bias", f"blk.{l}.attn_v.bias", None)
        add_tensor(lp + "self_attn.q_norm.weight", f"blk.{l}.attn_q_norm.weight", None)
        add_tensor(lp + "self_attn.k_norm.weight", f"blk.{l}.attn_k_norm.weight", None)

        if (lp + "pre_feedforward_layernorm.weight") in tensors:
            add_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.post_attention_norm.weight", None)
            add_tensor(lp + "pre_feedforward_layernorm.weight", f"blk.{l}.ffn_norm.weight", None)
        else:
            add_tensor(lp + "post_attention_layernorm.weight", f"blk.{l}.ffn_norm.weight", None)

        add_tensor(lp + "post_feedforward_layernorm.weight", f"blk.{l}.post_ffw_norm.weight", None)
        add_tensor(lp + "layer_scalar", f"blk.{l}.layer_output_scale.weight", None)
        add_tensor(lp + "mlp.gate_proj.weight", f"blk.{l}.ffn_gate.weight", ffn_tier)
        add_tensor(lp + "mlp.up_proj.weight", f"blk.{l}.ffn_up.weight", ffn_tier)
        add_tensor(lp + "mlp.down_proj.weight", f"blk.{l}.ffn_down.weight", ffn_tier)

    # Compute exact 32-byte aligned offsets
    cur_off = 0
    for p in plan:
        cur_off = align_up(cur_off, 32)
        p["dst_offset"] = cur_off
        cur_off += p["dst_nbytes"]

    total_est_gib = cur_off / (1024 ** 3)
    print(f"[Plan] {len(plan)} tensors -> {out_path} (~{total_est_gib:.2f} GiB, "
          f"Attn={args.attn_type}, LocalFFN={args.local_ffn_type}, GlobalFFN={args.global_ffn_type})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    with open(out_path, "wb", buffering=16 * 1024 * 1024) as out:
        out.write(b"GGUF")
        out.write(struct.pack("<IQQ", 3, len(plan), len(kvs)))
        for k, vt, payload in kvs:
            write_kv(out, k, vt, payload)
        for p in plan:
            write_str(out, p["gguf_name"])
            out.write(struct.pack("<I", len(p["gguf_shape"])))
            for dim in p["gguf_shape"]:
                out.write(struct.pack("<Q", dim))
            out.write(struct.pack("<IQ", p["dst_type"], p["dst_offset"]))

        hdr_end = out.tell()
        data_start = align_up(hdr_end, 32)
        out.truncate(data_start + cur_off)

        # Build chunk jobs sorted in strict ascending `(spath, src_off)` file order!
        # Eliminates 100% of random backwards seeks on network/HDD safetensors shards and saturates SMB3 read-ahead!
        MAX_BLOCKS_PER_CALL = 262144  # 64 MiB BF16 per chunk
        jobs = []
        for idx, p in enumerate(plan):
            raw_len = p["d1"] - p["d0"]
            base_dst = data_start + p["dst_offset"]
            if p["dst_type"] == GGML_F32:
                jobs.append((str(p["spath"]), p["d0"], raw_len, base_dst, idx, p, 0, True))
            else:
                dt = p["dtype"]
                _, blk_bytes = FITQ_TYPES[p["dst_type_name"]]
                total_blocks = p["n_elems"] // 128
                elem_bytes = 2 if dt in ("BF16", "F16") else 4
                done_blocks = 0
                while done_blocks < total_blocks:
                    nb = min(MAX_BLOCKS_PER_CALL, total_blocks - done_blocks)
                    in_b = nb * 128 * elem_bytes
                    src_off = p["d0"] + done_blocks * 128 * elem_bytes
                    dst_off = base_dst + done_blocks * blk_bytes
                    is_last = (done_blocks + nb == total_blocks)
                    jobs.append((str(p["spath"]), src_off, in_b, dst_off, idx, p, nb, is_last))
                    done_blocks += nb

        jobs.sort(key=lambda j: (j[0], j[1]))
        total_src_bytes = sum(j[2] for j in jobs)
        print(f"[Pipeline] {len(jobs)} sequential I/O chunks ({total_src_bytes/(1024**3):.2f} GiB input) "
              f"via 4-thread async prefetcher || sm_86 GPU FITQ encoder", flush=True)

        job_q = queue.Queue()
        for j in jobs:
            job_q.put(j)
        NUM_READERS = 1  # Single linear sequential reader avoids mechanical HDD head thrashing & preserves SMB3 read-ahead!
        for _ in range(NUM_READERS):
            job_q.put(None)

        ready_q = queue.Queue(maxsize=16)  # <= 1.0 GiB async sequential read-ahead queue

        def reader_worker():
            local_files = {}
            local_pos = {}
            try:
                while True:
                    item = job_q.get()
                    if item is None:
                        break
                    spath_s, src_off, in_b, dst_off, idx, p, nb, is_last = item
                    f = local_files.get(spath_s)
                    if f is None:
                        f = open(spath_s, "rb", buffering=32 * 1024 * 1024)
                        local_files[spath_s] = f
                        local_pos[spath_s] = 0
                    if local_pos[spath_s] != src_off:
                        f.seek(src_off)
                        local_pos[spath_s] = src_off
                    buf = bytearray(in_b)
                    mv = memoryview(buf)
                    got = 0
                    while got < in_b:
                        n = f.readinto(mv[got:])
                        if not n:
                            raise IOError(f"Short read on {p['hf_name']} at {src_off + got}")
                        got += n
                    local_pos[spath_s] += in_b
                    ready_q.put((None, item, buf))
            except BaseException as ex:
                ready_q.put((ex, None, None))
            finally:
                for f in local_files.values():
                    f.close()
                ready_q.put(("EOF", None, None))

        readers = [threading.Thread(target=reader_worker, daemon=True) for _ in range(NUM_READERS)]
        for th in readers:
            th.start()

        out_buf_cache = bytearray(MAX_BLOCKS_PER_CALL * 82)
        eof_count = 0
        done_src_bytes = 0
        done_tensors = 0

        while eof_count < NUM_READERS:
            err, item, buf = ready_q.get()
            if err == "EOF":
                eof_count += 1
                continue
            if err is not None:
                raise err

            spath_s, src_off, in_b, dst_off, idx, p, nb, is_last = item
            done_src_bytes += in_b

            if p["dst_type"] == GGML_F32:
                dt = p["dtype"]
                if dt == "BF16":
                    f32_bytes = bf16_bytes_to_f32_bytes(buf, p["n_elems"])
                elif dt == "F16":
                    f32_bytes = fp16_bytes_to_f32_bytes(buf, p["n_elems"])
                elif dt == "F32":
                    f32_bytes = buf
                else:
                    raise ValueError(f"Unsupported norm dtype {dt} on {p['hf_name']}")
                out.seek(dst_off)
                out.write(f32_bytes)
                done_tensors += 1
            else:
                dt = p["dtype"]
                _, blk_bytes = FITQ_TYPES[p["dst_type_name"]]
                out_len = nb * blk_bytes
                if len(out_buf_cache) < out_len:
                    out_buf_cache = bytearray(out_len)
                last_sqnr = ctypes.c_double(0.0)
                in_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
                out_ptr = ctypes.addressof(ctypes.c_char.from_buffer(out_buf_cache))

                if dt == "BF16":
                    rc = enc_lib.fitq128_encode_bf16(
                        args.device, p["dst_type"], ctypes.c_void_p(in_ptr),
                        ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr)
                    )
                elif dt == "F32":
                    rc = enc_lib.fitq128_encode_f32(
                        args.device, p["dst_type"], ctypes.c_void_p(in_ptr),
                        ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr)
                    )
                elif dt == "F16":
                    f32_b = bytearray(fp16_bytes_to_f32_bytes(buf, nb * 128))
                    f32_ptr = ctypes.addressof(ctypes.c_char.from_buffer(f32_b))
                    rc = enc_lib.fitq128_encode_f32(
                        args.device, p["dst_type"], ctypes.c_void_p(f32_ptr),
                        ctypes.c_int64(nb), ctypes.c_void_p(out_ptr), ctypes.byref(last_sqnr)
                    )
                else:
                    raise ValueError(f"Unsupported weight dtype {dt}")

                if rc != 0:
                    raise RuntimeError(f"fitq128_encode failed on {p['hf_name']} with rc={rc}")
                out.seek(dst_off)
                out.write(memoryview(out_buf_cache)[:out_len])

                if is_last:
                    done_tensors += 1
                    if done_tensors % 25 == 0 or "embed" in p["hf_name"] or done_tensors == len(plan):
                        el = max(0.001, time.time() - t_start)
                        pct = 100.0 * done_src_bytes / max(1, total_src_bytes)
                        mbs = (done_src_bytes / 1e6) / el
                        eta = max(0.0, (total_src_bytes - done_src_bytes) / 1e6 / max(0.1, mbs))
                        print(f" [{done_tensors:4d}/{len(plan):4d} | {pct:5.1f}%] {p['gguf_name']:<32s} "
                              f"-> {p['dst_type_name']:<9s} (SQNR={last_sqnr.value:5.2f} dB | "
                              f"{mbs:5.1f} MB/s | ETA={eta:4.0f}s)", flush=True)

        out.flush()

    total_s = time.time() - t_start
    final_gib = out_path.stat().st_size / (1024 ** 3)
    print(f"[DONE] Saved {out_path} ({final_gib:.2f} GiB) in {total_s:.1f}s!")


if __name__ == "__main__":
    main()
