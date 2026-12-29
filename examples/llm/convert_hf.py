#!/usr/bin/env python3
"""
examples/llm/convert_hf.py

Zero-dependency (optional NumPy-accelerated) HuggingFace Safetensors & tokenizer.json converter
for Zelo's pure-Zelo Metal 4 LLM engine (`examples/llm/qwen_metal4.zl`).

Supports real Qwen2 / Qwen2.5 / SmolLM2 / Llama-3 HuggingFace checkpoints:
  - Reads `config.json`, single `model.safetensors` or multi-shard `model.safetensors.index.json`
    (BF16 / F16 / F32), and `tokenizer.json` (Byte-Level BPE + special chat `added_tokens`)
  - Transposes Linear weights `[out, in]` -> row-major `[in, out]` for coalesced Metal 4 GEMM/GEMV
  - Preserves Qwen2.5 `q_proj.bias` / `k_proj.bias` / `v_proj.bias`, `tie_word_embeddings`, and `rms_norm_eps`
  - Supports `--quant f16`, `--quant q8_0` (32-element block int8 + FP16 scale, ~1.88x smaller),
    and `--quant q4_0` (32-element block packed 4-bit + FP16 scale, ~3.56x smaller!)

Usage:
  python3 examples/llm/convert_hf.py --hf-dir /path/to/SmolLM2-135M-Instruct --out /tmp/smollm2_q4 --quant q4_0
"""

import argparse
import json
import os
import struct
from typing import Dict, List, Optional, Tuple, Union

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None

TensorVals = Union[List[float], "np.ndarray"]


def bf16_to_f32_list(raw: bytes) -> List[float]:
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    u32s = [u << 16 for u in u16s]
    return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *u32s)))


def read_hf_tensor_f32(raw: bytes, dtype: str) -> TensorVals:
    if np is not None:
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        raise ValueError(f"unsupported dtype: {dtype}")
    if dtype == "F32":
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    if dtype == "F16":
        return list(struct.unpack(f"<{len(raw) // 2}e", raw))
    if dtype == "BF16":
        return bf16_to_f32_list(raw)
    raise ValueError(f"unsupported dtype: {dtype}")


def pack_f16(vals: TensorVals) -> bytes:
    if np is not None and isinstance(vals, np.ndarray):
        return np.ascontiguousarray(vals, dtype="<f2").tobytes()
    return struct.pack(f"<{len(vals)}e", *vals)


def pack_f32(vals: TensorVals) -> bytes:
    if np is not None and isinstance(vals, np.ndarray):
        return np.ascontiguousarray(vals, dtype="<f4").tobytes()
    return struct.pack(f"<{len(vals)}f", *vals)


def transpose_2d(vals: TensorVals, rows: int, cols: int) -> TensorVals:
    if np is not None:
        arr = vals if isinstance(vals, np.ndarray) else np.asarray(vals, dtype=np.float32)
        return np.ascontiguousarray(arr.reshape(rows, cols).T)
    out = [0.0] * (rows * cols)
    for r in range(rows):
        base = r * cols
        for c in range(cols):
            out[c * rows + r] = vals[base + c]
    return out


def quantize_q8_0(vals: TensorVals, K: int, N: int) -> Tuple[bytes, bytes]:
    """Row-major `[K, N]` -> `(q8_bytes: [K, N] int8, scale_bytes: [K, N/32] f16)`."""
    assert N % 32 == 0, f"Q8_0 requires N divisible by 32, got {N}"
    blocks_per_row = N // 32
    if np is not None:
        arr = vals if isinstance(vals, np.ndarray) else np.asarray(vals, dtype=np.float32)
        arr2d = arr.reshape(K, N)
        q_out = np.empty((K, N), dtype=np.uint8)
        s_out = np.empty((K, blocks_per_row), dtype="<f2")
        chunk = 1024
        for r0 in range(0, K, chunk):
            r1 = min(K, r0 + chunk)
            blk = arr2d[r0:r1].reshape(r1 - r0, blocks_per_row, 32).astype(np.float64)
            amax = np.max(np.abs(blk), axis=-1)
            sc = np.where(amax > 0.0, amax / 127.0, 0.0).astype("<f2")
            s_out[r0:r1] = sc
            sc_f64 = sc.astype(np.float64)
            inv = np.zeros_like(sc_f64)
            np.divide(1.0, sc_f64, out=inv, where=sc_f64 > 0.0)
            q = np.clip(np.rint(blk * inv[..., None]), -127, 127).astype(np.int8)
            q_out[r0:r1] = q.reshape(r1 - r0, N).view(np.uint8)
        return q_out.tobytes(), s_out.tobytes()

    quants = bytearray(K * N)
    scales: List[float] = []
    for r in range(K):
        row_base = r * N
        for b in range(blocks_per_row):
            off = row_base + b * 32
            blk = vals[off : off + 32]
            amax = max(abs(x) for x in blk)
            sc = struct.unpack("<e", struct.pack("<e", amax / 127.0))[0] if amax > 0.0 else 0.0
            scales.append(sc)
            inv = (1.0 / sc) if sc > 0.0 else 0.0
            for j in range(32):
                q = int(round(blk[j] * inv))
                if q > 127:
                    q = 127
                elif q < -127:
                    q = -127
                quants[off + j] = q & 0xFF
    return bytes(quants), struct.pack(f"<{len(scales)}e", *scales)


def quantize_q4_0(vals: TensorVals, K: int, N: int) -> Tuple[bytes, bytes]:
    """Row-major `[K, N]` -> `(q4_bytes: [K, N/2] u8, scale_bytes: [K, N/32] f16)`.

    Each 32-element block stores FP16 `sc = f16(amax / 7.0)` and 16 packed bytes where
    `byte = low_u4 | (high_u4 << 4)` with `u4 = (clamp(round(x / sc), -8, 7) + 8) & 0xF`.
    """
    assert N % 32 == 0, f"Q4_0 requires N divisible by 32, got {N}"
    blocks_per_row = N // 32
    packed_cols = N // 2
    if np is not None:
        arr = vals if isinstance(vals, np.ndarray) else np.asarray(vals, dtype=np.float32)
        arr2d = arr.reshape(K, N)
        q_out = np.empty((K, packed_cols), dtype=np.uint8)
        s_out = np.empty((K, blocks_per_row), dtype="<f2")
        chunk = 1024
        for r0 in range(0, K, chunk):
            r1 = min(K, r0 + chunk)
            blk = arr2d[r0:r1].reshape(r1 - r0, blocks_per_row, 32).astype(np.float64)
            amax = np.max(np.abs(blk), axis=-1)
            sc = np.where(amax > 0.0, amax / 7.0, 0.0).astype("<f2")
            s_out[r0:r1] = sc
            sc_f64 = sc.astype(np.float64)
            inv = np.zeros_like(sc_f64)
            np.divide(1.0, sc_f64, out=inv, where=sc_f64 > 0.0)
            q = np.clip(np.rint(blk * inv[..., None]), -8, 7).astype(np.int32)
            u4 = ((q + 8) & 0xF).astype(np.uint8)
            packed = u4[..., 0::2] | (u4[..., 1::2] << np.uint8(4))
            q_out[r0:r1] = packed.reshape(r1 - r0, packed_cols)
        return q_out.tobytes(), s_out.tobytes()

    quants = bytearray(K * packed_cols)
    scales: List[float] = []
    for r in range(K):
        row_base = r * N
        p_row_base = r * packed_cols
        for b in range(blocks_per_row):
            off = row_base + b * 32
            blk = vals[off : off + 32]
            amax = max(abs(x) for x in blk)
            sc = struct.unpack("<e", struct.pack("<e", amax / 7.0))[0] if amax > 0.0 else 0.0
            scales.append(sc)
            inv = (1.0 / sc) if sc > 0.0 else 0.0
            poff = p_row_base + b * 16
            for p in range(16):
                q0 = int(round(blk[2 * p] * inv))
                if q0 > 7:
                    q0 = 7
                elif q0 < -8:
                    q0 = -8
                q1 = int(round(blk[2 * p + 1] * inv))
                if q1 > 7:
                    q1 = 7
                elif q1 < -8:
                    q1 = -8
                u0 = (q0 + 8) & 0xF
                u1 = (q1 + 8) & 0xF
                quants[poff + p] = u0 | (u1 << 4)
    return bytes(quants), struct.pack(f"<{len(scales)}e", *scales)


class SafetensorsReader:
    """Reads single-file `model.safetensors` or multi-shard `model.safetensors.index.json`."""

    def __init__(self, hf_dir: str):
        self.hf_dir = hf_dir
        self._shard_meta: Dict[str, Tuple[int, dict]] = {}
        self._tensor_map: Dict[str, Tuple[str, dict]] = {}
        self._cur_shard: Optional[str] = None
        self._cur_fh = None

        single_path = os.path.join(hf_dir, "model.safetensors")
        index_path = os.path.join(hf_dir, "model.safetensors.index.json")
        if os.path.exists(single_path):
            self._load_shard_header("model.safetensors")
            for name, info in self._shard_meta["model.safetensors"][1].items():
                if name != "__metadata__":
                    self._tensor_map[name] = ("model.safetensors", info)
        elif os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                index_obj = json.load(f)
            weight_map: Dict[str, str] = index_obj.get("weight_map", {})
            if not weight_map:
                raise ValueError(f"empty weight_map in {index_path}")
            for shard_rel in sorted(set(weight_map.values())):
                self._load_shard_header(shard_rel)
            for name, shard_rel in weight_map.items():
                hdr = self._shard_meta[shard_rel][1]
                if name not in hdr:
                    raise KeyError(f"tensor `{name}` listed in index but missing from shard `{shard_rel}`")
                self._tensor_map[name] = (shard_rel, hdr[name])
        else:
            raise FileNotFoundError(
                f"neither `model.safetensors` nor `model.safetensors.index.json` found in `{hf_dir}`"
            )

    def _load_shard_header(self, shard_rel: str) -> None:
        shard_path = os.path.join(self.hf_dir, shard_rel)
        with open(shard_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        self._shard_meta[shard_rel] = (8 + hlen, hdr)

    def __contains__(self, name: str) -> bool:
        return name in self._tensor_map

    def load_tensor(self, name: str) -> Tuple[List[int], TensorVals]:
        shard_rel, info = self._tensor_map[name]
        data_base = self._shard_meta[shard_rel][0]
        if self._cur_shard != shard_rel:
            if self._cur_fh is not None:
                self._cur_fh.close()
            self._cur_fh = open(os.path.join(self.hf_dir, shard_rel), "rb")
            self._cur_shard = shard_rel
        s, e = info["data_offsets"]
        self._cur_fh.seek(data_base + s)
        raw = self._cur_fh.read(e - s)
        return info["shape"], read_hf_tensor_f32(raw, info["dtype"])

    def close(self) -> None:
        if self._cur_fh is not None:
            self._cur_fh.close()
            self._cur_fh = None
            self._cur_shard = None

    def __enter__(self) -> "SafetensorsReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def gpt2_bytes_to_unicode() -> Dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def convert_hf_tokenizer(hf_tok_json: str, out_txt: str, vocab_size: int) -> Dict[str, int]:
    """Converts HuggingFace `tokenizer.json` to Zelo `tokenizer.txt` and returns `added_tokens` map."""
    with open(hf_tok_json, "r", encoding="utf-8") as f:
        tj = json.load(f)
    u2b = gpt2_bytes_to_unicode()
    model = tj.get("model", {})
    raw_vocab: Dict[str, int] = model.get("vocab", {})
    raw_merges = model.get("merges", [])

    id_to_bytes: Dict[int, bytes] = {}
    tok_to_id: Dict[str, int] = {}
    added_map: Dict[str, int] = {}
    for tok_str, tid in raw_vocab.items():
        raw_b = bytes([u2b[ch] for ch in tok_str]) if all(ch in u2b for ch in tok_str) else tok_str.encode("utf-8")
        id_to_bytes[int(tid)] = raw_b
        tok_to_id[tok_str] = int(tid)

    # Emit special / chat tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, etc.) as exact UTF-8 bytes
    for added in tj.get("added_tokens", []):
        if "id" not in added or "content" not in added:
            continue
        tid = int(added["id"])
        content = str(added["content"])
        id_to_bytes[tid] = content.encode("utf-8")
        tok_to_id[content] = tid
        added_map[content] = tid

    # Supplement from `tokenizer_config.json`'s `added_tokens_decoder` if present
    tok_cfg_path = os.path.join(os.path.dirname(hf_tok_json), "tokenizer_config.json")
    if os.path.exists(tok_cfg_path):
        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            tcfg = json.load(f)
        decoder = tcfg.get("added_tokens_decoder")
        if isinstance(decoder, dict):
            for tid_str, entry in decoder.items():
                if isinstance(entry, dict) and "content" in entry:
                    tid = int(tid_str)
                    content = str(entry["content"])
                    if content not in added_map:
                        added_map[content] = tid
                    if tid not in id_to_bytes:
                        id_to_bytes[tid] = content.encode("utf-8")
                        tok_to_id[content] = tid

    lines = []
    for tid in range(vocab_size):
        b = id_to_bytes.get(tid, b"")
        lines.append(f"V {tid} {b.hex()}")
    for rank, m in enumerate(raw_merges):
        if isinstance(m, str):
            parts = m.split(" ")
            if len(parts) != 2:
                continue
            a, b = parts
        else:
            a, b = m[0], m[1]
        merged = a + b
        if a in tok_to_id and b in tok_to_id and merged in tok_to_id:
            lines.append(f"M {rank} {tok_to_id[a]} {tok_to_id[b]} {tok_to_id[merged]}")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return added_map


def resolve_eos_token_id(cfg: dict, added_tokens: Dict[str, int]) -> int:
    raw_eos = cfg.get("eos_token_id")
    if isinstance(raw_eos, list):
        eos_list = [int(x) for x in raw_eos if isinstance(x, int)]
    elif isinstance(raw_eos, int):
        eos_list = [raw_eos]
    else:
        eos_list = []

    im_end_id = added_tokens.get("<|im_end|>")
    if im_end_id is not None:
        return im_end_id

    for special in ("<|eot_id|>", "<|end|>", "<|endoftext|>"):
        sid = added_tokens.get(special)
        if sid is not None and sid in eos_list:
            return sid

    if eos_list:
        return eos_list[0]

    for special in ("<|eot_id|>", "<|endoftext|>", "</s>"):
        if special in added_tokens:
            return added_tokens[special]
    return 2


def convert_hf_checkpoint(hf_dir: str, out_dir: str, quant: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(hf_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    d_model = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"]) if cfg.get("num_key_value_heads") is not None else n_heads
    head_dim = int(cfg["head_dim"]) if cfg.get("head_dim") is not None else (d_model // n_heads)
    d_ff = int(cfg["intermediate_size"])
    vocab_size = int(cfg["vocab_size"])
    rope_theta = int(round(float(cfg.get("rope_theta", 10000))))
    rms_norm_eps = float(cfg["rms_norm_eps"]) if cfg.get("rms_norm_eps") is not None else 1e-5
    rms_norm_eps_e6 = max(1, int(round(rms_norm_eps * 1_000_000)))

    raw_bos = cfg.get("bos_token_id")
    if isinstance(raw_bos, list):
        bos_id = int(raw_bos[0]) if raw_bos and isinstance(raw_bos[0], int) else -1
    elif isinstance(raw_bos, int):
        bos_id = raw_bos
    else:
        bos_id = -1

    tie_emb = bool(cfg.get("tie_word_embeddings", False))

    added_tokens: Dict[str, int] = {}
    tok_json = os.path.join(hf_dir, "tokenizer.json")
    if os.path.exists(tok_json):
        added_tokens = convert_hf_tokenizer(tok_json, os.path.join(out_dir, "tokenizer.txt"), vocab_size)
    eos_id = resolve_eos_token_id(cfg, added_tokens)

    with SafetensorsReader(hf_dir) as reader:
        has_qkv_bias = "model.layers.0.self_attn.q_proj.bias" in reader
        out_tensors: List[Tuple[str, str, List[int], bytes]] = []

        # Embeddings (always F16 [vocab_size, d_model])
        eshape, evals = reader.load_tensor("model.embed_tokens.weight")
        out_tensors.append(("model.embed_tokens.weight", "F16", eshape, pack_f16(evals)))

        def emit_linear(name: str):
            shape, vals = reader.load_tensor(name)
            out_f, in_f = shape[0], shape[1]
            tvals = transpose_2d(vals, out_f, in_f)  # [K=in_f, N=out_f]
            if quant == "q4_0":
                qb, sb = quantize_q4_0(tvals, in_f, out_f)
                out_tensors.append((f"{name}.q4", "U8", [in_f, out_f // 2], qb))
                out_tensors.append((f"{name}.scale", "F16", [in_f, out_f // 32], sb))
            elif quant == "q8_0":
                qb, sb = quantize_q8_0(tvals, in_f, out_f)
                out_tensors.append((f"{name}.q8", "U8", [in_f, out_f], qb))
                out_tensors.append((f"{name}.scale", "F16", [in_f, out_f // 32], sb))
            else:
                out_tensors.append((name, "F16", [in_f, out_f], pack_f16(tvals)))

        for l in range(n_layers):
            for nname in [f"model.layers.{l}.input_layernorm.weight", f"model.layers.{l}.post_attention_layernorm.weight"]:
                sh, vs = reader.load_tensor(nname)
                out_tensors.append((nname, "F32", sh, pack_f32(vs)))
            if has_qkv_bias:
                for bname in [
                    f"model.layers.{l}.self_attn.q_proj.bias",
                    f"model.layers.{l}.self_attn.k_proj.bias",
                    f"model.layers.{l}.self_attn.v_proj.bias",
                ]:
                    sh, vs = reader.load_tensor(bname)
                    out_tensors.append((bname, "F32", sh, pack_f32(vs)))
            for wname in [
                f"model.layers.{l}.self_attn.q_proj.weight",
                f"model.layers.{l}.self_attn.k_proj.weight",
                f"model.layers.{l}.self_attn.v_proj.weight",
                f"model.layers.{l}.self_attn.o_proj.weight",
                f"model.layers.{l}.mlp.gate_proj.weight",
                f"model.layers.{l}.mlp.up_proj.weight",
                f"model.layers.{l}.mlp.down_proj.weight",
            ]:
                emit_linear(wname)

        fn_sh, fn_vs = reader.load_tensor("model.norm.weight")
        out_tensors.append(("model.norm.weight", "F32", fn_sh, pack_f32(fn_vs)))
        if not tie_emb and "lm_head.weight" in reader:
            emit_linear("lm_head.weight")

    meta = {
        "d_model": str(d_model),
        "n_layers": str(n_layers),
        "n_heads": str(n_heads),
        "n_kv_heads": str(n_kv_heads),
        "head_dim": str(head_dim),
        "d_ff": str(d_ff),
        "vocab_size": str(vocab_size),
        "rope_theta": str(rope_theta),
        "rope_neox": "1",
        "rms_norm_eps_e6": str(rms_norm_eps_e6),
        "bos_id": str(bos_id),
        "eos_id": str(eos_id),
        "quant_q8": "1" if quant == "q8_0" else "0",
        "quant_q4": "1" if quant == "q4_0" else "0",
        "has_qkv_bias": "1" if has_qkv_bias else "0",
        "tie_word_embeddings": "1" if tie_emb else "0",
        "kv_f16": "1",
        "quant_tied_lm_head": "1" if (tie_emb and quant in ("q8_0", "q4_0") and (vocab_size % 32 == 0)) else "0",
    }
    out_hdr = {"__metadata__": meta}
    off = 0
    for name, dtype, shape, raw in out_tensors:
        out_hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hb = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - (len(hb) % 8)) % 8)

    out_st = os.path.join(out_dir, "model.safetensors")
    with open(out_st, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, _, raw in out_tensors:
            f.write(raw)

    backend = "numpy" if np is not None else "pure-python"
    print(
        f"converted HF checkpoint `{hf_dir}` -> `{out_st}` "
        f"({os.path.getsize(out_st) / (1024*1024):.2f} MiB, quant={quant}, "
        f"eos_id={eos_id}, rms_norm_eps_e6={rms_norm_eps_e6}, backend={backend})"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", choices=["f16", "q8_0", "q4_0"], default="q8_0")
    args = ap.parse_args()
    convert_hf_checkpoint(args.hf_dir, args.out, args.quant)
