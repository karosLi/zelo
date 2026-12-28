#!/usr/bin/env python3
"""
examples/llm/convert_hf.py

Zero-dependency HuggingFace Safetensors & tokenizer.json converter for Zelo's pure-Zelo
Metal 4 LLM engine (`examples/llm/qwen_metal4.zl`).

Supports real Qwen2 / Qwen2.5 / SmolLM2 / Llama-3 HuggingFace checkpoints:
  - Reads `config.json`, `model.safetensors` (BF16 / F16 / F32), and `tokenizer.json` (Byte-Level BPE)
  - Transposes Linear weights `[out, in]` -> row-major `[in, out]` for coalesced Metal 4 GEMM/GEMV
  - Preserves Qwen2.5 `q_proj.bias` / `k_proj.bias` / `v_proj.bias` & `tie_word_embeddings`
  - Supports `--quant f16` or `--quant q8_0` (32-element block int8 + FP16 scale, 1.88x smaller!)

Usage:
  python3 examples/llm/convert_hf.py --hf-dir /path/to/Qwen2.5-0.5B-Instruct --out /tmp/qwen_zelo --quant q8_0
"""

import argparse
import json
import os
import struct
from typing import Dict, List, Tuple


def bf16_to_f32_list(raw: bytes) -> List[float]:
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    u32s = [u << 16 for u in u16s]
    return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *u32s)))


def read_hf_tensor_f32(raw: bytes, dtype: str) -> List[float]:
    if dtype == "F32":
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    if dtype == "F16":
        return list(struct.unpack(f"<{len(raw) // 2}e", raw))
    if dtype == "BF16":
        return bf16_to_f32_list(raw)
    raise ValueError(f"unsupported dtype: {dtype}")


def transpose_2d(vals: List[float], rows: int, cols: int) -> List[float]:
    out = [0.0] * (rows * cols)
    for r in range(rows):
        base = r * cols
        for c in range(cols):
            out[c * rows + r] = vals[base + c]
    return out


def quantize_q8_0(vals: List[float], K: int, N: int) -> Tuple[bytes, bytes]:
    """Row-major `[K, N]` -> `(q8_bytes: [K, N] int8, scale_bytes: [K, N/32] f16)`."""
    assert N % 32 == 0, f"Q8_0 requires N divisible by 32, got {N}"
    blocks_per_row = N // 32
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


def convert_hf_tokenizer(hf_tok_json: str, out_txt: str, vocab_size: int) -> None:
    with open(hf_tok_json, "r", encoding="utf-8") as f:
        tj = json.load(f)
    u2b = gpt2_bytes_to_unicode()
    model = tj.get("model", {})
    raw_vocab: Dict[str, int] = model.get("vocab", {})
    raw_merges = model.get("merges", [])

    id_to_bytes: Dict[int, bytes] = {}
    tok_to_id: Dict[str, int] = {}
    for tok_str, tid in raw_vocab.items():
        raw_b = bytes([u2b[ch] for ch in tok_str]) if all(ch in u2b for ch in tok_str) else tok_str.encode("utf-8")
        id_to_bytes[int(tid)] = raw_b
        tok_to_id[tok_str] = int(tid)
    for added in tj.get("added_tokens", []):
        tid = int(added["id"])
        id_to_bytes[tid] = added["content"].encode("utf-8")
        tok_to_id[added["content"]] = tid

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


def convert_hf_checkpoint(hf_dir: str, out_dir: str, quant: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(hf_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    d_model = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim", d_model // n_heads))
    d_ff = int(cfg["intermediate_size"])
    vocab_size = int(cfg["vocab_size"])
    rope_theta = int(cfg.get("rope_theta", 10000))
    bos_id = int(cfg.get("bos_token_id") if cfg.get("bos_token_id") is not None else -1)
    eos_id = int(cfg.get("eos_token_id") if isinstance(cfg.get("eos_token_id"), int) else 2)
    tie_emb = bool(cfg.get("tie_word_embeddings", False))

    st_path = os.path.join(hf_dir, "model.safetensors")
    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        data_base = 8 + hlen

        def load_t(name: str) -> Tuple[List[int], List[float]]:
            info = header[name]
            s, e = info["data_offsets"]
            f.seek(data_base + s)
            raw = f.read(e - s)
            return info["shape"], read_hf_tensor_f32(raw, info["dtype"])

        has_qkv_bias = "model.layers.0.self_attn.q_proj.bias" in header
        out_tensors: List[Tuple[str, str, List[int], bytes]] = []

        # Embeddings (always F16 [vocab_size, d_model])
        eshape, evals = load_t("model.embed_tokens.weight")
        out_tensors.append(("model.embed_tokens.weight", "F16", eshape, struct.pack(f"<{len(evals)}e", *evals)))

        def emit_linear(name: str):
            shape, vals = load_t(name)
            out_f, in_f = shape[0], shape[1]
            tvals = transpose_2d(vals, out_f, in_f)  # [K=in_f, N=out_f]
            if quant == "q8_0":
                qb, sb = quantize_q8_0(tvals, in_f, out_f)
                out_tensors.append((f"{name}.q8", "U8", [in_f, out_f], qb))
                out_tensors.append((f"{name}.scale", "F16", [in_f, out_f // 32], sb))
            else:
                out_tensors.append((name, "F16", [in_f, out_f], struct.pack(f"<{len(tvals)}e", *tvals)))

        for l in range(n_layers):
            for nname in [f"model.layers.{l}.input_layernorm.weight", f"model.layers.{l}.post_attention_layernorm.weight"]:
                sh, vs = load_t(nname)
                out_tensors.append((nname, "F32", sh, struct.pack(f"<{len(vs)}f", *vs)))
            if has_qkv_bias:
                for bname in [
                    f"model.layers.{l}.self_attn.q_proj.bias",
                    f"model.layers.{l}.self_attn.k_proj.bias",
                    f"model.layers.{l}.self_attn.v_proj.bias",
                ]:
                    sh, vs = load_t(bname)
                    out_tensors.append((bname, "F32", sh, struct.pack(f"<{len(vs)}f", *vs)))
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

        fn_sh, fn_vs = load_t("model.norm.weight")
        out_tensors.append(("model.norm.weight", "F32", fn_sh, struct.pack(f"<{len(fn_vs)}f", *fn_vs)))
        if not tie_emb and "lm_head.weight" in header:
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
        "bos_id": str(bos_id),
        "eos_id": str(eos_id),
        "quant_q8": "1" if quant == "q8_0" else "0",
        "has_qkv_bias": "1" if has_qkv_bias else "0",
        "tie_word_embeddings": "1" if tie_emb else "0",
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

    tok_json = os.path.join(hf_dir, "tokenizer.json")
    if os.path.exists(tok_json):
        convert_hf_tokenizer(tok_json, os.path.join(out_dir, "tokenizer.txt"), vocab_size)
    print(f"converted HF checkpoint `{hf_dir}` -> `{out_st}` ({os.path.getsize(out_st) / (1024*1024):.2f} MiB, quant={quant})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", choices=["f16", "q8_0"], default="q8_0")
    args = ap.parse_args()
    convert_hf_checkpoint(args.hf_dir, args.out, args.quant)
