#!/usr/bin/env python3
"""
examples/llm/export_test_model.py

Zero-dependency (pure Python 3 stdlib) HuggingFace Safetensors exporter & ground-truth
reference verifier for Zelo's pure-Zelo Metal 4 LLM engine (`examples/llm/qwen_metal4.zl`).

Produces:
  - <out_dir>/model.safetensors  (100% spec-compliant HuggingFace Safetensors binary file
                                  with Qwen2.5/Llama-3 GQA tensor naming & F16/F32 payloads)
  - <out_dir>/tokenizer.txt      (Byte-Level BPE vocab + ordered merge rules)

Usage:
  python3 examples/llm/export_test_model.py --out /tmp/zelo_llm_tiny --preset tiny --verify --prompt "Hello Zelo GPU!" --max-new 8
  python3 examples/llm/export_test_model.py --out /tmp/zelo_llm_med  --preset medium
"""

import argparse
import json
import math
import os
import struct
from typing import Dict, List, Tuple


def splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def to_f16(v: float) -> float:
    return struct.unpack("<e", struct.pack("<e", float(v)))[0]


def to_f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def build_bpe_tokenizer(vocab_size: int) -> Tuple[List[bytes], List[Tuple[int, int, int, int]]]:
    """Builds a Byte-Level BPE tokenizer:
      0..255   : all 256 raw bytes
      256      : <bos>
      257      : <eos>
      258..    : real ordered BPE merges (Zelo, Hello, Metal, GPU, fast, world, ...)
    """
    assert vocab_size >= 320
    vocab: List[bytes] = [bytes([i]) for i in range(256)]
    vocab.append(b"<bos>")  # 256
    vocab.append(b"<eos>")  # 257

    tok_to_id: Dict[bytes, int] = {b: i for i, b in enumerate(vocab)}
    merges: List[Tuple[int, int, int, int]] = []  # (rank, left_id, right_id, merged_id)

    # Ordered BPE merge pairs building common English + Zelo tokens
    merge_specs: List[Tuple[bytes, bytes]] = [
        (b"e", b"l"), (b"el", b"o"), (b"Z", b"elo"),
        (b"H", b"el"), (b"Hel", b"l"), (b"Hell", b"o"),
        (b" ", b"Zelo"), (b" ", b"G"), (b" G", b"P"), (b" GP", b"U"),
        (b"M", b"e"), (b"Me", b"t"), (b"Met", b"a"), (b"Meta", b"l"),
        (b" ", b"Metal"), (b" ", b"4"),
        (b"w", b"o"), (b"wo", b"r"), (b"wor", b"l"), (b"worl", b"d"),
        (b" ", b"world"), (b"f", b"a"), (b"fa", b"s"), (b"fas", b"t"),
        (b" ", b"fast"), (b"t", b"h"), (b"th", b"e"), (b" ", b"the"),
        (b"i", b"n"), (b" ", b"in"), (b"o", b"n"), (b" ", b"on"),
        (b"r", b"u"), (b"ru", b"n"), (b" ", b"run"), (b"s", b" "),
        (b"A", b"R"), (b"AR", b"M"), (b"ARM", b"6"), (b"ARM6", b"4"),
        (b" ", b"ARM64"), (b"c", b"o"), (b"co", b"d"), (b"cod", b"e"),
        (b" ", b"code"), (b"z", b"e"), (b"ze", b"r"), (b"zer", b"o"),
        (b" ", b"zero"), (b"n", b"a"), (b"na", b"t"), (b"nat", b"i"),
        (b"nati", b"v"), (b"nativ", b"e"), (b" ", b"native"),
        (b" ", b"is"), (b" ", b"a"), (b" ", b"to"), (b" ", b"of"),
    ]

    for left, right in merge_specs:
        if len(vocab) >= vocab_size:
            break
        if left not in tok_to_id or right not in tok_to_id:
            continue
        merged = left + right
        if merged in tok_to_id:
            continue
        lid = tok_to_id[left]
        rid = tok_to_id[right]
        mid = len(vocab)
        rank = len(merges)
        vocab.append(merged)
        tok_to_id[merged] = mid
        merges.append((rank, lid, rid, mid))

    # Fill any remaining vocab slots cleanly with deterministic readable word tokens
    filler_words = [b" speed", b" proof", b" tensor", b" kernel", b" cache", b" token", b" layer", b" beam"]
    idx = 0
    while len(vocab) < vocab_size:
        w = filler_words[idx % len(filler_words)] + f"_{idx}".encode("ascii")
        vocab.append(w)
        idx += 1

    return vocab, merges


def write_tokenizer(path: str, vocab: List[bytes], merges: List[Tuple[int, int, int, int]]) -> None:
    lines = []
    for tid, piece in enumerate(vocab):
        lines.append(f"V {tid} {piece.hex()}")
    for rank, lid, rid, mid in merges:
        lines.append(f"M {rank} {lid} {rid} {mid}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def bpe_encode_py(
    text: str,
    vocab: List[bytes],
    merges: List[Tuple[int, int, int, int]],
    bos_id: int,
) -> List[int]:
    tok_to_id = {b: i for i, b in enumerate(vocab)}
    merge_map = {(l, r): (rank, m) for rank, l, r, m in merges}
    ids = [tok_to_id[bytes([b])] for b in text.encode("utf-8")]
    while len(ids) >= 2:
        best = None
        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i + 1])
            if pair in merge_map:
                rank, mid = merge_map[pair]
                if best is None or rank < best[0]:
                    best = (rank, pair[0], pair[1], mid)
        if best is None:
            break
        _, ba, bb, bm = best
        nxt = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == ba and ids[i + 1] == bb:
                nxt.append(bm)
                i += 2
            else:
                nxt.append(ids[i])
                i += 1
        ids = nxt
    return ([bos_id] if bos_id >= 0 else []) + ids


def gen_f32_vec(n: int, scale: float, seed: int) -> List[float]:
    return [((splitmix64(i * 19 + seed) & 1023) - 511.5) * scale for i in range(n)]


def gen_f16_vals(rows: int, cols: int, scale: float, seed: int) -> List[float]:
    return [((splitmix64(i * 13 + seed) & 1023) - 511.5) * scale for i in range(rows * cols)]


def quantize_q8_0(vals: List[float], K: int, N: int) -> Tuple[bytes, bytes]:
    assert N % 32 == 0
    blocks = N // 32
    qbytes = bytearray(K * N)
    scales: List[float] = []
    for r in range(K):
        rb = r * N
        for b in range(blocks):
            off = rb + b * 32
            blk = vals[off : off + 32]
            amax = max(abs(x) for x in blk)
            sc = to_f16(amax / 127.0) if amax > 0.0 else 0.0
            scales.append(sc)
            inv = (1.0 / sc) if sc > 0.0 else 0.0
            for j in range(32):
                q = int(round(blk[j] * inv))
                if q > 127:
                    q = 127
                elif q < -127:
                    q = -127
                qbytes[off + j] = q & 0xFF
    return bytes(qbytes), struct.pack(f"<{len(scales)}e", *scales)


def quantize_q4_0(vals: List[float], K: int, N: int) -> Tuple[bytes, bytes]:
    """Row-major `[K, N]` -> `(q4_bytes: [K, N/2] u8, scale_bytes: [K, N/32] f16)`."""
    assert N % 32 == 0
    blocks = N // 32
    packed_cols = N // 2
    qbytes = bytearray(K * packed_cols)
    scales: List[float] = []
    for r in range(K):
        rb = r * N
        pb = r * packed_cols
        for b in range(blocks):
            off = rb + b * 32
            blk = vals[off : off + 32]
            amax = max(abs(x) for x in blk)
            sc = to_f16(amax / 7.0) if amax > 0.0 else 0.0
            scales.append(sc)
            inv = (1.0 / sc) if sc > 0.0 else 0.0
            poff = pb + b * 16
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
                qbytes[poff + p] = u0 | (u1 << 4)
    return bytes(qbytes), struct.pack(f"<{len(scales)}e", *scales)


def gen_lm_head_vals(d_model: int, vocab_size: int, seed: int) -> List[float]:
    """Full-rank LM head with slight positive preference for readable BPE tokens."""
    scale = 0.00025
    vals = []
    for r in range(d_model):
        for c in range(vocab_size):
            i = r * vocab_size + c
            h = splitmix64(i * 17 + seed) & 1023
            v = (h - 511.5) * scale
            if 258 <= c < min(316, vocab_size):
                v *= 2.8
            elif c < 32 or (127 <= c < 258):
                v *= 0.05
            vals.append(v)
    return vals


def export_safetensors(out_dir: str, cfg: Dict[str, int]) -> Tuple[str, str, List[bytes], List[Tuple[int, int, int, int]]]:
    os.makedirs(out_dir, exist_ok=True)
    d_model = cfg["d_model"]
    n_layers = cfg["n_layers"]
    n_kv_heads = cfg["n_kv_heads"]
    head_dim = cfg["head_dim"]
    kv_dim = n_kv_heads * head_dim
    d_ff = cfg["d_ff"]
    vocab_size = cfg["vocab_size"]
    quant_q8 = cfg.get("quant_q8", 0) == 1
    quant_q4 = cfg.get("quant_q4", 0) == 1
    has_qkv_bias = cfg.get("has_qkv_bias", 0) == 1
    tie_emb = cfg.get("tie_word_embeddings", 0) == 1

    vocab, merges = build_bpe_tokenizer(vocab_size)
    tok_path = os.path.join(out_dir, "tokenizer.txt")
    write_tokenizer(tok_path, vocab, merges)

    tensors: List[Tuple[str, str, List[int], bytes]] = []
    emb_vals = gen_f16_vals(vocab_size, d_model, 0.0015, 101)
    tensors.append(("model.embed_tokens.weight", "F16", [vocab_size, d_model], struct.pack(f"<{len(emb_vals)}e", *emb_vals)))

    def append_linear(name: str, K: int, N: int, vals: List[float]):
        if quant_q4:
            qb, sb = quantize_q4_0(vals, K, N)
            tensors.append((f"{name}.q4", "U8", [K, N // 2], qb))
            tensors.append((f"{name}.scale", "F16", [K, N // 32], sb))
        elif quant_q8:
            qb, sb = quantize_q8_0(vals, K, N)
            tensors.append((f"{name}.q8", "U8", [K, N], qb))
            tensors.append((f"{name}.scale", "F16", [K, N // 32], sb))
        else:
            tensors.append((name, "F16", [K, N], struct.pack(f"<{len(vals)}e", *vals)))

    ones_f32 = struct.pack(f"<{d_model}f", *([1.0] * d_model))
    for l in range(n_layers):
        s = 1000 + l * 97
        tensors.append((f"model.layers.{l}.input_layernorm.weight", "F32", [d_model], ones_f32))
        tensors.append((f"model.layers.{l}.post_attention_layernorm.weight", "F32", [d_model], ones_f32))
        if has_qkv_bias:
            bq = gen_f32_vec(d_model, 0.0005, s + 31)
            bk = gen_f32_vec(kv_dim, 0.0005, s + 32)
            bv = gen_f32_vec(kv_dim, 0.0005, s + 33)
            tensors.append((f"model.layers.{l}.self_attn.q_proj.bias", "F32", [d_model], struct.pack(f"<{d_model}f", *bq)))
            tensors.append((f"model.layers.{l}.self_attn.k_proj.bias", "F32", [kv_dim], struct.pack(f"<{kv_dim}f", *bk)))
            tensors.append((f"model.layers.{l}.self_attn.v_proj.bias", "F32", [kv_dim], struct.pack(f"<{kv_dim}f", *bv)))
        append_linear(f"model.layers.{l}.self_attn.q_proj.weight", d_model, d_model, gen_f16_vals(d_model, d_model, 0.00018, s + 1))
        append_linear(f"model.layers.{l}.self_attn.k_proj.weight", d_model, kv_dim, gen_f16_vals(d_model, kv_dim, 0.00018, s + 2))
        append_linear(f"model.layers.{l}.self_attn.v_proj.weight", d_model, kv_dim, gen_f16_vals(d_model, kv_dim, 0.00018, s + 3))
        append_linear(f"model.layers.{l}.self_attn.o_proj.weight", d_model, d_model, gen_f16_vals(d_model, d_model, 0.00018, s + 4))
        append_linear(f"model.layers.{l}.mlp.gate_proj.weight", d_model, d_ff, gen_f16_vals(d_model, d_ff, 0.00015, s + 5))
        append_linear(f"model.layers.{l}.mlp.up_proj.weight", d_model, d_ff, gen_f16_vals(d_model, d_ff, 0.00015, s + 6))
        append_linear(f"model.layers.{l}.mlp.down_proj.weight", d_ff, d_model, gen_f16_vals(d_ff, d_model, 0.00012, s + 7))

    tensors.append(("model.norm.weight", "F32", [d_model], ones_f32))
    if not tie_emb:
        append_linear("lm_head.weight", d_model, vocab_size, gen_lm_head_vals(d_model, vocab_size, 9999))

    header_obj = {
        "__metadata__": {k: str(v) for k, v in cfg.items()},
    }
    offset = 0
    for name, dtype, shape, raw in tensors:
        header_obj[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)

    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment per Safetensors best practice
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    model_path = os.path.join(out_dir, "model.safetensors")
    with open(model_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _, _, _, raw in tensors:
            f.write(raw)

    return model_path, tok_path, vocab, merges


def load_safetensors_py(path: str):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        data = f.read()
    meta = {k: int(v) for k, v in header["__metadata__"].items()}
    weights = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        s, e = info["data_offsets"]
        raw = data[s:e]
        if info["dtype"] == "F16":
            cnt = len(raw) // 2
            weights[name] = list(struct.unpack(f"<{cnt}e", raw))
        elif info["dtype"] == "U8":
            if name.endswith(".q4"):
                weights[name] = list(raw)
            else:
                weights[name] = list(struct.unpack(f"<{len(raw)}b", raw))
        else:
            cnt = len(raw) // 4
            weights[name] = list(struct.unpack(f"<{cnt}f", raw))
    return meta, weights


def run_python_reference(model_path: str, vocab: List[bytes], merges, prompt: str, max_new: int):
    meta, w = load_safetensors_py(model_path)
    d = meta["d_model"]
    L = meta["n_layers"]
    nh = meta["n_heads"]
    nkv = meta["n_kv_heads"]
    hd = meta["head_dim"]
    kvd = nkv * hd
    kvg = nh // nkv
    dff = meta["d_ff"]
    V = meta["vocab_size"]
    log_theta = math.log(float(meta["rope_theta"]))
    rms_eps = meta.get("rms_norm_eps_e6", 10) * 1e-6
    bos = meta["bos_id"]
    eos = meta["eos_id"]
    quant_q8 = meta.get("quant_q8", 0) == 1
    quant_q4 = meta.get("quant_q4", 0) == 1
    has_qkv_bias = meta.get("has_qkv_bias", 0) == 1
    tie_emb = meta.get("tie_word_embeddings", 0) == 1

    prompt_ids = bpe_encode_py(prompt, vocab, merges, bos)
    embed = w["model.embed_tokens.weight"]
    lm_head_tied = None
    if tie_emb:
        lm_head_tied = [0.0] * (d * V)
        for r in range(V):
            for c in range(d):
                lm_head_tied[c * V + r] = embed[r * d + c]

    def rms_norm(row: List[float], gamma: List[float]) -> List[float]:
        sq = sum(v * v for v in row)
        inv = 1.0 / math.sqrt(sq / d + rms_eps)
        return [to_f16(v * inv * g) for v, g in zip(row, gamma)]

    def matvec_f16(a: List[float], mat: List[float], K: int, N: int) -> List[float]:
        out = [0.0] * N
        for k in range(K):
            av = a[k]
            base = k * N
            for j in range(N):
                out[j] += av * mat[base + j]
        return out

    def matvec_q8(a: List[float], q: List[int], sc: List[float], K: int, N: int) -> List[float]:
        out = [0.0] * N
        blocks = N // 32
        for k in range(K):
            av = a[k]
            qbase = k * N
            sbase = k * blocks
            for b in range(blocks):
                av_s = av * sc[sbase + b]
                off = b * 32
                for j in range(32):
                    out[off + j] += float(q[qbase + off + j]) * av_s
        return out

    def matvec_q4(a: List[float], q: List[int], sc: List[float], K: int, N: int) -> List[float]:
        out = [0.0] * N
        blocks = N // 32
        packed_cols = N // 2
        for k in range(K):
            av = a[k]
            qbase = k * packed_cols
            sbase = k * blocks
            for b in range(blocks):
                av_s = av * sc[sbase + b]
                poff = qbase + b * 16
                off = b * 32
                for p in range(16):
                    byte = q[poff + p]
                    q0 = (byte & 0xF) - 8
                    q1 = ((byte >> 4) & 0xF) - 8
                    out[off + 2 * p] += float(q0) * av_s
                    out[off + 2 * p + 1] += float(q1) * av_s
        return out

    def linear(a: List[float], name: str, K: int, N: int) -> List[float]:
        if quant_q4:
            return matvec_q4(a, w[f"{name}.q4"], w[f"{name}.scale"], K, N)
        if quant_q8:
            return matvec_q8(a, w[f"{name}.q8"], w[f"{name}.scale"], K, N)
        return matvec_f16(a, w[name], K, N)

    def rope_row(vec: List[float], pos: int, total_dim: int) -> List[float]:
        out = vec[:]
        half_hd = hd // 2
        heads = total_dim // hd
        for h in range(heads):
            for p in range(half_hd):
                freq = math.exp(-log_theta * (2 * p) / hd)
                th = pos * freq
                cv, sv = math.cos(th), math.sin(th)
                idx = h * hd + 2 * p
                x0, x1 = out[idx], out[idx + 1]
                out[idx] = x0 * cv - x1 * sv
                out[idx + 1] = x0 * sv + x1 * cv
        return out

    k_cache: List[List[List[float]]] = [[] for _ in range(L)]
    v_cache: List[List[List[float]]] = [[] for _ in range(L)]

    def forward_token(tid: int, pos: int) -> List[float]:
        x = [float(embed[tid * d + c]) for c in range(d)]
        scale = 1.0 / math.sqrt(hd)
        for l in range(L):
            xn = rms_norm(x, w[f"model.layers.{l}.input_layernorm.weight"])
            q = linear(xn, f"model.layers.{l}.self_attn.q_proj.weight", d, d)
            k = linear(xn, f"model.layers.{l}.self_attn.k_proj.weight", d, kvd)
            v = linear(xn, f"model.layers.{l}.self_attn.v_proj.weight", d, kvd)
            if has_qkv_bias:
                q = [a + b for a, b in zip(q, w[f"model.layers.{l}.self_attn.q_proj.bias"])]
                k = [a + b for a, b in zip(k, w[f"model.layers.{l}.self_attn.k_proj.bias"])]
                v = [a + b for a, b in zip(v, w[f"model.layers.{l}.self_attn.v_proj.bias"])]
            q = rope_row(q, pos, d)
            k = rope_row(k, pos, kvd)
            k_cache[l].append(k)
            v_cache[l].append(v)

            attn_f16 = [0.0] * d
            for h in range(nh):
                kvh = h // kvg
                sc = []
                for kp in range(pos + 1):
                    dot = sum(q[h * hd + i] * k_cache[l][kp][kvh * hd + i] for i in range(hd))
                    sc.append(dot * scale)
                mx = max(sc)
                ex = [math.exp(s - mx) for s in sc]
                den = sum(ex)
                sm = [e / den for e in ex]
                for i in range(hd):
                    acc = sum(sm[kp] * v_cache[l][kp][kvh * hd + i] for kp in range(pos + 1))
                    attn_f16[h * hd + i] = to_f16(acc)

            proj = linear(attn_f16, f"model.layers.{l}.self_attn.o_proj.weight", d, d)
            x = [a + b for a, b in zip(x, proj)]

            xn2 = rms_norm(x, w[f"model.layers.{l}.post_attention_layernorm.weight"])
            g = linear(xn2, f"model.layers.{l}.mlp.gate_proj.weight", d, dff)
            u = linear(xn2, f"model.layers.{l}.mlp.up_proj.weight", d, dff)
            ffn = [to_f16((gv / (1.0 + math.exp(-gv))) * uv) for gv, uv in zip(g, u)]
            down = linear(ffn, f"model.layers.{l}.mlp.down_proj.weight", dff, d)
            x = [a + b for a, b in zip(x, down)]

        xf = rms_norm(x, w["model.norm.weight"])
        if tie_emb:
            return matvec_f16(xf, lm_head_tied, d, V)
        return linear(xf, "lm_head.weight", d, V)

    logits = None
    for pos, tid in enumerate(prompt_ids):
        logits = forward_token(tid, pos)

    gen_ids = []
    cur_pos = len(prompt_ids)
    for _ in range(max_new):
        nxt = max(range(V), key=lambda i: logits[i])
        gen_ids.append(nxt)
        if nxt == eos or len(gen_ids) >= max_new:
            break
        logits = forward_token(nxt, cur_pos)
        cur_pos += 1

    gen_text = b"".join(vocab[i] for i in gen_ids).decode("utf-8", errors="replace")
    return prompt_ids, gen_ids, gen_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", choices=["tiny", "medium"], default="tiny")
    ap.add_argument("--quant", choices=["f16", "q8_0", "q4_0"], default="f16")
    ap.add_argument("--qkv-bias", action="store_true")
    ap.add_argument("--tie-embeddings", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--prompt", default="Hello Zelo Metal 4 GPU!")
    ap.add_argument("--max-new", type=int, default=8)
    args = ap.parse_args()

    if args.preset == "tiny":
        cfg = {
            "d_model": 128,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "head_dim": 32,
            "d_ff": 256,
            "vocab_size": 320,
            "rope_theta": 10000,
            "rms_norm_eps_e6": 10,
            "bos_id": 256,
            "eos_id": 257,
            "quant_q8": 1 if args.quant == "q8_0" else 0,
            "quant_q4": 1 if args.quant == "q4_0" else 0,
            "has_qkv_bias": 1 if args.qkv_bias else 0,
            "tie_word_embeddings": 1 if args.tie_embeddings else 0,
        }
    else:
        cfg = {
            "d_model": 512,
            "n_layers": 4,
            "n_heads": 8,
            "n_kv_heads": 4,
            "head_dim": 64,
            "d_ff": 1536,
            "vocab_size": 1024,
            "rope_theta": 1000000,
            "rms_norm_eps_e6": 10,
            "bos_id": 256,
            "eos_id": 257,
            "quant_q8": 1 if args.quant == "q8_0" else 0,
            "quant_q4": 1 if args.quant == "q4_0" else 0,
            "has_qkv_bias": 1 if args.qkv_bias else 0,
            "tie_word_embeddings": 1 if args.tie_embeddings else 0,
        }

    model_path, tok_path, vocab, merges = export_safetensors(args.out, cfg)
    sz_kb = os.path.getsize(model_path) / 1024.0
    print(f"exported {model_path} ({sz_kb:.1f} KiB) + {tok_path} ({len(vocab)} tokens, {len(merges)} BPE merges)")

    if args.verify:
        pids, gids, gtext = run_python_reference(model_path, vocab, merges, args.prompt, args.max_new)
        print(f"py_prompt_ids=[{','.join(map(str, pids))}]")
        print(f"py_gen_ids=[{','.join(map(str, gids))}]")
        print(f"py_gen_text={gtext}")


if __name__ == "__main__":
    main()
