#!/usr/bin/env python3
"""Talk to a Smallbite-compressed char GPT.

Smallbite format v1 (own implementation, LittleBit-style idea):
each large Linear weight W [m, n] is stored as

    W ~= A @ B.T + group_scale[row, col_group] * sign(residual)

where A [m, r] and B [n, r] are bf16 low-rank SVD factors
(r = min(m, n) // 16 unless stated otherwise), the residual sign
matrix is packed at 1 bit per weight, and one bf16 scale is stored
per row per 64-column group. Embeddings, LayerNorms, biases and the
LM head are stored plain bf16. The binary file is:

    magic line, uint64 little-endian header length, JSON header,
    then the payload parts at the offsets named in the header.

The loader validates magic, format, entry/part shapes, dtypes,
offsets, exact file size, the sidecar vocab/config, and (unless
--no-hash) the artifact SHA-256 recorded in sidecar.json. A
truncated download fails loudly instead of loading garbage.

Usage:
    python talk_smallbite.py .                  # 4 story prompts, greedy
    python talk_smallbite.py . --interactive    # type your own starters
    python talk_smallbite.py . --temp 0.8 --top-k 40
    python talk_smallbite.py --self-test        # tiny round-trip proof

Device: CUDA if available (fp16; the ~170M model needs well under
1 GB VRAM), else CPU fp32 (~0.7 GB RAM).
Greedy is the default because that is what the Kaggle report uses;
sampling often reads better if an undertrained model loops.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import struct
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

MAGIC = b"SMALLBITE1\n"
FORMAT = "smallbite-v1"
PROMPTS = ["Once upon a time", "The little dog",
           "The Earth is", "Water is made of"]
COMPRESSED_LINEARS = ("attn_qkv", "attn_out", "mlp_fc1", "mlp_fc2")


class Block(nn.Module):
    def __init__(self, d_model, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn_qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp_fc1 = nn.Linear(d_model, 4 * d_model)
        self.mlp_fc2 = nn.Linear(4 * d_model, d_model)
        self.n_head = n_head
        self.d_model = d_model

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.attn_qkv(h)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.attn_out(att)
        x = x + self.mlp_fc2(F.gelu(self.mlp_fc1(self.ln2(x))))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_layer, n_head, block_size=128):
        super().__init__()
        self.block_size = block_size
        self.gradient_checkpointing = False
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(
            torch.arange(T, device=idx.device))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and \
                    torch.is_grad_enabled():
                x = grad_checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def bf16_round_tensor(tensor):
    """Round fp32 values to bf16 precision, returned as fp32."""
    return tensor.detach().to(torch.bfloat16).float()


def compress_matrix(weight, rank=None, group_size=64):
    """SVD low-rank + grouped 1-bit residual for one weight matrix.

    Returns a dict whose A/B/scales are already bf16-rounded (so the
    in-memory compressed model is exactly what the artifact stores,
    before any scale fine-tune) and whose sign is an int8 +/-1 tensor.
    """
    if weight.ndim != 2:
        raise ValueError(f"compress_matrix needs 2D weight, got {weight.shape}")
    m, n = weight.shape
    if rank is None:
        rank = max(1, min(m, n) // 16)
    rank = max(1, min(int(rank), m, n))
    group_size = int(group_size)
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    w = weight.detach().float()
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    root = torch.sqrt(s[:rank].clamp(min=0))
    a = bf16_round_tensor(u[:, :rank] * root.unsqueeze(0))
    b = bf16_round_tensor(vh[:rank, :].t() * root.unsqueeze(0))
    residual = w - a @ b.t()
    groups = math.ceil(n / group_size)
    padded = F.pad(residual, (0, groups * group_size - n))
    grouped = padded.view(m, groups, group_size)
    scales = grouped.abs().mean(dim=2).clamp(min=1e-8)
    scales = bf16_round_tensor(scales)
    sign = torch.where(residual >= 0, 1, -1).to(torch.int8)
    return {"a": a, "b": b, "sign": sign, "scales": scales,
            "rank": rank, "group_size": group_size, "shape": [m, n]}


def decompress_parts(a, b, sign, scales, group_size):
    """Rebuild W [m, n] fp32 from compressed parts."""
    m, n = sign.shape
    groups = scales.shape[1]
    if scales.shape != (m, groups) or groups != math.ceil(n / group_size):
        raise ValueError(
            f"scale shape {list(scales.shape)} does not fit sign {list(sign.shape)}")
    expanded = scales.repeat_interleave(group_size, dim=1)[:, :n]
    return a.float() @ b.float().t() + expanded.float() * sign.float()


class SmallbiteLinear(nn.Module):
    """Linear stored as low-rank factors + grouped sign residual.

    Only log_scales is meant to train in the scale-only fine-tune;
    A/B/sign are buffers and the bias is frozen by the caller.
    """

    def __init__(self, compressed, bias=None):
        super().__init__()
        self.register_buffer("a", compressed["a"].float().contiguous())
        self.register_buffer("b", compressed["b"].float().contiguous())
        self.register_buffer("sign", compressed["sign"].to(torch.int8).contiguous())
        scales = compressed["scales"].float().clamp(min=1e-8)
        self.log_scales = nn.Parameter(torch.log(scales))
        self.rank = int(compressed["rank"])
        self.group_size = int(compressed["group_size"])
        self.in_features = int(compressed["shape"][1])
        self.out_features = int(compressed["shape"][0])
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float().clone())
        else:
            self.register_parameter("bias", None)

    @property
    def scales(self):
        return torch.exp(self.log_scales)

    def decompress_weight(self):
        return decompress_parts(
            self.a, self.b, self.sign, self.scales, self.group_size)

    def forward(self, x):
        # Low-rank part: x @ (A B.T).T = (x @ B) @ A.T
        out = (x @ self.b.to(x.dtype)) @ self.a.t().to(x.dtype)
        # Residual part, grouped so scale gradients stay exact:
        # out[m] += sum_g scale[m, g] * sum_{j in g} sign[m, j] * x[j]
        groups = self.scales.shape[1]
        padded_n = groups * self.group_size
        x_pad = F.pad(x, (0, padded_n - self.in_features)) \
            if padded_n != self.in_features else x
        x_grouped = x_pad.view(*x.shape[:-1], groups, self.group_size)
        sign_grouped = self.sign.view(
            self.out_features, groups, self.group_size).to(x.dtype)
        grouped_dot = torch.einsum(
            "...ig,mig->...mi", x_grouped, sign_grouped)
        out = out + (grouped_dot * self.scales.to(x.dtype)).sum(dim=-1)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out


def compressed_bytes_for_shape(shape, rank, group_size):
    m, n = shape
    groups = math.ceil(n / group_size)
    return {
        "factors_bf16": (m + n) * rank * 2,
        "sign_packed": math.ceil(m * n / 8),
        "scales_bf16": m * groups * 2,
    }


def compress_model(model, group_size=64, rank_divisor=16):
    """Replace every block Linear with SmallbiteLinear, in place.

    Returns a per-matrix report. Embeddings, LayerNorms, biases and
    the LM head stay plain (stored bf16 in the artifact).
    """
    report = []
    for bi, block in enumerate(model.blocks):
        for name in COMPRESSED_LINEARS:
            linear = getattr(block, name)
            if not isinstance(linear, nn.Linear):
                raise TypeError(f"blocks.{bi}.{name} is not nn.Linear")
            weight = linear.weight.detach()
            rank = max(1, min(weight.shape) // int(rank_divisor))
            compressed = compress_matrix(
                weight, rank=rank, group_size=group_size)
            rebuilt = decompress_parts(
                compressed["a"], compressed["b"], compressed["sign"],
                compressed["scales"], group_size)
            rel_err = float(
                (rebuilt - weight.float()).norm() /
                weight.float().norm().clamp(min=1e-12))
            parts = compressed_bytes_for_shape(
                list(weight.shape), rank, group_size)
            total = sum(parts.values())
            report.append({
                "name": f"blocks.{bi}.{name}.weight",
                "shape": list(weight.shape),
                "rank": rank,
                "group_size": group_size,
                "relative_frobenius_error": round(rel_err, 6),
                "compressed_bytes": total,
                "bf16_bytes": int(weight.numel() * 2),
                "bits_per_weight": round(total * 8 / weight.numel(), 4),
                "parts_bytes": parts,
            })
            bias = linear.bias.detach() if linear.bias is not None else None
            setattr(block, name, SmallbiteLinear(compressed, bias=bias))
    return report


def _bf16_bits_numpy(tensor):
    arr = tensor.detach().cpu().contiguous().numpy().astype(np.float32)
    bits = arr.view(np.uint32).copy()
    bits += np.uint32(0x7FFF)
    bits += (arr.view(np.uint32) >> np.uint32(16)) & np.uint32(1)
    bits >>= np.uint32(16)
    return bits.astype("<u2")


def _bf16_from_bits_numpy(bits, shape):
    fp32 = (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return torch.from_numpy(np.array(fp32, copy=True)).reshape(shape)


def save_artifact(artifact_dir, model, sidecar):
    """Write model.smallbite + sidecar.json; return (bytes, sha256)."""
    os.makedirs(artifact_dir, exist_ok=True)
    compressed_names = set()
    excluded_names = set()
    entries = []
    payload_parts = []
    offset = 0

    def add_part(entry, part_name, dtype, shape, data):
        nonlocal offset
        entry["parts"][part_name] = {
            "dtype": dtype, "shape": list(shape),
            "offset": offset, "bytes": len(data),
        }
        payload_parts.append(data)
        offset += len(data)

    for name, module in model.named_modules():
        if isinstance(module, SmallbiteLinear):
            weight_name = name + ".weight"
            compressed_names.add(weight_name)
            excluded_names.update(
                name + suffix for suffix in (".a", ".b", ".sign", ".log_scales"))
            entry = {
                "name": weight_name, "kind": "smallbite",
                "shape": [module.out_features, module.in_features],
                "rank": module.rank, "group_size": module.group_size,
                "parts": {},
            }
            add_part(entry, "a", "bfloat16", list(module.a.shape),
                     _bf16_bits_numpy(module.a).tobytes(order="C"))
            add_part(entry, "b", "bfloat16", list(module.b.shape),
                     _bf16_bits_numpy(module.b).tobytes(order="C"))
            sign_bits = (module.sign.detach().cpu().numpy() > 0).ravel()
            add_part(entry, "sign", "packed_bits", list(module.sign.shape),
                     np.packbits(sign_bits).tobytes(order="C"))
            scales = bf16_round_tensor(module.scales)
            add_part(entry, "scales", "bfloat16", list(scales.shape),
                     _bf16_bits_numpy(scales).tobytes(order="C"))
            entries.append(entry)

    for name, tensor in model.state_dict().items():
        if name in compressed_names or name in excluded_names:
            continue
        entry = {"name": name, "kind": "plain_bf16",
                 "shape": list(tensor.shape), "parts": {}}
        add_part(entry, "data", "bfloat16", list(tensor.shape),
                 _bf16_bits_numpy(tensor).tobytes(order="C"))
        entries.append(entry)

    header = {"format": FORMAT, "entries": entries}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    model_path = os.path.join(artifact_dir, "model.smallbite")
    digest = hashlib.sha256()
    with open(model_path, "wb") as f:
        for chunk in [MAGIC, struct.pack("<Q", len(header_bytes)),
                      header_bytes] + payload_parts:
            f.write(chunk)
            digest.update(chunk)
    artifact_bytes = os.path.getsize(model_path)
    sidecar = dict(sidecar)
    sidecar["format"] = FORMAT
    sidecar["artifact_file"] = "model.smallbite"
    sidecar["artifact_bytes"] = artifact_bytes
    sidecar["artifact_sha256"] = digest.hexdigest()
    with open(os.path.join(artifact_dir, "sidecar.json"), "w") as f:
        json.dump(sidecar, f, indent=2)
    return artifact_bytes, digest.hexdigest()


class ArtifactReader:
    def __init__(self, model_path):
        self.model_path = model_path
        with open(model_path, "rb") as f:
            magic = f.readline()
            if magic != MAGIC:
                raise ValueError(f"{model_path}: bad magic {magic!r}")
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"{model_path}: truncated header length")
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > 16 * 1024 * 1024:
                raise ValueError(f"{model_path}: implausible header length {header_len}")
            header_bytes = f.read(header_len)
            if len(header_bytes) != header_len:
                raise ValueError(f"{model_path}: truncated header")
            self.payload_offset = f.tell()
        try:
            self.header = json.loads(header_bytes.decode("utf-8"))
        except Exception as e:
            raise ValueError(f"{model_path}: invalid JSON header: {e}") from e
        if self.header.get("format") != FORMAT:
            raise ValueError(
                f"{model_path}: unsupported format {self.header.get('format')!r}")
        entries = self.header.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{model_path}: header has no entries")
        seen = set()
        expected_offset = 0
        for entry in entries:
            name = entry.get("name")
            if not isinstance(name, str) or not name or name in seen:
                raise ValueError(f"{model_path}: bad/duplicate entry {name!r}")
            seen.add(name)
            if entry.get("kind") not in ("smallbite", "plain_bf16"):
                raise ValueError(f"{model_path}: entry {name} bad kind")
            parts = entry.get("parts")
            if not isinstance(parts, dict) or not parts:
                raise ValueError(f"{model_path}: entry {name} has no parts")
            for part_name, part in parts.items():
                if part.get("offset") != expected_offset:
                    raise ValueError(
                        f"{model_path}: {name}.{part_name} offset "
                        f"{part.get('offset')} != expected {expected_offset}")
                nbytes = part.get("bytes")
                if not isinstance(nbytes, int) or nbytes < 0:
                    raise ValueError(f"{model_path}: {name}.{part_name} bad bytes")
                shape = part.get("shape")
                if not isinstance(shape, list) or any(
                        isinstance(v, bool) or not isinstance(v, int) or v < 0
                        for v in shape):
                    raise ValueError(f"{model_path}: {name}.{part_name} bad shape")
                count = math.prod(shape) if shape else 1
                if part.get("dtype") == "bfloat16":
                    expected = count * 2
                elif part.get("dtype") == "packed_bits":
                    expected = math.ceil(count / 8)
                else:
                    raise ValueError(
                        f"{model_path}: {name}.{part_name} bad dtype {part.get('dtype')!r}")
                if nbytes != expected:
                    raise ValueError(
                        f"{model_path}: {name}.{part_name} bytes {nbytes} "
                        f"!= expected {expected} for shape {shape}")
                expected_offset += nbytes
        self.payload_bytes = expected_offset
        actual = os.path.getsize(model_path)
        expected_size = self.payload_offset + self.payload_bytes
        if actual != expected_size:
            raise ValueError(
                f"{model_path}: size {actual} != expected {expected_size} "
                "(truncated or padded download?)")
        self.entries = {e["name"]: e for e in entries}

    def read_part(self, entry, part_name):
        part = entry["parts"][part_name]
        with open(self.model_path, "rb") as f:
            f.seek(self.payload_offset + part["offset"])
            data = f.read(part["bytes"])
        if len(data) != part["bytes"]:
            raise ValueError(f"{self.model_path}: short read on {entry['name']}.{part_name}")
        shape = part["shape"]
        if part["dtype"] == "bfloat16":
            bits = np.frombuffer(data, dtype="<u2")
            return _bf16_from_bits_numpy(bits, shape)
        count = math.prod(shape) if shape else 1
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:count]
        sign = np.where(bits > 0, 1, -1).astype(np.int8)
        return torch.from_numpy(sign.copy()).reshape(shape)


def resolve_artifact(path):
    if os.path.isdir(path):
        return (os.path.join(path, "model.smallbite"),
                os.path.join(path, "sidecar.json"))
    return path, os.path.join(os.path.dirname(os.path.abspath(path)),
                              "sidecar.json")


def load_model(path, device="cpu", dtype=torch.float32, verify_hash=True):
    model_path, sidecar_path = resolve_artifact(path)
    with open(sidecar_path) as f:
        sidecar = json.load(f)
    if sidecar.get("format") != FORMAT:
        raise ValueError(f"{sidecar_path}: format {sidecar.get('format')!r} != {FORMAT!r}")
    if verify_hash and sidecar.get("artifact_sha256"):
        digest = hashlib.sha256()
        with open(model_path, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != sidecar["artifact_sha256"]:
            raise ValueError(f"{model_path}: SHA-256 mismatch (corrupt download?)")
    if sidecar.get("artifact_bytes") not in (None, os.path.getsize(model_path)):
        raise ValueError(f"{model_path}: size does not match sidecar artifact_bytes")
    cfg = sidecar["config"]
    vocab = sidecar["vocab"]
    if not isinstance(vocab, str) or not vocab:
        raise ValueError("sidecar vocab must be a non-empty string")
    model = TinyGPT(len(vocab), cfg["d_model"], cfg["n_layer"],
                    cfg["n_head"], block_size=cfg["block"])
    reader = ArtifactReader(model_path)
    expected = set(model.state_dict().keys())
    if set(reader.entries.keys()) != expected:
        raise ValueError(
            f"artifact tensors != model tensors; missing "
            f"{sorted(expected - set(reader.entries))[:5]}, extra "
            f"{sorted(set(reader.entries) - expected)[:5]}")
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    for name, entry in reader.entries.items():
        target = params.get(name, buffers.get(name))
        if target is None:
            raise ValueError(f"artifact tensor {name} has no model home")
        if list(target.shape) != entry["shape"]:
            raise ValueError(
                f"{name}: artifact shape {entry['shape']} != model {list(target.shape)}")
        if entry["kind"] == "plain_bf16":
            tensor = reader.read_part(entry, "data")
        else:
            tensor = decompress_parts(
                reader.read_part(entry, "a"),
                reader.read_part(entry, "b"),
                reader.read_part(entry, "sign"),
                reader.read_part(entry, "scales"),
                int(entry["group_size"]))
        target.data = tensor.to(device=device, dtype=dtype)
    model = model.to(device=device, dtype=dtype)
    model.eval()
    print(f"loaded Smallbite step {sidecar.get('source_global_step')} | "
          f"vocab {len(vocab)} chars | {device} {str(dtype).split('.')[-1]} | "
          f"artifact {os.path.getsize(model_path)/1e6:.1f} MB")
    return model, vocab, cfg["block"], sidecar


@torch.no_grad()
def generate(model, vocab, block, prompt, max_new=200, temp=0.0,
             top_k=0, seed=None):
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in prompt if c in stoi]
    dropped = [c for c in prompt if c not in stoi]
    if dropped:
        print(f"(note: {dropped!r} not in vocab, skipped)", file=sys.stderr)
    if not ids:
        return ""
    device = next(model.parameters()).device
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device).manual_seed(seed)
    for _ in range(max_new):
        logits = model(idx[:, -block:])[0][0, -1].float()
        if temp and temp > 0:
            logits = logits / temp
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, 1, generator=gen)
        else:
            next_id = torch.argmax(logits, keepdim=True)
        idx = torch.cat([idx, next_id.view(1, 1)], dim=1)
    return "".join(vocab[i] for i in idx[0].tolist())


def self_test():
    """Tiny model -> compress -> artifact -> reload; logits must match
    the decompressed reference exactly (diff 0.0)."""
    torch.manual_seed(0)
    vocab = " abcdefghijklmnopqrstuvwxyz.,'\n"
    cfg = {"d_model": 64, "n_layer": 2, "n_head": 4, "block": 16,
           "batch": 4}
    model = TinyGPT(len(vocab), cfg["d_model"], cfg["n_layer"],
                    cfg["n_head"], block_size=cfg["block"])
    report = compress_model(model, group_size=16, rank_divisor=16)
    # Reference: plain model holding exactly the decompressed weights
    # and bf16-rounded plain tensors the artifact stores.
    ref = TinyGPT(len(vocab), cfg["d_model"], cfg["n_layer"],
                  cfg["n_head"], block_size=cfg["block"])
    ref_params = dict(ref.named_parameters())
    compressed_names = set()
    excluded_names = set()
    for name, module in model.named_modules():
        if isinstance(module, SmallbiteLinear):
            weight_name = name + ".weight"
            compressed_names.add(weight_name)
            excluded_names.update(
                name + suffix for suffix in (".a", ".b", ".sign", ".log_scales"))
            scales = bf16_round_tensor(module.scales)
            ref_params[weight_name].data = decompress_parts(
                module.a, module.b, module.sign, scales,
                module.group_size)
    for name, tensor in model.state_dict().items():
        if name in compressed_names or name in excluded_names:
            continue
        ref_params[name].data = bf16_round_tensor(tensor)
    ref.eval()
    with tempfile.TemporaryDirectory() as tmp:
        artifact_bytes, _ = save_artifact(tmp, model, {
            "config": cfg, "vocab": vocab, "source_global_step": 7,
            "compression": {"rank_rule": "min(m,n)//16", "group_size": 16},
        })
        loaded, loaded_vocab, block, _ = load_model(
            tmp, "cpu", torch.float32)
        assert loaded_vocab == vocab and block == cfg["block"]
        idx = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.no_grad():
            diff = (loaded(idx)[0] - ref(idx)[0]).abs().max().item()
        text = generate(loaded, vocab, block, "the cat", max_new=30)
        sampled = generate(loaded, vocab, block, "the cat", max_new=30,
                           temp=0.8, top_k=10, seed=1)
        # A truncated artifact must fail loudly.
        trunc_dir = os.path.join(tmp, "trunc")
        os.makedirs(trunc_dir)
        with open(os.path.join(tmp, "model.smallbite"), "rb") as src, \
                open(os.path.join(trunc_dir, "model.smallbite"), "wb") as dst:
            dst.write(src.read()[:-10])
        copy_sidecar = json.load(open(os.path.join(tmp, "sidecar.json")))
        with open(os.path.join(trunc_dir, "sidecar.json"), "w") as f:
            json.dump(copy_sidecar, f)
        try:
            load_model(trunc_dir, "cpu", torch.float32, verify_hash=False)
            raise AssertionError("truncated artifact loaded without error")
        except ValueError:
            pass
    print(f"self-test: {len(report)} matrices compressed | "
          f"artifact {artifact_bytes:,} bytes")
    print(f"self-test: max logit diff vs decompressed reference = {diff}")
    print(f"self-test greedy sample: {text!r}")
    print(f"self-test sampled sample: {sampled!r}")
    assert diff == 0.0, "round-trip is not exact"
    print("self-test PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("artifact", nargs="?",
                    help="folder with model.smallbite + sidecar.json")
    ap.add_argument("--prompt", help="single story starter")
    ap.add_argument("--interactive", action="store_true",
                    help="type starters, empty line quits")
    ap.add_argument("--chars", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.0,
                    help="0 = greedy; 0.7-0.9 samples")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    ap.add_argument("--no-hash", action="store_true",
                    help="skip SHA-256 verification of the artifact")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.artifact:
        ap.error("give the artifact folder (or --self-test)")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    model, vocab, block, _ = load_model(
        args.artifact, device, dtype, verify_hash=not args.no_hash)

    def run(prompt):
        print(f"\n--- {prompt!r} ---")
        print(generate(model, vocab, block, prompt, max_new=args.chars,
                       temp=args.temp, top_k=args.top_k, seed=args.seed))

    if args.interactive:
        print("Type a starter (empty line quits). Char-level "
              "TinyStories + Simple Wikipedia model: simple text, not chat.")
        while True:
            try:
                prompt = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not prompt:
                break
            run(prompt)
    elif args.prompt:
        run(args.prompt)
    else:
        for prompt in PROMPTS:
            run(prompt)


if __name__ == "__main__":
    main()
