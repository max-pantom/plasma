"""The answer key's model: SmolLM2 (llama architecture) in NumPy F32, from the weights in the Q4_0 GGUF. No engine code, no
engine output. Block formats: Q4_0 (embedding excluded), Q4_1 (some ffn_down), Q8_0 (token_embd), F32 (norms).
llama.cpp's converter stores Q and K so that RoPE rotates adjacent elements (2i, 2i + 1)."""
import numpy as np

import gguf_read

F = np.float32


def decode(ty, raw):
    """raw: (blocks, bytes per block) uint8 -> (blocks, 32) float32, element order as ggml's to_float."""
    def f16(a):
        return a.copy().view("<f2").astype(F)

    if ty == 8:
        return f16(raw[:, :2]) * raw[:, 2:].view(np.int8).astype(F)
    nibbles = raw[:, -16:]
    q = np.concatenate((nibbles & 15, nibbles >> 4), axis=1).astype(F)
    if ty == 2:
        return f16(raw[:, :2]) * (q - F(8))
    if ty == 3:
        return f16(raw[:, :2]) * q + f16(raw[:, 2:4])
    raise ValueError(ty)


UNIT = {2: 18, 3: 20, 8: 34}


class Model:
    def __init__(self, path):
        self.meta, tensors = gguf_read.read(path)
        assert self.meta["general.architecture"] == b"llama"
        data = np.memmap(path, mode="r", dtype=np.uint8)
        self.w = {}
        self.types = {}
        for name, ty, dims, offset in tensors:
            width, rows = dims[0], dims[1] if len(dims) > 1 else 1
            self.types[name] = ty
            if ty == 0:
                value = np.frombuffer(data, "<f4", width * rows, offset).copy()
            else:
                count = width * rows // 32
                raw = data[offset:offset + count * UNIT[ty]].reshape(count, UNIT[ty])
                value = np.empty((count, 32), F)
                for at in range(0, count, 65536):
                    value[at:at + 65536] = decode(ty, raw[at:at + 65536])
            self.w[name] = value.reshape(-1) if len(dims) == 1 else value.reshape(rows, width)
        m = self.meta
        self.layers = m["llama.block_count"]
        self.n_embd = m["llama.embedding_length"]
        self.heads = m["llama.attention.head_count"]
        self.kv_heads = m["llama.attention.head_count_kv"]
        self.head_dim = self.n_embd // self.heads
        self.base = float(m["llama.rope.freq_base"])
        self.eps = F(m["llama.attention.layer_norm_rms_epsilon"])
        assert "output.weight" not in self.w

    def cache(self, size):
        return np.empty((self.layers, 2, self.kv_heads, size, self.head_dim), F)

    def rms(self, x, weight):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.eps) * weight

    def forward(self, ids, kv, offset):
        """Feeds `ids` after `offset` cached tokens; returns the logits after the last one."""
        n, end, hd = len(ids), offset + len(ids), self.head_dim
        w = self.w
        freq = self.base ** (-np.arange(0, hd, 2) / hd)
        angle = (np.arange(offset, end)[:, None] * freq).astype(F)
        cos, sin = np.cos(angle), np.sin(angle)

        def rotate(y):
            a, b = y[..., 0::2], y[..., 1::2]
            out = np.empty_like(y)
            out[..., 0::2] = a * cos - b * sin
            out[..., 1::2] = b * cos + a * sin
            return out

        x = w["token_embd.weight"][ids]
        hidden = np.arange(end) > np.arange(offset, end)[:, None]
        for i in range(self.layers):
            p = f"blk.{i}."
            h = self.rms(x, w[p + "attn_norm.weight"])

            def project(part, heads):
                return (h @ w[p + f"attn_{part}.weight"].T).reshape(n, heads, hd).transpose(1, 0, 2)

            q = rotate(project("q", self.heads))
            kv[i, 0][:, offset:end] = rotate(project("k", self.kv_heads))
            kv[i, 1][:, offset:end] = project("v", self.kv_heads)
            group = self.heads // self.kv_heads
            k = np.repeat(kv[i, 0][:, :end], group, axis=0)
            v = np.repeat(kv[i, 1][:, :end], group, axis=0)
            score = q @ k.transpose(0, 2, 1) * F(1 / np.sqrt(hd))
            score[:, hidden] = -np.inf
            prob = np.exp(score - score.max(-1, keepdims=True))
            att = (prob / prob.sum(-1, keepdims=True)) @ v
            x = x + att.transpose(1, 0, 2).reshape(n, self.n_embd) @ w[p + "attn_output.weight"].T
            h = self.rms(x, w[p + "ffn_norm.weight"])
            gate = h @ w[p + "ffn_gate.weight"].T
            x = x + ((gate / (1 + np.exp(-gate))) * (h @ w[p + "ffn_up.weight"].T)) @ w[p + "ffn_down.weight"].T
        logits = self.rms(x[-1:], w["output_norm.weight"])[0] @ w["token_embd.weight"].T
        assert logits.dtype == F and np.isfinite(logits).all()
        return logits
