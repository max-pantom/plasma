enable f16;

// Qwen2/Qwen3 NeoX RoPE + f16 KV cache write (q stays f32; cache_k/cache_v stored as f16).
struct Params {
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    position: u32,
    tokens: u32,
    theta: f32,
}

@group(0) @binding(0) var<storage, read_write> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> cache_k: array<f16>;
@group(0) @binding(4) var<storage, read_write> cache_v: array<f16>;
@group(0) @binding(5) var<uniform> p: Params;

fn rotate(a: f32, b: f32, angle: f32) -> vec2<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec2<f32>(a * c - b * s, b * c + a * s);
}

fn to_f16(x: f32) -> f16 {
    return f16(clamp(x, -65504.0, 65504.0));
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let head = g.y;
    let token = g.z;
    let i = g.x;
    if (token >= p.tokens || head >= p.q_heads || i >= p.head_dim) { return; }
    let half_dim = p.rotary_dim / 2u;
    let pos = p.position + token;
    let q_index = (token * p.q_heads + head) * p.head_dim + i;
    if (i < half_dim) {
        let angle = f32(pos) * pow(p.theta, -f32(2u * i) / f32(p.rotary_dim));
        let pair = rotate(q[q_index], q[q_index + half_dim], angle);
        q[q_index] = pair.x;
        q[q_index + half_dim] = pair.y;
        if (head < p.kv_heads) {
            let src = (token * p.kv_heads + head) * p.head_dim + i;
            let dst = (pos * p.kv_heads + head) * p.head_dim + i;
            let key = rotate(k[src], k[src + half_dim], angle);
            cache_k[dst] = to_f16(key.x);
            cache_k[dst + half_dim] = to_f16(key.y);
        }
    }
    if (head < p.kv_heads) {
        let src = (token * p.kv_heads + head) * p.head_dim + i;
        let dst = (pos * p.kv_heads + head) * p.head_dim + i;
        if (i >= p.rotary_dim) { cache_k[dst] = to_f16(k[src]); }
        cache_v[dst] = to_f16(v[src]);
    }
}
