// llama.cpp stores `llama` weights so that RoPE rotates adjacent elements (2i, 2i + 1) within each head.
// Otherwise the same as rope_cache.wgsl.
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
@group(0) @binding(3) var<storage, read_write> cache_k: array<f32>;
@group(0) @binding(4) var<storage, read_write> cache_v: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

fn rotate(a: f32, b: f32, angle: f32) -> vec2<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec2<f32>(a * c - b * s, b * c + a * s);
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let head = g.y;
    let token = g.z;
    let i = g.x;
    if (token >= p.tokens || head >= p.q_heads || i >= p.head_dim) { return; }
    let pos = p.position + token;
    let q_index = (token * p.q_heads + head) * p.head_dim + i;
    // The invocation of the even element rotates the pair.
    if (i < p.rotary_dim && i % 2u == 0u) {
        let angle = f32(pos) * pow(p.theta, -f32(i) / f32(p.rotary_dim));
        let pair = rotate(q[q_index], q[q_index + 1u], angle);
        q[q_index] = pair.x;
        q[q_index + 1u] = pair.y;
        if (head < p.kv_heads) {
            let src = (token * p.kv_heads + head) * p.head_dim + i;
            let dst = (pos * p.kv_heads + head) * p.head_dim + i;
            let key = rotate(k[src], k[src + 1u], angle);
            cache_k[dst] = key.x;
            cache_k[dst + 1u] = key.y;
        }
    }
    if (head < p.kv_heads) {
        let src = (token * p.kv_heads + head) * p.head_dim + i;
        let dst = (pos * p.kv_heads + head) * p.head_dim + i;
        if (i >= p.rotary_dim) { cache_k[dst] = k[src]; }
        cache_v[dst] = v[src];
    }
}
