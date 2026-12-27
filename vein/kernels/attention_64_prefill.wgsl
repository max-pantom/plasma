struct Params {
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    position: u32,
    scale: f32,
    tokens: u32,
}

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> cache_k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cache_v: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: Params;

// Portable tiled GQA prefill attention for head_dim = 64.
// Each workgroup computes 16 (token, q_head) queries sharing a single KV head,
// loading K and V in 16-position workgroup tiles (8 threads x 8 rows, 2 queries/row).
var<workgroup> sK: array<vec4<f32>, 256>;
var<workgroup> sV: array<vec4<f32>, 256>;
var<workgroup> sDot: array<vec4<f32>, 128>;

@compute @workgroup_size(8, 8)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let kv_head = group.x;
    let gqa = p.q_heads / p.kv_heads;
    let total_q = p.tokens * gqa;
    let first_q = group.y * 16u;
    let last_q = min(first_q + 15u, total_q - 1u);
    let min_pos = p.position + (first_q / gqa);
    let max_count = p.position + (last_q / gqa) + 1u;

    let tx = local.x;
    let ty = local.y;
    let base_qi = first_q + ty * 2u;
    let scale2 = p.scale * 1.4426950408889634;

    let act0 = base_qi < total_q;
    let act1 = base_qi + 1u < total_q;
    let tok0 = select(0u, base_qi / gqa, act0);
    let tok1 = select(0u, (base_qi + 1u) / gqa, act1);
    let qh0 = kv_head * gqa + select(0u, base_qi % gqa, act0);
    let qh1 = kv_head * gqa + select(0u, (base_qi + 1u) % gqa, act1);
    let pos0 = p.position + tok0;
    let pos1 = p.position + tok1;

    let qb0 = (tok0 * p.q_heads + qh0) * 16u + tx * 2u;
    let qb1 = (tok1 * p.q_heads + qh1) * 16u + tx * 2u;
    let q0a = select(vec4<f32>(0.0), q[qb0] * scale2, act0);
    let q0b = select(vec4<f32>(0.0), q[qb0 + 1u] * scale2, act0);
    let q1a = select(vec4<f32>(0.0), q[qb1] * scale2, act1);
    let q1b = select(vec4<f32>(0.0), q[qb1 + 1u] * scale2, act1);

    var o0a = vec4<f32>(0.0);
    var o0b = vec4<f32>(0.0);
    var o1a = vec4<f32>(0.0);
    var o1b = vec4<f32>(0.0);
    var peak = vec2<f32>(-1.0e30);
    var weight = vec2<f32>(0.0);

    let kv_stride = p.kv_heads * 16u;
    let kv_off = kv_head * 16u;

    for (var kv_base = 0u; kv_base < max_count; kv_base += 16u) {
        for (var idx = tid; idx < 256u; idx += 64u) {
            let k_row = idx >> 4u;
            let d = idx & 15u;
            let pos = kv_base + k_row;
            if (pos < max_count) {
                let at = pos * kv_stride + kv_off + d;
                sK[idx] = cache_k[at];
                sV[idx] = cache_v[at];
            } else {
                sK[idx] = vec4<f32>(0.0);
                sV[idx] = vec4<f32>(0.0);
            }
        }
        workgroupBarrier();

        let full_tile = (kv_base + 15u) <= min_pos;
        for (var c = 0u; c < 16u; c += 4u) {
            let kb0 = (c + 0u) * 16u + tx * 2u;
            let k0a = sK[kb0];
            let k0b = sK[kb0 + 1u];
            let kb1 = (c + 1u) * 16u + tx * 2u;
            let k1a = sK[kb1];
            let k1b = sK[kb1 + 1u];
            let kb2 = (c + 2u) * 16u + tx * 2u;
            let k2a = sK[kb2];
            let k2b = sK[kb2 + 1u];
            let kb3 = (c + 3u) * 16u + tx * 2u;
            let k3a = sK[kb3];
            let k3b = sK[kb3 + 1u];

            let d0 = vec4<f32>(
                dot(q0a, k0a) + dot(q0b, k0b),
                dot(q0a, k1a) + dot(q0b, k1b),
                dot(q0a, k2a) + dot(q0b, k2b),
                dot(q0a, k3a) + dot(q0b, k3b),
            );
            let d1 = vec4<f32>(
                dot(q1a, k0a) + dot(q1b, k0b),
                dot(q1a, k1a) + dot(q1b, k1b),
                dot(q1a, k2a) + dot(q1b, k2b),
                dot(q1a, k3a) + dot(q1b, k3b),
            );
            let rbase = ty * 16u;
            sDot[rbase + tx] = d0;
            sDot[rbase + 8u + tx] = d1;
            workgroupBarrier();

            var s0 = (sDot[rbase] + sDot[rbase + 1u] + sDot[rbase + 2u] + sDot[rbase + 3u])
                   + (sDot[rbase + 4u] + sDot[rbase + 5u] + sDot[rbase + 6u] + sDot[rbase + 7u]);
            var s1 = (sDot[rbase + 8u] + sDot[rbase + 9u] + sDot[rbase + 10u] + sDot[rbase + 11u])
                   + (sDot[rbase + 12u] + sDot[rbase + 13u] + sDot[rbase + 14u] + sDot[rbase + 15u]);

            var w0: vec4<f32>;
            var w1: vec4<f32>;
            var keep0: f32;
            var keep1: f32;
            if (full_tile) {
                let bmax0 = max(peak.x, max(max(s0.x, s0.y), max(s0.z, s0.w)));
                let bmax1 = max(peak.y, max(max(s1.x, s1.y), max(s1.z, s1.w)));
                keep0 = exp2(peak.x - bmax0);
                keep1 = exp2(peak.y - bmax1);
                peak = vec2<f32>(bmax0, bmax1);
                w0 = exp2(s0 - vec4<f32>(bmax0));
                w1 = exp2(s1 - vec4<f32>(bmax1));
            } else {
                let kv4 = vec4<u32>(kv_base + c, kv_base + c + 1u, kv_base + c + 2u, kv_base + c + 3u);
                let m0 = kv4 <= vec4<u32>(pos0);
                let m1 = kv4 <= vec4<u32>(pos1);
                s0 = select(vec4<f32>(-1.0e30), s0, m0);
                s1 = select(vec4<f32>(-1.0e30), s1, m1);
                let bmax0 = max(peak.x, max(max(s0.x, s0.y), max(s0.z, s0.w)));
                let bmax1 = max(peak.y, max(max(s1.x, s1.y), max(s1.z, s1.w)));
                keep0 = select(0.0, exp2(peak.x - bmax0), bmax0 > -1.0e29);
                keep1 = select(0.0, exp2(peak.y - bmax1), bmax1 > -1.0e29);
                peak = vec2<f32>(bmax0, bmax1);
                w0 = select(vec4<f32>(0.0), exp2(s0 - vec4<f32>(bmax0)), m0);
                w1 = select(vec4<f32>(0.0), exp2(s1 - vec4<f32>(bmax1)), m1);
            }
            weight.x = weight.x * keep0 + w0.x + w0.y + w0.z + w0.w;
            weight.y = weight.y * keep1 + w1.x + w1.y + w1.z + w1.w;

            let v0a = sV[kb0];
            let v0b = sV[kb0 + 1u];
            let v1a = sV[kb1];
            let v1b = sV[kb1 + 1u];
            let v2a = sV[kb2];
            let v2b = sV[kb2 + 1u];
            let v3a = sV[kb3];
            let v3b = sV[kb3 + 1u];

            o0a = fma(vec4<f32>(w0.x), v0a, fma(vec4<f32>(w0.y), v1a, fma(vec4<f32>(w0.z), v2a, fma(vec4<f32>(w0.w), v3a, o0a * keep0))));
            o0b = fma(vec4<f32>(w0.x), v0b, fma(vec4<f32>(w0.y), v1b, fma(vec4<f32>(w0.z), v2b, fma(vec4<f32>(w0.w), v3b, o0b * keep0))));
            o1a = fma(vec4<f32>(w1.x), v0a, fma(vec4<f32>(w1.y), v1a, fma(vec4<f32>(w1.z), v2a, fma(vec4<f32>(w1.w), v3a, o1a * keep1))));
            o1b = fma(vec4<f32>(w1.x), v0b, fma(vec4<f32>(w1.y), v1b, fma(vec4<f32>(w1.z), v2b, fma(vec4<f32>(w1.w), v3b, o1b * keep1))));
            workgroupBarrier();
        }
    }

    if (act0) {
        let inv = 1.0 / weight.x;
        output[qb0] = o0a * inv;
        output[qb0 + 1u] = o0b * inv;
    }
    if (act1) {
        let inv = 1.0 / weight.y;
        output[qb1] = o1a * inv;
        output[qb1 + 1u] = o1b * inv;
    }
}
