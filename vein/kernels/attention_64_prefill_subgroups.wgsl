enable subgroups;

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

// Subgroup-accelerated tiled GQA prefill attention for head_dim = 64.
// Each workgroup computes 16 (token, q_head) queries sharing a single KV head,
// loading K and V in 16-position workgroup tiles (16 threads x 4 rows, 4 queries/row).
var<workgroup> sK: array<vec4<f32>, 256>;
var<workgroup> sV: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 4)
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
    let base_qi = first_q + local.y * 4u;
    let scale2 = p.scale * 1.4426950408889634;

    let act0 = base_qi + 0u < total_q;
    let act1 = base_qi + 1u < total_q;
    let act2 = base_qi + 2u < total_q;
    let act3 = base_qi + 3u < total_q;

    let tok0 = select(0u, (base_qi + 0u) / gqa, act0);
    let tok1 = select(0u, (base_qi + 1u) / gqa, act1);
    let tok2 = select(0u, (base_qi + 2u) / gqa, act2);
    let tok3 = select(0u, (base_qi + 3u) / gqa, act3);

    let qh0 = kv_head * gqa + select(0u, (base_qi + 0u) % gqa, act0);
    let qh1 = kv_head * gqa + select(0u, (base_qi + 1u) % gqa, act1);
    let qh2 = kv_head * gqa + select(0u, (base_qi + 2u) % gqa, act2);
    let qh3 = kv_head * gqa + select(0u, (base_qi + 3u) % gqa, act3);

    let pos0 = p.position + tok0;
    let pos1 = p.position + tok1;
    let pos2 = p.position + tok2;
    let pos3 = p.position + tok3;

    let qb0 = (tok0 * p.q_heads + qh0) * 16u + tx;
    let qb1 = (tok1 * p.q_heads + qh1) * 16u + tx;
    let qb2 = (tok2 * p.q_heads + qh2) * 16u + tx;
    let qb3 = (tok3 * p.q_heads + qh3) * 16u + tx;

    let q0 = select(vec4<f32>(0.0), q[qb0] * scale2, act0);
    let q1 = select(vec4<f32>(0.0), q[qb1] * scale2, act1);
    let q2 = select(vec4<f32>(0.0), q[qb2] * scale2, act2);
    let q3 = select(vec4<f32>(0.0), q[qb3] * scale2, act3);

    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var o2 = vec4<f32>(0.0);
    var o3 = vec4<f32>(0.0);
    var peak = vec4<f32>(-1.0e30);
    var weight = vec4<f32>(0.0);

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
        if (full_tile) {
            for (var c = 0u; c < 16u; c += 4u) {
                let k0 = sK[(c + 0u) * 16u + tx];
                var s0 = vec4<f32>(dot(q0, k0), dot(q1, k0), dot(q2, k0), dot(q3, k0));
                s0 += subgroupShuffleXor(s0, 1u);
                s0 += subgroupShuffleXor(s0, 2u);
                s0 += subgroupShuffleXor(s0, 4u);
                s0 += subgroupShuffleXor(s0, 8u);

                let k1 = sK[(c + 1u) * 16u + tx];
                var s1 = vec4<f32>(dot(q0, k1), dot(q1, k1), dot(q2, k1), dot(q3, k1));
                s1 += subgroupShuffleXor(s1, 1u);
                s1 += subgroupShuffleXor(s1, 2u);
                s1 += subgroupShuffleXor(s1, 4u);
                s1 += subgroupShuffleXor(s1, 8u);

                let k2 = sK[(c + 2u) * 16u + tx];
                var s2 = vec4<f32>(dot(q0, k2), dot(q1, k2), dot(q2, k2), dot(q3, k2));
                s2 += subgroupShuffleXor(s2, 1u);
                s2 += subgroupShuffleXor(s2, 2u);
                s2 += subgroupShuffleXor(s2, 4u);
                s2 += subgroupShuffleXor(s2, 8u);

                let k3 = sK[(c + 3u) * 16u + tx];
                var s3 = vec4<f32>(dot(q0, k3), dot(q1, k3), dot(q2, k3), dot(q3, k3));
                s3 += subgroupShuffleXor(s3, 1u);
                s3 += subgroupShuffleXor(s3, 2u);
                s3 += subgroupShuffleXor(s3, 4u);
                s3 += subgroupShuffleXor(s3, 8u);

                let bmax = max(peak, max(max(s0, s1), max(s2, s3)));
                let keep = exp2(peak - bmax);
                peak = bmax;
                let w0 = exp2(s0 - bmax);
                let w1 = exp2(s1 - bmax);
                let w2 = exp2(s2 - bmax);
                let w3 = exp2(s3 - bmax);
                weight = weight * keep + w0 + w1 + w2 + w3;

                let v0 = sV[(c + 0u) * 16u + tx];
                let v1 = sV[(c + 1u) * 16u + tx];
                let v2 = sV[(c + 2u) * 16u + tx];
                let v3 = sV[(c + 3u) * 16u + tx];

                o0 = fma(vec4<f32>(w0.x), v0, fma(vec4<f32>(w1.x), v1, fma(vec4<f32>(w2.x), v2, fma(vec4<f32>(w3.x), v3, o0 * keep.x))));
                o1 = fma(vec4<f32>(w0.y), v0, fma(vec4<f32>(w1.y), v1, fma(vec4<f32>(w2.y), v2, fma(vec4<f32>(w3.y), v3, o1 * keep.y))));
                o2 = fma(vec4<f32>(w0.z), v0, fma(vec4<f32>(w1.z), v1, fma(vec4<f32>(w2.z), v2, fma(vec4<f32>(w3.z), v3, o2 * keep.z))));
                o3 = fma(vec4<f32>(w0.w), v0, fma(vec4<f32>(w1.w), v1, fma(vec4<f32>(w2.w), v2, fma(vec4<f32>(w3.w), v3, o3 * keep.w))));
            }
        } else {
            let my_pos = vec4<u32>(pos0, pos1, pos2, pos3);
            for (var c = 0u; c < 16u; c += 4u) {
                let k0 = sK[(c + 0u) * 16u + tx];
                var s0 = vec4<f32>(dot(q0, k0), dot(q1, k0), dot(q2, k0), dot(q3, k0));
                s0 += subgroupShuffleXor(s0, 1u);
                s0 += subgroupShuffleXor(s0, 2u);
                s0 += subgroupShuffleXor(s0, 4u);
                s0 += subgroupShuffleXor(s0, 8u);

                let k1 = sK[(c + 1u) * 16u + tx];
                var s1 = vec4<f32>(dot(q0, k1), dot(q1, k1), dot(q2, k1), dot(q3, k1));
                s1 += subgroupShuffleXor(s1, 1u);
                s1 += subgroupShuffleXor(s1, 2u);
                s1 += subgroupShuffleXor(s1, 4u);
                s1 += subgroupShuffleXor(s1, 8u);

                let k2 = sK[(c + 2u) * 16u + tx];
                var s2 = vec4<f32>(dot(q0, k2), dot(q1, k2), dot(q2, k2), dot(q3, k2));
                s2 += subgroupShuffleXor(s2, 1u);
                s2 += subgroupShuffleXor(s2, 2u);
                s2 += subgroupShuffleXor(s2, 4u);
                s2 += subgroupShuffleXor(s2, 8u);

                let k3 = sK[(c + 3u) * 16u + tx];
                var s3 = vec4<f32>(dot(q0, k3), dot(q1, k3), dot(q2, k3), dot(q3, k3));
                s3 += subgroupShuffleXor(s3, 1u);
                s3 += subgroupShuffleXor(s3, 2u);
                s3 += subgroupShuffleXor(s3, 4u);
                s3 += subgroupShuffleXor(s3, 8u);

                let m0 = vec4<u32>(kv_base + c + 0u) <= my_pos;
                let m1 = vec4<u32>(kv_base + c + 1u) <= my_pos;
                let m2 = vec4<u32>(kv_base + c + 2u) <= my_pos;
                let m3 = vec4<u32>(kv_base + c + 3u) <= my_pos;

                s0 = select(vec4<f32>(-1.0e30), s0, m0);
                s1 = select(vec4<f32>(-1.0e30), s1, m1);
                s2 = select(vec4<f32>(-1.0e30), s2, m2);
                s3 = select(vec4<f32>(-1.0e30), s3, m3);

                let bmax = max(peak, max(max(s0, s1), max(s2, s3)));
                let keep = select(vec4<f32>(0.0), exp2(peak - bmax), bmax > vec4<f32>(-1.0e29));
                peak = bmax;
                let w0 = select(vec4<f32>(0.0), exp2(s0 - bmax), m0);
                let w1 = select(vec4<f32>(0.0), exp2(s1 - bmax), m1);
                let w2 = select(vec4<f32>(0.0), exp2(s2 - bmax), m2);
                let w3 = select(vec4<f32>(0.0), exp2(s3 - bmax), m3);
                weight = weight * keep + w0 + w1 + w2 + w3;

                let v0 = sV[(c + 0u) * 16u + tx];
                let v1 = sV[(c + 1u) * 16u + tx];
                let v2 = sV[(c + 2u) * 16u + tx];
                let v3 = sV[(c + 3u) * 16u + tx];

                o0 = fma(vec4<f32>(w0.x), v0, fma(vec4<f32>(w1.x), v1, fma(vec4<f32>(w2.x), v2, fma(vec4<f32>(w3.x), v3, o0 * keep.x))));
                o1 = fma(vec4<f32>(w0.y), v0, fma(vec4<f32>(w1.y), v1, fma(vec4<f32>(w2.y), v2, fma(vec4<f32>(w3.y), v3, o1 * keep.y))));
                o2 = fma(vec4<f32>(w0.z), v0, fma(vec4<f32>(w1.z), v1, fma(vec4<f32>(w2.z), v2, fma(vec4<f32>(w3.z), v3, o2 * keep.z))));
                o3 = fma(vec4<f32>(w0.w), v0, fma(vec4<f32>(w1.w), v1, fma(vec4<f32>(w2.w), v2, fma(vec4<f32>(w3.w), v3, o3 * keep.w))));
            }
        }
        workgroupBarrier();
    }

    let inv = vec4<f32>(1.0) / weight;
    if (act0) { output[qb0] = o0 * inv.x; }
    if (act1) { output[qb1] = o1 * inv.y; }
    if (act2) { output[qb2] = o2 * inv.z; }
    if (act3) { output[qb3] = o3 * inv.w; }
}
