enable f16;

// Generic attention for head_dim <= 256 (including Qwen3 head_dim = 128) reading f16 KV cache.
// Dot products and online softmax stay in f32.
struct Params {
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    position: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> cache_k: array<f16>;
@group(0) @binding(2) var<storage, read> cache_v: array<f16>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> dots: array<f32, 128>;
var<workgroup> probabilities: array<f32, 16>;
var<workgroup> state: vec3<f32>; // max, normalizer, previous numerator's rescale
var<workgroup> numerator: array<f32, 256>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let head = group.x;
    let token = group.y;
    let last = p.position + token;
    let kv_head = head / (p.q_heads / p.kv_heads);
    let base = (token * p.q_heads + head) * p.head_dim;
    let stride = p.kv_heads * p.head_dim;
    let key_lane = lane / 8u;
    let dim_lane = lane % 8u;
    if (lane == 0u) { state = vec3<f32>(-3.402823e38, 0.0, 0.0); }
    for (var d = lane; d < p.head_dim; d += 128u) {
        numerator[d] = 0.0;
    }
    workgroupBarrier();
    for (var first = 0u; first <= last; first += 16u) {
        let pos = first + key_lane;
        var sum = 0.0;
        if (pos <= last) {
            let key = pos * stride + kv_head * p.head_dim;
            for (var d = dim_lane; d < p.head_dim; d += 8u) {
                sum = fma(q[base + d], f32(cache_k[key + d]), sum);
            }
        }
        dots[lane] = sum;
        workgroupBarrier();
        for (var step = 4u; step > 0u; step /= 2u) {
            if (dim_lane < step) { dots[lane] += dots[lane + step]; }
            workgroupBarrier();
        }
        if (lane == 0u) {
            let count = min(16u, last - first + 1u);
            var tile_max = state.x;
            for (var j = 0u; j < count; j++) {
                tile_max = max(tile_max, dots[j * 8u] * p.scale);
            }
            let rescale = exp(state.x - tile_max);
            var total = state.y * rescale;
            for (var j = 0u; j < count; j++) {
                let prob = exp(dots[j * 8u] * p.scale - tile_max);
                probabilities[j] = prob;
                total += prob;
            }
            state = vec3<f32>(tile_max, total, rescale);
        }
        workgroupBarrier();
        let count = min(16u, last - first + 1u);
        for (var d = lane; d < p.head_dim; d += 128u) {
            var weighted = numerator[d] * state.z;
            for (var j = 0u; j < count; j++) {
                let at = (first + j) * stride + kv_head * p.head_dim + d;
                weighted = fma(probabilities[j], f32(cache_v[at]), weighted);
            }
            numerator[d] = weighted;
        }
        workgroupBarrier();
    }
    for (var d = lane; d < p.head_dim; d += 128u) {
        output[base + d] = numerator[d] / state.y;
    }
}
