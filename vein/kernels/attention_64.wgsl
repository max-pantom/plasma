// Attention for 64-element heads. One group owns one token and head. Each lane
// walks its own cached positions with a private online softmax, so the loop has
// no barriers; the 64 partial results are then added in a fixed tree.
struct Params {
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    position: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> cache_k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cache_v: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> p: Params;

const LANES = 64u;
var<workgroup> peaks: array<f32, 64>;
var<workgroup> sums: array<f32, 32>;
var<workgroup> parts: array<array<vec4<f32>, 16>, 32>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let head = group.x;
    let token = group.y;
    let count = p.position + token + 1u;
    let kv_head = head / (p.q_heads / p.kv_heads);
    let base = (token * p.q_heads + head) * 16u;
    let stride = p.kv_heads * 16u;
    var query: array<vec4<f32>, 16>;
    var total: array<vec4<f32>, 16>;
    for (var i = 0u; i < 16u; i++) { query[i] = q[base + i]; }
    var peak = -3.402823e38;
    var weight = 0.0;
    for (var pos = lane; pos < count; pos += LANES) {
        let at = pos * stride + kv_head * 16u;
        var dots = vec4<f32>(0.0);
        for (var i = 0u; i < 16u; i++) { dots = fma(query[i], cache_k[at + i], dots); }
        let score = (dots.x + dots.y + dots.z + dots.w) * p.scale;
        let next = max(peak, score);
        let keep = exp(peak - next);
        let add = exp(score - next);
        peak = next;
        weight = weight * keep + add;
        for (var i = 0u; i < 16u; i++) { total[i] = fma(vec4<f32>(add), cache_v[at + i], total[i] * keep); }
    }
    peaks[lane] = peak;
    workgroupBarrier();
    for (var i = 0u; i < LANES; i++) { peak = max(peak, peaks[i]); }
    // Lanes with no position have weight zero and contribute nothing.
    let share = select(0.0, exp(peaks[lane] - peak), lane < count);
    weight *= share;
    for (var i = 0u; i < 16u; i++) { total[i] *= share; }
    for (var half = 32u; half > 0u; half /= 2u) {
        if (lane >= half && lane < 2u * half) {
            sums[lane - half] = weight;
            parts[lane - half] = total;
        }
        workgroupBarrier();
        if (lane < half) {
            weight += sums[lane];
            for (var i = 0u; i < 16u; i++) { total[i] += parts[lane][i]; }
        }
        workgroupBarrier();
    }
    // Lane zero holds the totals; publish them for the other writers.
    if (lane == 0u) {
        sums[0] = weight;
        parts[0] = total;
    }
    workgroupBarrier();
    if (lane < 16u) { output[base + lane] = parts[0][lane] / sums[0]; }
}
