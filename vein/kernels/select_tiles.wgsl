// Pairs are (token id, raw f32 logit bits); lower ids break ties.
struct Params {
    vocab: u32,
    k: u32,
}

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> tiles: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

const INVALID = 0xffffffffu;
var<workgroup> candidates: array<vec2<u32>, 128>;

fn better(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (a.x == INVALID) { return false; }
    if (b.x == INVALID) { return true; }
    let x = bitcast<f32>(a.y);
    let y = bitcast<f32>(b.y);
    return x > y || (x == y && a.x < b.x);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let start = group.x * 1024u;
    let end = min(start + 1024u, p.vocab);
    let dst = group.x * p.k;
    var previous = vec2<u32>(INVALID, 0u);
    for (var rank = 0u; rank < p.k; rank++) {
        var best = vec2<u32>(INVALID, 0u);
        for (var i = start + lane; i < end; i += 128u) {
            let item = vec2<u32>(i, bitcast<u32>(logits[i]));
            if ((rank == 0u || better(previous, item)) && better(item, best)) {
                best = item;
            }
        }
        candidates[lane] = best;
        workgroupBarrier();
        for (var step = 64u; step > 0u; step /= 2u) {
            if (lane < step && better(candidates[lane + step], candidates[lane])) {
                candidates[lane] = candidates[lane + step];
            }
            workgroupBarrier();
        }
        previous = candidates[0];
        if (lane == 0u) {
            let at = 2u * (dst + rank);
            tiles[at] = previous.x;
            tiles[at + 1u] = previous.y;
        }
        workgroupBarrier();
    }
}
