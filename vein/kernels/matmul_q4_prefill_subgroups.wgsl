// tile: 32 64
// Subgroup-accelerated Q4 prefill matmul without shader-f16 (32 rows x 64 tokens).
enable subgroups;

struct Params {
    width: u32,
    rows: u32,
    tokens: u32,
    input_token: u32,
    output_width: u32,
    row_base: u32,
    epilogue: u32,
}

@group(0) @binding(0) var<storage, read> scales: array<u32>;
@group(0) @binding(1) var<storage, read> quants: array<u32>;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read> addend: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

fn load_act4(token: u32, col: u32) -> vec4<f32> {
    if (token >= p.tokens) { return vec4<f32>(0.0); }
    let base = (p.input_token + token) * p.width + col;
    if (col + 3u < p.width) {
        return vec4<f32>(input[base], input[base + 1u], input[base + 2u], input[base + 3u]);
    }
    var v = vec4<f32>(0.0);
    if (col < p.width) { v.x = input[base]; }
    if (col + 1u < p.width) { v.y = input[base + 1u]; }
    if (col + 2u < p.width) { v.z = input[base + 2u]; }
    return v;
}

fn store_row4(token: u32, first_row: u32, sum: vec4<f32>) {
    if (token >= p.tokens) { return; }
    for (var j = 0u; j < 4u && first_row + j < p.rows; j++) {
        let column = p.row_base + first_row + j;
        let index = token * p.output_width + column;
        var result = sum[j];
        if (p.epilogue == 1u) { result += addend[column]; }
        if (p.epilogue == 2u) { result += addend[index]; }
        output[index] = result;
    }
}

var<workgroup> activations: array<vec4<f32>, 528>;
var<workgroup> codes: array<vec4<u32>, 128>;
var<workgroup> factors: array<f32, 32>;

@compute @workgroup_size(8, 16)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {
    let row_start = group.x * 32u;
    let tok_start = group.y * 64u;
    let blocks = (p.width + 31u) / 32u;
    let sg_quad = sg_lane & ~3u;
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    var s3 = vec4<f32>(0.0);

    for (var block = 0u; block < blocks; block++) {
        {
            let grp = tid >> 4u;
            let sub = tid & 15u;
            let rin = sub & 3u;
            let wd = sub >> 2u;
            let r = (grp << 2u) | rin;
            var q = 0u;
            if (row_start + r < p.rows) {
                let bidx = (row_start + r) * blocks + block;
                q = quants[(bidx << 2u) | wd];
                if (wd == 0u) { factors[r] = unpack2x16float(scales[bidx >> 1u])[bidx & 1u]; }
            } else if (wd == 0u) {
                factors[r] = 0.0;
            }
            let qv = vec4<u32>(
                subgroupShuffle(q, sg_quad),
                subgroupShuffle(q, sg_quad + 1u),
                subgroupShuffle(q, sg_quad + 2u),
                subgroupShuffle(q, sg_quad + 3u),
            );
            let sh = vec4<u32>(rin << 3u);
            let lo = vec4<f32>((qv >> sh) & vec4<u32>(15u)) - 8.0;
            let hi = vec4<f32>((qv >> (sh + 4u)) & vec4<u32>(15u)) - 8.0;
            codes[((wd << 2u) + rin) * 8u + grp] = vec4<u32>(
                pack2x16float(lo.xy), pack2x16float(lo.zw),
                pack2x16float(hi.xy), pack2x16float(hi.zw),
            );
        }
        {
            let col0 = block * 32u + local.x * 4u;
            let bt = tok_start + local.y;
            let a0 = load_act4(bt, col0);
            let a1 = load_act4(bt + 16u, col0);
            let a2 = load_act4(bt + 32u, col0);
            let a3 = load_act4(bt + 48u, col0);
            let ap = local.y * 33u + local.x * 4u;
            activations[ap + 0u] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
            activations[ap + 1u] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
            activations[ap + 2u] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
            activations[ap + 3u] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);
        }
        workgroupBarrier();

        let lx = local.x;
        let ap_0 = local.y * 33u;
        var p0 = vec4<f32>(0.0);
        var p1 = vec4<f32>(0.0);
        var p2 = vec4<f32>(0.0);
        var p3 = vec4<f32>(0.0);
        for (var k = 0u; k < 16u; k++) {
            let pk = codes[k * 8u + lx];
            let clo = vec4<f32>(unpack2x16float(pk.x), unpack2x16float(pk.y));
            let alo = activations[ap_0 + k];
            p0 = fma(vec4<f32>(alo.x), clo, p0);
            p1 = fma(vec4<f32>(alo.y), clo, p1);
            p2 = fma(vec4<f32>(alo.z), clo, p2);
            p3 = fma(vec4<f32>(alo.w), clo, p3);
            let chi = vec4<f32>(unpack2x16float(pk.z), unpack2x16float(pk.w));
            let ahi = activations[ap_0 + k + 16u];
            p0 = fma(vec4<f32>(ahi.x), chi, p0);
            p1 = fma(vec4<f32>(ahi.y), chi, p1);
            p2 = fma(vec4<f32>(ahi.z), chi, p2);
            p3 = fma(vec4<f32>(ahi.w), chi, p3);
        }
        let fbase = lx * 4u;
        let f = vec4<f32>(factors[fbase], factors[fbase + 1u], factors[fbase + 2u], factors[fbase + 3u]);
        s0 = fma(f, p0, s0);
        s1 = fma(f, p1, s1);
        s2 = fma(f, p2, s2);
        s3 = fma(f, p3, s3);
        workgroupBarrier();
    }

    let out_row = row_start + local.x * 4u;
    let base_tok = tok_start + local.y;
    store_row4(base_tok, out_row, s0);
    store_row4(base_tok + 16u, out_row, s1);
    store_row4(base_tok + 32u, out_row, s2);
    store_row4(base_tok + 48u, out_row, s3);
}
