// tile: 32 64
// shader-f16 Q4 prefill matmul without subgroups (32 rows x 64 tokens).
// Stores integer nibble codes [-8, 7] in [K, R] vec4<f16> workgroup layout
// and activations in [16, 33] bank-conflict-free vec4<f32> layout.
enable f16;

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
var<workgroup> codes: array<vec4<f16>, 256>;
var<workgroup> factors: array<f32, 32>;

@compute @workgroup_size(8, 16)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let row_start = group.x * 32u;
    let tok_start = group.y * 64u;
    let blocks = (p.width + 31u) / 32u;
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    var s3 = vec4<f32>(0.0);

    for (var block = 0u; block < blocks; block++) {
        {
            let grp = tid >> 4u;
            let sub = tid & 15u;
            let wd = sub >> 2u;
            let b = sub & 3u;
            let sh = vec4<u32>(b << 3u);
            let r0 = grp << 2u;
            var qv = vec4<u32>(0u);
            if (row_start + r0 + 0u < p.rows) {
                let bi = (row_start + r0 + 0u) * blocks + block;
                qv.x = quants[(bi << 2u) | wd];
                if (wd == 0u && b == 0u) { factors[r0] = unpack2x16float(scales[bi >> 1u])[bi & 1u]; }
            } else if (wd == 0u && b == 0u) { factors[r0] = 0.0; }
            if (row_start + r0 + 1u < p.rows) {
                let bi = (row_start + r0 + 1u) * blocks + block;
                qv.y = quants[(bi << 2u) | wd];
                if (wd == 0u && b == 1u) { factors[r0 + 1u] = unpack2x16float(scales[bi >> 1u])[bi & 1u]; }
            } else if (wd == 0u && b == 1u) { factors[r0 + 1u] = 0.0; }
            if (row_start + r0 + 2u < p.rows) {
                let bi = (row_start + r0 + 2u) * blocks + block;
                qv.z = quants[(bi << 2u) | wd];
                if (wd == 0u && b == 2u) { factors[r0 + 2u] = unpack2x16float(scales[bi >> 1u])[bi & 1u]; }
            } else if (wd == 0u && b == 2u) { factors[r0 + 2u] = 0.0; }
            if (row_start + r0 + 3u < p.rows) {
                let bi = (row_start + r0 + 3u) * blocks + block;
                qv.w = quants[(bi << 2u) | wd];
                if (wd == 0u && b == 3u) { factors[r0 + 3u] = unpack2x16float(scales[bi >> 1u])[bi & 1u]; }
            } else if (wd == 0u && b == 3u) { factors[r0 + 3u] = 0.0; }
            codes[((wd << 2u) + b) * 8u + grp] = vec4<f16>(vec4<f32>((qv >> sh) & vec4<u32>(15u)) - 8.0);
            codes[((wd << 2u) + 16u + b) * 8u + grp] = vec4<f16>(vec4<f32>((qv >> (sh + 4u)) & vec4<u32>(15u)) - 8.0);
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
        { let c = vec4<f32>(codes[0u + lx]); let a = activations[ap_0 + 0u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[8u + lx]); let a = activations[ap_0 + 1u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[16u + lx]); let a = activations[ap_0 + 2u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[24u + lx]); let a = activations[ap_0 + 3u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[32u + lx]); let a = activations[ap_0 + 4u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[40u + lx]); let a = activations[ap_0 + 5u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[48u + lx]); let a = activations[ap_0 + 6u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[56u + lx]); let a = activations[ap_0 + 7u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[64u + lx]); let a = activations[ap_0 + 8u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[72u + lx]); let a = activations[ap_0 + 9u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[80u + lx]); let a = activations[ap_0 + 10u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[88u + lx]); let a = activations[ap_0 + 11u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[96u + lx]); let a = activations[ap_0 + 12u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[104u + lx]); let a = activations[ap_0 + 13u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[112u + lx]); let a = activations[ap_0 + 14u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[120u + lx]); let a = activations[ap_0 + 15u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[128u + lx]); let a = activations[ap_0 + 16u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[136u + lx]); let a = activations[ap_0 + 17u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[144u + lx]); let a = activations[ap_0 + 18u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[152u + lx]); let a = activations[ap_0 + 19u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[160u + lx]); let a = activations[ap_0 + 20u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[168u + lx]); let a = activations[ap_0 + 21u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[176u + lx]); let a = activations[ap_0 + 22u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[184u + lx]); let a = activations[ap_0 + 23u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[192u + lx]); let a = activations[ap_0 + 24u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[200u + lx]); let a = activations[ap_0 + 25u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[208u + lx]); let a = activations[ap_0 + 26u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[216u + lx]); let a = activations[ap_0 + 27u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[224u + lx]); let a = activations[ap_0 + 28u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[232u + lx]); let a = activations[ap_0 + 29u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[240u + lx]); let a = activations[ap_0 + 30u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }
        { let c = vec4<f32>(codes[248u + lx]); let a = activations[ap_0 + 31u]; p0 = fma(vec4<f32>(a.x), c, p0); p1 = fma(vec4<f32>(a.y), c, p1); p2 = fma(vec4<f32>(a.z), c, p2); p3 = fma(vec4<f32>(a.w), c, p3); }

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
