// tile: 32 32
// shader-f16 fused Q4 prefill gate+up+SwiGLU without subgroups (32 rows x 32 tokens).
enable f16;

struct Params {
    width: u32,
    rows: u32,
    tokens: u32,
    input_token: u32,
    output_width: u32,
    row_base: u32,
}

@group(0) @binding(0) var<storage, read> gate_scales: array<u32>;
@group(0) @binding(1) var<storage, read> gate_quants: array<u32>;
@group(0) @binding(2) var<storage, read> up_scales: array<u32>;
@group(0) @binding(3) var<storage, read> up_quants: array<u32>;
@group(0) @binding(4) var<storage, read> input: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;
@group(0) @binding(6) var<uniform> p: Params;

fn load_act4(token: u32, col4: u32) -> vec4<f32> {
    let w4 = p.width >> 2u;
    if (token >= p.tokens || col4 >= w4) { return vec4<f32>(0.0); }
    return input[(p.input_token + token) * w4 + col4];
}

fn store_swiglu4(token: u32, first_row: u32, g: vec4<f32>, u: vec4<f32>) {
    if (token >= p.tokens) { return; }
    let res = (g / (vec4<f32>(1.0) + exp(-g))) * u;
    for (var j = 0u; j < 4u && first_row + j < p.rows; j++) {
        output[token * p.output_width + p.row_base + first_row + j] = res[j];
    }
}

var<workgroup> activations: array<vec4<f32>, 264>;
var<workgroup> codes_g: array<vec4<f16>, 256>;
var<workgroup> codes_u: array<vec4<f16>, 256>;
var<workgroup> factors_g: array<f32, 32>;
var<workgroup> factors_u: array<f32, 32>;

@compute @workgroup_size(8, 8)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let row_start = group.x * 32u;
    let tok_start = group.y * 32u;
    let blocks = (p.width + 31u) >> 5u;
    let lx = local.x;
    let ly = local.y;
    let base_tok = tok_start + ly;
    let ap_base = ly * 33u;
    var sg0 = vec4<f32>(0.0);
    var sg1 = vec4<f32>(0.0);
    var sg2 = vec4<f32>(0.0);
    var sg3 = vec4<f32>(0.0);
    var su0 = vec4<f32>(0.0);
    var su1 = vec4<f32>(0.0);
    var su2 = vec4<f32>(0.0);
    var su3 = vec4<f32>(0.0);

    for (var block = 0u; block < blocks; block++) {
        for (var qi = 0u; qi < 2u; qi++) {
            let wi = tid + qi * 64u;
            let grp = wi >> 4u;
            let sub = wi & 15u;
            let wd = sub >> 2u;
            let b = sub & 3u;
            let sh = vec4<u32>(b << 3u);
            let r0 = grp << 2u;
            var qvg = vec4<u32>(0u);
            var qvu = vec4<u32>(0u);
            if (row_start + r0 + 0u < p.rows) {
                let bi = (row_start + r0 + 0u) * blocks + block;
                qvg.x = gate_quants[(bi << 2u) | wd];
                qvu.x = up_quants[(bi << 2u) | wd];
                if (wd == 0u && b == 0u) {
                    factors_g[r0] = unpack2x16float(gate_scales[bi >> 1u])[bi & 1u];
                    factors_u[r0] = unpack2x16float(up_scales[bi >> 1u])[bi & 1u];
                }
            } else if (wd == 0u && b == 0u) { factors_g[r0] = 0.0; factors_u[r0] = 0.0; }
            if (row_start + r0 + 1u < p.rows) {
                let bi = (row_start + r0 + 1u) * blocks + block;
                qvg.y = gate_quants[(bi << 2u) | wd];
                qvu.y = up_quants[(bi << 2u) | wd];
                if (wd == 0u && b == 1u) {
                    factors_g[r0 + 1u] = unpack2x16float(gate_scales[bi >> 1u])[bi & 1u];
                    factors_u[r0 + 1u] = unpack2x16float(up_scales[bi >> 1u])[bi & 1u];
                }
            } else if (wd == 0u && b == 1u) { factors_g[r0 + 1u] = 0.0; factors_u[r0 + 1u] = 0.0; }
            if (row_start + r0 + 2u < p.rows) {
                let bi = (row_start + r0 + 2u) * blocks + block;
                qvg.z = gate_quants[(bi << 2u) | wd];
                qvu.z = up_quants[(bi << 2u) | wd];
                if (wd == 0u && b == 2u) {
                    factors_g[r0 + 2u] = unpack2x16float(gate_scales[bi >> 1u])[bi & 1u];
                    factors_u[r0 + 2u] = unpack2x16float(up_scales[bi >> 1u])[bi & 1u];
                }
            } else if (wd == 0u && b == 2u) { factors_g[r0 + 2u] = 0.0; factors_u[r0 + 2u] = 0.0; }
            if (row_start + r0 + 3u < p.rows) {
                let bi = (row_start + r0 + 3u) * blocks + block;
                qvg.w = gate_quants[(bi << 2u) | wd];
                qvu.w = up_quants[(bi << 2u) | wd];
                if (wd == 0u && b == 3u) {
                    factors_g[r0 + 3u] = unpack2x16float(gate_scales[bi >> 1u])[bi & 1u];
                    factors_u[r0 + 3u] = unpack2x16float(up_scales[bi >> 1u])[bi & 1u];
                }
            } else if (wd == 0u && b == 3u) { factors_g[r0 + 3u] = 0.0; factors_u[r0 + 3u] = 0.0; }
            codes_g[((wd << 2u) + b) * 8u + grp] = vec4<f16>(vec4<f32>((qvg >> sh) & vec4<u32>(15u)) - 8.0);
            codes_g[((wd << 2u) + 16u + b) * 8u + grp] = vec4<f16>(vec4<f32>((qvg >> (sh + 4u)) & vec4<u32>(15u)) - 8.0);
            codes_u[((wd << 2u) + b) * 8u + grp] = vec4<f16>(vec4<f32>((qvu >> sh) & vec4<u32>(15u)) - 8.0);
            codes_u[((wd << 2u) + 16u + b) * 8u + grp] = vec4<f16>(vec4<f32>((qvu >> (sh + 4u)) & vec4<u32>(15u)) - 8.0);
        }
        {
            let col4 = (block << 3u) + lx;
            let a0 = load_act4(base_tok, col4);
            let a1 = load_act4(base_tok + 8u, col4);
            let a2 = load_act4(base_tok + 16u, col4);
            let a3 = load_act4(base_tok + 24u, col4);
            let ap = ap_base + (lx << 2u);
            activations[ap + 0u] = vec4<f32>(a0.x, a1.x, a2.x, a3.x);
            activations[ap + 1u] = vec4<f32>(a0.y, a1.y, a2.y, a3.y);
            activations[ap + 2u] = vec4<f32>(a0.z, a1.z, a2.z, a3.z);
            activations[ap + 3u] = vec4<f32>(a0.w, a1.w, a2.w, a3.w);
        }
        workgroupBarrier();

        var pg0 = vec4<f32>(0.0);
        var pg1 = vec4<f32>(0.0);
        var pg2 = vec4<f32>(0.0);
        var pg3 = vec4<f32>(0.0);
        var pu0 = vec4<f32>(0.0);
        var pu1 = vec4<f32>(0.0);
        var pu2 = vec4<f32>(0.0);
        var pu3 = vec4<f32>(0.0);
        { let cg = vec4<f32>(codes_g[0u + lx]); let cu = vec4<f32>(codes_u[0u + lx]); let a = activations[ap_base + 0u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[8u + lx]); let cu = vec4<f32>(codes_u[8u + lx]); let a = activations[ap_base + 1u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[16u + lx]); let cu = vec4<f32>(codes_u[16u + lx]); let a = activations[ap_base + 2u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[24u + lx]); let cu = vec4<f32>(codes_u[24u + lx]); let a = activations[ap_base + 3u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[32u + lx]); let cu = vec4<f32>(codes_u[32u + lx]); let a = activations[ap_base + 4u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[40u + lx]); let cu = vec4<f32>(codes_u[40u + lx]); let a = activations[ap_base + 5u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[48u + lx]); let cu = vec4<f32>(codes_u[48u + lx]); let a = activations[ap_base + 6u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[56u + lx]); let cu = vec4<f32>(codes_u[56u + lx]); let a = activations[ap_base + 7u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[64u + lx]); let cu = vec4<f32>(codes_u[64u + lx]); let a = activations[ap_base + 8u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[72u + lx]); let cu = vec4<f32>(codes_u[72u + lx]); let a = activations[ap_base + 9u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[80u + lx]); let cu = vec4<f32>(codes_u[80u + lx]); let a = activations[ap_base + 10u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[88u + lx]); let cu = vec4<f32>(codes_u[88u + lx]); let a = activations[ap_base + 11u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[96u + lx]); let cu = vec4<f32>(codes_u[96u + lx]); let a = activations[ap_base + 12u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[104u + lx]); let cu = vec4<f32>(codes_u[104u + lx]); let a = activations[ap_base + 13u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[112u + lx]); let cu = vec4<f32>(codes_u[112u + lx]); let a = activations[ap_base + 14u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[120u + lx]); let cu = vec4<f32>(codes_u[120u + lx]); let a = activations[ap_base + 15u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[128u + lx]); let cu = vec4<f32>(codes_u[128u + lx]); let a = activations[ap_base + 16u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[136u + lx]); let cu = vec4<f32>(codes_u[136u + lx]); let a = activations[ap_base + 17u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[144u + lx]); let cu = vec4<f32>(codes_u[144u + lx]); let a = activations[ap_base + 18u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[152u + lx]); let cu = vec4<f32>(codes_u[152u + lx]); let a = activations[ap_base + 19u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[160u + lx]); let cu = vec4<f32>(codes_u[160u + lx]); let a = activations[ap_base + 20u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[168u + lx]); let cu = vec4<f32>(codes_u[168u + lx]); let a = activations[ap_base + 21u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[176u + lx]); let cu = vec4<f32>(codes_u[176u + lx]); let a = activations[ap_base + 22u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[184u + lx]); let cu = vec4<f32>(codes_u[184u + lx]); let a = activations[ap_base + 23u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[192u + lx]); let cu = vec4<f32>(codes_u[192u + lx]); let a = activations[ap_base + 24u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[200u + lx]); let cu = vec4<f32>(codes_u[200u + lx]); let a = activations[ap_base + 25u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[208u + lx]); let cu = vec4<f32>(codes_u[208u + lx]); let a = activations[ap_base + 26u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[216u + lx]); let cu = vec4<f32>(codes_u[216u + lx]); let a = activations[ap_base + 27u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[224u + lx]); let cu = vec4<f32>(codes_u[224u + lx]); let a = activations[ap_base + 28u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[232u + lx]); let cu = vec4<f32>(codes_u[232u + lx]); let a = activations[ap_base + 29u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[240u + lx]); let cu = vec4<f32>(codes_u[240u + lx]); let a = activations[ap_base + 30u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }
        { let cg = vec4<f32>(codes_g[248u + lx]); let cu = vec4<f32>(codes_u[248u + lx]); let a = activations[ap_base + 31u]; pg0 = fma(vec4<f32>(a.x), cg, pg0); pg1 = fma(vec4<f32>(a.y), cg, pg1); pg2 = fma(vec4<f32>(a.z), cg, pg2); pg3 = fma(vec4<f32>(a.w), cg, pg3); pu0 = fma(vec4<f32>(a.x), cu, pu0); pu1 = fma(vec4<f32>(a.y), cu, pu1); pu2 = fma(vec4<f32>(a.z), cu, pu2); pu3 = fma(vec4<f32>(a.w), cu, pu3); }

        let fbase = lx << 2u;
        let fg = vec4<f32>(factors_g[fbase], factors_g[fbase + 1u], factors_g[fbase + 2u], factors_g[fbase + 3u]);
        let fu = vec4<f32>(factors_u[fbase], factors_u[fbase + 1u], factors_u[fbase + 2u], factors_u[fbase + 3u]);
        sg0 = fma(fg, pg0, sg0);
        sg1 = fma(fg, pg1, sg1);
        sg2 = fma(fg, pg2, sg2);
        sg3 = fma(fg, pg3, sg3);
        su0 = fma(fu, pu0, su0);
        su1 = fma(fu, pu1, su1);
        su2 = fma(fu, pu2, su2);
        su3 = fma(fu, pu3, su3);
        workgroupBarrier();
    }

    let out_row = row_start + (lx << 2u);
    store_swiglu4(base_tok, out_row, sg0, su0);
    store_swiglu4(base_tok + 8u, out_row, sg1, su1);
    store_swiglu4(base_tok + 16u, out_row, sg2, su2);
    store_swiglu4(base_tok + 24u, out_row, sg3, su3);
}
