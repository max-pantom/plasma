// tile: 32 32
// Opt-in f16-activation fused Q4 prefill gate+up+SwiGLU without subgroups (32 rows x 32 tokens).
// Uses f16 activations and scaled codes in workgroup memory, f16 inner FMA per 32-element block,
// and f32 outer accumulation + SiLU epilogue.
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

fn load_act4(token: u32, block: u32, k4: u32, w4: u32) -> vec4<f16> {
    let col4 = (block << 3u) + k4;
    if (token < p.tokens && col4 < w4) {
        return vec4<f16>(input[(p.input_token + token) * w4 + col4]);
    }
    return vec4<f16>(0.0h);
}

fn store_swiglu4(token: u32, first_row: u32, gate: vec4<f32>, up: vec4<f32>) {
    if (token >= p.tokens) { return; }
    let res = (gate / (vec4<f32>(1.0) + exp(-gate))) * up;
    for (var j = 0u; j < 4u && first_row + j < p.rows; j++) {
        output[token * p.output_width + p.row_base + first_row + j] = res[j];
    }
}

var<workgroup> activations: array<vec2<f16>, 528>;
var<workgroup> gate_codes: array<vec4<f16>, 256>;
var<workgroup> up_codes: array<vec4<f16>, 256>;
var<workgroup> gate_factors: array<f32, 32>;
var<workgroup> up_factors: array<f32, 32>;

@compute @workgroup_size(8, 16)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let row_start = group.x * 32u;
    let tok_start = group.y * 32u;
    let blocks = (p.width + 31u) >> 5u;
    let w4 = p.width >> 2u;
    var sg0 = vec4<f32>(0.0);
    var sg1 = vec4<f32>(0.0);
    var su0 = vec4<f32>(0.0);
    var su1 = vec4<f32>(0.0);
    let grp = tid >> 4u;
    let sub = tid & 15u;
    let wd = sub >> 2u;
    let b = sub & 3u;
    let sh = vec4<u32>(b << 3u);
    let r0 = grp << 2u;
    let ap_0 = local.y * 33u;
    let ap_wr = ap_0 + local.x * 4u;
    let bt = tok_start + local.y;

    for (var block = 0u; block < blocks; block++) {
        {
            var qvg = vec4<u32>(0u);
            var qvu = vec4<u32>(0u);
            if (row_start + r0 + 0u < p.rows) {
                let bi = (row_start + r0 + 0u) * blocks + block;
                qvg.x = gate_quants[(bi << 2u) | wd];
                qvu.x = up_quants[(bi << 2u) | wd];
                if (wd == 0u && b == 0u) {
                    gate_factors[r0] = unpack2x16float(gate_scales[bi >> 1u])[bi & 1u] * 8.0;
                    up_factors[r0] = unpack2x16float(up_scales[bi >> 1u])[bi & 1u] * 8.0;
                }
            } else if (wd == 0u && b == 0u) { gate_factors[r0] = 0.0; up_factors[r0] = 0.0; }
            if (row_start + r0 + 1u < p.rows) {
                let bi = (row_start + r0 + 1u) * blocks + block;
                qvg.y = gate_quants[(bi << 2u) | wd];
                qvu.y = up_quants[(bi << 2u) | wd];
                if (wd == 0u && b == 1u) {
                    gate_factors[r0 + 1u] = unpack2x16float(gate_scales[bi >> 1u])[bi & 1u] * 8.0;
                    up_factors[r0 + 1u] = unpack2x16float(up_scales[bi >> 1u])[bi & 1u] * 8.0;
                }
            } else if (wd == 0u && b == 1u) { gate_factors[r0 + 1u] = 0.0; up_factors[r0 + 1u] = 0.0; }
            if (row_start + r0 + 2u < p.rows) {
                let bi = (row_start + r0 + 2u) * blocks + block;
                qvg.z = gate_quants[(bi << 2u) | wd];
                qvu.z = up_quants[(bi << 2u) | wd];
                if (wd == 0u && b == 2u) {
                    gate_factors[r0 + 2u] = unpack2x16float(gate_scales[bi >> 1u])[bi & 1u] * 8.0;
                    up_factors[r0 + 2u] = unpack2x16float(up_scales[bi >> 1u])[bi & 1u] * 8.0;
                }
            } else if (wd == 0u && b == 2u) { gate_factors[r0 + 2u] = 0.0; up_factors[r0 + 2u] = 0.0; }
            if (row_start + r0 + 3u < p.rows) {
                let bi = (row_start + r0 + 3u) * blocks + block;
                qvg.w = gate_quants[(bi << 2u) | wd];
                qvu.w = up_quants[(bi << 2u) | wd];
                if (wd == 0u && b == 3u) {
                    gate_factors[r0 + 3u] = unpack2x16float(gate_scales[bi >> 1u])[bi & 1u] * 8.0;
                    up_factors[r0 + 3u] = unpack2x16float(up_scales[bi >> 1u])[bi & 1u] * 8.0;
                }
            } else if (wd == 0u && b == 3u) { gate_factors[r0 + 3u] = 0.0; up_factors[r0 + 3u] = 0.0; }
            gate_codes[((wd << 2u) + b) * 8u + grp] = vec4<f16>((vec4<f32>((qvg >> sh) & vec4<u32>(15u)) - 8.0) * 0.125);
            gate_codes[((wd << 2u) + 16u + b) * 8u + grp] = vec4<f16>((vec4<f32>((qvg >> (sh + 4u)) & vec4<u32>(15u)) - 8.0) * 0.125);
            up_codes[((wd << 2u) + b) * 8u + grp] = vec4<f16>((vec4<f32>((qvu >> sh) & vec4<u32>(15u)) - 8.0) * 0.125);
            up_codes[((wd << 2u) + 16u + b) * 8u + grp] = vec4<f16>((vec4<f32>((qvu >> (sh + 4u)) & vec4<u32>(15u)) - 8.0) * 0.125);
        }
        {
            let a0 = load_act4(bt, block, local.x, w4);
            let a1 = load_act4(bt + 16u, block, local.x, w4);
            activations[ap_wr + 0u] = vec2<f16>(a0.x, a1.x);
            activations[ap_wr + 1u] = vec2<f16>(a0.y, a1.y);
            activations[ap_wr + 2u] = vec2<f16>(a0.z, a1.z);
            activations[ap_wr + 3u] = vec2<f16>(a0.w, a1.w);
        }
        workgroupBarrier();

        let lx = local.x;
        var pg0 = vec4<f16>(0.0h);
        var pg1 = vec4<f16>(0.0h);
        var pu0 = vec4<f16>(0.0h);
        var pu1 = vec4<f16>(0.0h);
        { let cg = gate_codes[0u + lx]; let cu = up_codes[0u + lx]; let a = activations[ap_0 + 0u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[8u + lx]; let cu = up_codes[8u + lx]; let a = activations[ap_0 + 1u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[16u + lx]; let cu = up_codes[16u + lx]; let a = activations[ap_0 + 2u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[24u + lx]; let cu = up_codes[24u + lx]; let a = activations[ap_0 + 3u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[32u + lx]; let cu = up_codes[32u + lx]; let a = activations[ap_0 + 4u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[40u + lx]; let cu = up_codes[40u + lx]; let a = activations[ap_0 + 5u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[48u + lx]; let cu = up_codes[48u + lx]; let a = activations[ap_0 + 6u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[56u + lx]; let cu = up_codes[56u + lx]; let a = activations[ap_0 + 7u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[64u + lx]; let cu = up_codes[64u + lx]; let a = activations[ap_0 + 8u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[72u + lx]; let cu = up_codes[72u + lx]; let a = activations[ap_0 + 9u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[80u + lx]; let cu = up_codes[80u + lx]; let a = activations[ap_0 + 10u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[88u + lx]; let cu = up_codes[88u + lx]; let a = activations[ap_0 + 11u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[96u + lx]; let cu = up_codes[96u + lx]; let a = activations[ap_0 + 12u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[104u + lx]; let cu = up_codes[104u + lx]; let a = activations[ap_0 + 13u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[112u + lx]; let cu = up_codes[112u + lx]; let a = activations[ap_0 + 14u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[120u + lx]; let cu = up_codes[120u + lx]; let a = activations[ap_0 + 15u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[128u + lx]; let cu = up_codes[128u + lx]; let a = activations[ap_0 + 16u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[136u + lx]; let cu = up_codes[136u + lx]; let a = activations[ap_0 + 17u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[144u + lx]; let cu = up_codes[144u + lx]; let a = activations[ap_0 + 18u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[152u + lx]; let cu = up_codes[152u + lx]; let a = activations[ap_0 + 19u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[160u + lx]; let cu = up_codes[160u + lx]; let a = activations[ap_0 + 20u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[168u + lx]; let cu = up_codes[168u + lx]; let a = activations[ap_0 + 21u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[176u + lx]; let cu = up_codes[176u + lx]; let a = activations[ap_0 + 22u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[184u + lx]; let cu = up_codes[184u + lx]; let a = activations[ap_0 + 23u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[192u + lx]; let cu = up_codes[192u + lx]; let a = activations[ap_0 + 24u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[200u + lx]; let cu = up_codes[200u + lx]; let a = activations[ap_0 + 25u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[208u + lx]; let cu = up_codes[208u + lx]; let a = activations[ap_0 + 26u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[216u + lx]; let cu = up_codes[216u + lx]; let a = activations[ap_0 + 27u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[224u + lx]; let cu = up_codes[224u + lx]; let a = activations[ap_0 + 28u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[232u + lx]; let cu = up_codes[232u + lx]; let a = activations[ap_0 + 29u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[240u + lx]; let cu = up_codes[240u + lx]; let a = activations[ap_0 + 30u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }
        { let cg = gate_codes[248u + lx]; let cu = up_codes[248u + lx]; let a = activations[ap_0 + 31u]; pg0 = fma(vec4<f16>(a.x), cg, pg0); pg1 = fma(vec4<f16>(a.y), cg, pg1); pu0 = fma(vec4<f16>(a.x), cu, pu0); pu1 = fma(vec4<f16>(a.y), cu, pu1); }

        let fb = lx * 4u;
        let fg = vec4<f32>(gate_factors[fb], gate_factors[fb + 1u], gate_factors[fb + 2u], gate_factors[fb + 3u]);
        let fu = vec4<f32>(up_factors[fb], up_factors[fb + 1u], up_factors[fb + 2u], up_factors[fb + 3u]);
        sg0 = fma(fg, vec4<f32>(pg0), sg0);
        sg1 = fma(fg, vec4<f32>(pg1), sg1);
        su0 = fma(fu, vec4<f32>(pu0), su0);
        su1 = fma(fu, vec4<f32>(pu1), su1);
        workgroupBarrier();
    }

    let out_row = row_start + local.x * 4u;
    store_swiglu4(bt, out_row, sg0, su0);
    store_swiglu4(bt + 16u, out_row, sg1, su1);
}
