// tile: 32 32
// Portable fused Q4 prefill gate+up+SwiGLU (32 rows x 32 tokens, no f16, no subgroups).
// Computes output = silu(gate @ input) * (up @ input) in one pass over input.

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
var<workgroup> codes_g: array<vec4<u32>, 128>;
var<workgroup> codes_u: array<vec4<u32>, 128>;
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
            let glo = vec4<f32>((qvg >> sh) & vec4<u32>(15u)) - 8.0;
            let ghi = vec4<f32>((qvg >> (sh + 4u)) & vec4<u32>(15u)) - 8.0;
            codes_g[((wd << 2u) + b) * 8u + grp] = vec4<u32>(
                pack2x16float(glo.xy), pack2x16float(glo.zw),
                pack2x16float(ghi.xy), pack2x16float(ghi.zw),
            );
            let ulo = vec4<f32>((qvu >> sh) & vec4<u32>(15u)) - 8.0;
            let uhi = vec4<f32>((qvu >> (sh + 4u)) & vec4<u32>(15u)) - 8.0;
            codes_u[((wd << 2u) + b) * 8u + grp] = vec4<u32>(
                pack2x16float(ulo.xy), pack2x16float(ulo.zw),
                pack2x16float(uhi.xy), pack2x16float(uhi.zw),
            );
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
        for (var k = 0u; k < 16u; k++) {
            let pkg = codes_g[k * 8u + lx];
            let pku = codes_u[k * 8u + lx];
            let cg_lo = vec4<f32>(unpack2x16float(pkg.x), unpack2x16float(pkg.y));
            let cu_lo = vec4<f32>(unpack2x16float(pku.x), unpack2x16float(pku.y));
            let alo = activations[ap_base + k];
            pg0 = fma(vec4<f32>(alo.x), cg_lo, pg0);
            pg1 = fma(vec4<f32>(alo.y), cg_lo, pg1);
            pg2 = fma(vec4<f32>(alo.z), cg_lo, pg2);
            pg3 = fma(vec4<f32>(alo.w), cg_lo, pg3);
            pu0 = fma(vec4<f32>(alo.x), cu_lo, pu0);
            pu1 = fma(vec4<f32>(alo.y), cu_lo, pu1);
            pu2 = fma(vec4<f32>(alo.z), cu_lo, pu2);
            pu3 = fma(vec4<f32>(alo.w), cu_lo, pu3);

            let cg_hi = vec4<f32>(unpack2x16float(pkg.z), unpack2x16float(pkg.w));
            let cu_hi = vec4<f32>(unpack2x16float(pku.z), unpack2x16float(pku.w));
            let ahi = activations[ap_base + k + 16u];
            pg0 = fma(vec4<f32>(ahi.x), cg_hi, pg0);
            pg1 = fma(vec4<f32>(ahi.y), cg_hi, pg1);
            pg2 = fma(vec4<f32>(ahi.z), cg_hi, pg2);
            pg3 = fma(vec4<f32>(ahi.w), cg_hi, pg3);
            pu0 = fma(vec4<f32>(ahi.x), cu_hi, pu0);
            pu1 = fma(vec4<f32>(ahi.y), cu_hi, pu1);
            pu2 = fma(vec4<f32>(ahi.z), cu_hi, pu2);
            pu3 = fma(vec4<f32>(ahi.w), cu_hi, pu3);
        }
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
