// tile: 32 64
// Experimental subgroup-matrix Q4 prefill matmul in f16 (32 rows x 64 tokens).
// Requires chromium-experimental-subgroup-matrix with 8x8x8 f16->f16 config,
// shader-f16, and 32-lane subgroups (4 subgroups x 16x32 tile per subgroup).
enable chromium_experimental_subgroup_matrix;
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

fn load_act4(token: u32, col: u32) -> vec4<f16> {
    if (token >= p.tokens) { return vec4<f16>(0.0h); }
    let base = (p.input_token + token) * p.width + col;
    if (col + 3u < p.width) {
        return vec4<f16>(vec4<f32>(input[base], input[base + 1u], input[base + 2u], input[base + 3u]));
    }
    var v = vec4<f32>(0.0);
    if (col < p.width) { v.x = input[base]; }
    if (col + 1u < p.width) { v.y = input[base + 1u]; }
    if (col + 2u < p.width) { v.z = input[base + 2u]; }
    return vec4<f16>(v);
}

var<workgroup> w_sm: array<f16, 1024>;
var<workgroup> a_sm: array<f16, 2048>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_id) sg_id: u32,
) {
    let row_start = group.x * 32u;
    let tok_start = group.y * 64u;
    let blocks = (p.width + 31u) / 32u;
    let sg_m = (sg_id & 1u) * 16u;
    let sg_t = (sg_id >> 1u) * 32u;
    let r = tid >> 2u;
    let wd = tid & 3u;
    let sh = vec4<u32>(0u, 8u, 16u, 24u);

    var c00 = subgroup_matrix_result<f16, 8, 8>(0.0h);
    var c01 = subgroup_matrix_result<f16, 8, 8>(0.0h);
    var c02 = subgroup_matrix_result<f16, 8, 8>(0.0h);
    var c03 = subgroup_matrix_result<f16, 8, 8>(0.0h);
    var c10 = subgroup_matrix_result<f16, 8, 8>(0.0h);
    var c11 = subgroup_matrix_result<f16, 8, 8>(0.0h);
    var c12 = subgroup_matrix_result<f16, 8, 8>(0.0h);
    var c13 = subgroup_matrix_result<f16, 8, 8>(0.0h);

    for (var block = 0u; block < blocks; block++) {
        var lo = vec4<f16>(0.0h);
        var hi = vec4<f16>(0.0h);
        if (row_start + r < p.rows) {
            let bidx = (row_start + r) * blocks + block;
            let q = quants[(bidx << 2u) | wd];
            let sc = unpack2x16float(scales[bidx >> 1u])[bidx & 1u];
            lo = vec4<f16>((vec4<f32>((vec4<u32>(q) >> sh) & vec4<u32>(15u)) - 8.0) * sc);
            hi = vec4<f16>((vec4<f32>((vec4<u32>(q) >> (sh + 4u)) & vec4<u32>(15u)) - 8.0) * sc);
        }
        let base_w = r * 32u + wd * 4u;
        w_sm[base_w + 0u] = lo.x; w_sm[base_w + 1u] = lo.y; w_sm[base_w + 2u] = lo.z; w_sm[base_w + 3u] = lo.w;
        w_sm[base_w + 16u] = hi.x; w_sm[base_w + 17u] = hi.y; w_sm[base_w + 18u] = hi.z; w_sm[base_w + 19u] = hi.w;

        for (var ai = 0u; ai < 4u; ai++) {
            let idx = tid + ai * 128u;
            let t = idx >> 3u;
            let k4 = idx & 7u;
            let v = load_act4(tok_start + t, block * 32u + k4 * 4u);
            let dst = t * 32u + k4 * 4u;
            a_sm[dst + 0u] = v.x; a_sm[dst + 1u] = v.y; a_sm[dst + 2u] = v.z; a_sm[dst + 3u] = v.w;
        }
        workgroupBarrier();

        for (var k = 0u; k < 32u; k += 8u) {
            let w0 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&w_sm, sg_m * 32u + k, 32u);
            let w1 = subgroupMatrixLoad<subgroup_matrix_left<f16, 8, 8>, row_major>(&w_sm, (sg_m + 8u) * 32u + k, 32u);
            {
                let a = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, col_major>(&a_sm, sg_t * 32u + k, 32u);
                c00 = subgroupMatrixMultiplyAccumulate(w0, a, c00);
                c10 = subgroupMatrixMultiplyAccumulate(w1, a, c10);
            }
            {
                let a = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, col_major>(&a_sm, (sg_t + 8u) * 32u + k, 32u);
                c01 = subgroupMatrixMultiplyAccumulate(w0, a, c01);
                c11 = subgroupMatrixMultiplyAccumulate(w1, a, c11);
            }
            {
                let a = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, col_major>(&a_sm, (sg_t + 16u) * 32u + k, 32u);
                c02 = subgroupMatrixMultiplyAccumulate(w0, a, c02);
                c12 = subgroupMatrixMultiplyAccumulate(w1, a, c12);
            }
            {
                let a = subgroupMatrixLoad<subgroup_matrix_right<f16, 8, 8>, col_major>(&a_sm, (sg_t + 24u) * 32u + k, 32u);
                c03 = subgroupMatrixMultiplyAccumulate(w0, a, c03);
                c13 = subgroupMatrixMultiplyAccumulate(w1, a, c13);
            }
        }
        workgroupBarrier();
    }

    subgroupMatrixStore<col_major>(&a_sm, sg_t * 32u + sg_m, c00, 32u);
    subgroupMatrixStore<col_major>(&a_sm, (sg_t + 8u) * 32u + sg_m, c01, 32u);
    subgroupMatrixStore<col_major>(&a_sm, (sg_t + 16u) * 32u + sg_m, c02, 32u);
    subgroupMatrixStore<col_major>(&a_sm, (sg_t + 24u) * 32u + sg_m, c03, 32u);
    subgroupMatrixStore<col_major>(&a_sm, sg_t * 32u + sg_m + 8u, c10, 32u);
    subgroupMatrixStore<col_major>(&a_sm, (sg_t + 8u) * 32u + sg_m + 8u, c11, 32u);
    subgroupMatrixStore<col_major>(&a_sm, (sg_t + 16u) * 32u + sg_m + 8u, c12, 32u);
    subgroupMatrixStore<col_major>(&a_sm, (sg_t + 24u) * 32u + sg_m + 8u, c13, 32u);
    workgroupBarrier();

    for (var oi = 0u; oi < 4u; oi++) {
        let idx = tid + oi * 128u;
        let r_off = (idx & 7u) * 4u;
        let t = idx >> 3u;
        let tok = tok_start + t;
        if (tok >= p.tokens) { continue; }
        let sm_base = t * 32u + r_off;
        for (var j = 0u; j < 4u; j++) {
            let r_idx = r_off + j;
            if (row_start + r_idx >= p.rows) { break; }
            let column = p.row_base + row_start + r_idx;
            let index = tok * p.output_width + column;
            var res = f32(a_sm[sm_base + j]);
            if (p.epilogue == 1u) { res += addend[column]; }
            if (p.epilogue == 2u) { res += addend[index]; }
            output[index] = res;
        }
    }
}
