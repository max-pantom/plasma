// tile: 32 32
// Experimental subgroup-matrix fused Q4 prefill gate+up+SwiGLU in f32 (32 rows x 32 tokens).
// Requires chromium-experimental-subgroup-matrix with 8x8x8 f32->f32 config and
// 32-lane subgroups (4 subgroups x 16x16 gate+up tile per subgroup).
enable chromium_experimental_subgroup_matrix;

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

var<workgroup> wg_sm: array<f32, 1024>;
var<workgroup> wu_sm: array<f32, 1024>;
var<workgroup> a_sm: array<f32, 1024>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_id) sg_id: u32,
) {
    let row_start = group.x * 32u;
    let tok_start = group.y * 32u;
    let blocks = (p.width + 31u) >> 5u;
    let w4 = p.width >> 2u;
    let sg_m = (sg_id & 1u) * 16u;
    let sg_t = (sg_id >> 1u) * 16u;
    let r = tid >> 2u;
    let wd = tid & 3u;
    let sh = vec4<u32>(0u, 8u, 16u, 24u);

    var cg00 = subgroup_matrix_result<f32, 8, 8>(0.0);
    var cg01 = subgroup_matrix_result<f32, 8, 8>(0.0);
    var cg10 = subgroup_matrix_result<f32, 8, 8>(0.0);
    var cg11 = subgroup_matrix_result<f32, 8, 8>(0.0);
    var cu00 = subgroup_matrix_result<f32, 8, 8>(0.0);
    var cu01 = subgroup_matrix_result<f32, 8, 8>(0.0);
    var cu10 = subgroup_matrix_result<f32, 8, 8>(0.0);
    var cu11 = subgroup_matrix_result<f32, 8, 8>(0.0);

    for (var block = 0u; block < blocks; block++) {
        var glo = vec4<f32>(0.0);
        var ghi = vec4<f32>(0.0);
        var ulo = vec4<f32>(0.0);
        var uhi = vec4<f32>(0.0);
        if (row_start + r < p.rows) {
            let bidx = (row_start + r) * blocks + block;
            let qg = gate_quants[(bidx << 2u) | wd];
            let qu = up_quants[(bidx << 2u) | wd];
            let scg = unpack2x16float(gate_scales[bidx >> 1u])[bidx & 1u];
            let scu = unpack2x16float(up_scales[bidx >> 1u])[bidx & 1u];
            glo = (vec4<f32>((vec4<u32>(qg) >> sh) & vec4<u32>(15u)) - 8.0) * scg;
            ghi = (vec4<f32>((vec4<u32>(qg) >> (sh + 4u)) & vec4<u32>(15u)) - 8.0) * scg;
            ulo = (vec4<f32>((vec4<u32>(qu) >> sh) & vec4<u32>(15u)) - 8.0) * scu;
            uhi = (vec4<f32>((vec4<u32>(qu) >> (sh + 4u)) & vec4<u32>(15u)) - 8.0) * scu;
        }
        let base_w = r * 32u + wd * 4u;
        wg_sm[base_w + 0u] = glo.x; wg_sm[base_w + 1u] = glo.y; wg_sm[base_w + 2u] = glo.z; wg_sm[base_w + 3u] = glo.w;
        wg_sm[base_w + 16u] = ghi.x; wg_sm[base_w + 17u] = ghi.y; wg_sm[base_w + 18u] = ghi.z; wg_sm[base_w + 19u] = ghi.w;
        wu_sm[base_w + 0u] = ulo.x; wu_sm[base_w + 1u] = ulo.y; wu_sm[base_w + 2u] = ulo.z; wu_sm[base_w + 3u] = ulo.w;
        wu_sm[base_w + 16u] = uhi.x; wu_sm[base_w + 17u] = uhi.y; wu_sm[base_w + 18u] = uhi.z; wu_sm[base_w + 19u] = uhi.w;

        for (var ai = 0u; ai < 2u; ai++) {
            let idx = tid + ai * 128u;
            let t = idx >> 3u;
            let k4 = idx & 7u;
            let tok = tok_start + t;
            let col4 = (block << 3u) + k4;
            var v = vec4<f32>(0.0);
            if (tok < p.tokens && col4 < w4) {
                v = input[(p.input_token + tok) * w4 + col4];
            }
            let dst = t * 32u + k4 * 4u;
            a_sm[dst + 0u] = v.x; a_sm[dst + 1u] = v.y; a_sm[dst + 2u] = v.z; a_sm[dst + 3u] = v.w;
        }
        workgroupBarrier();

        for (var k = 0u; k < 32u; k += 8u) {
            let wg0 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>, row_major>(&wg_sm, sg_m * 32u + k, 32u);
            let wg1 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>, row_major>(&wg_sm, (sg_m + 8u) * 32u + k, 32u);
            let wu0 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>, row_major>(&wu_sm, sg_m * 32u + k, 32u);
            let wu1 = subgroupMatrixLoad<subgroup_matrix_left<f32, 8, 8>, row_major>(&wu_sm, (sg_m + 8u) * 32u + k, 32u);
            {
                let a = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>, col_major>(&a_sm, sg_t * 32u + k, 32u);
                cg00 = subgroupMatrixMultiplyAccumulate(wg0, a, cg00);
                cg10 = subgroupMatrixMultiplyAccumulate(wg1, a, cg10);
                cu00 = subgroupMatrixMultiplyAccumulate(wu0, a, cu00);
                cu10 = subgroupMatrixMultiplyAccumulate(wu1, a, cu10);
            }
            {
                let a = subgroupMatrixLoad<subgroup_matrix_right<f32, 8, 8>, col_major>(&a_sm, (sg_t + 8u) * 32u + k, 32u);
                cg01 = subgroupMatrixMultiplyAccumulate(wg0, a, cg01);
                cg11 = subgroupMatrixMultiplyAccumulate(wg1, a, cg11);
                cu01 = subgroupMatrixMultiplyAccumulate(wu0, a, cu01);
                cu11 = subgroupMatrixMultiplyAccumulate(wu1, a, cu11);
            }
        }
        workgroupBarrier();
    }

    subgroupMatrixStore<col_major>(&wg_sm, sg_t * 32u + sg_m, cg00, 32u);
    subgroupMatrixStore<col_major>(&wg_sm, (sg_t + 8u) * 32u + sg_m, cg01, 32u);
    subgroupMatrixStore<col_major>(&wg_sm, sg_t * 32u + sg_m + 8u, cg10, 32u);
    subgroupMatrixStore<col_major>(&wg_sm, (sg_t + 8u) * 32u + sg_m + 8u, cg11, 32u);
    subgroupMatrixStore<col_major>(&wu_sm, sg_t * 32u + sg_m, cu00, 32u);
    subgroupMatrixStore<col_major>(&wu_sm, (sg_t + 8u) * 32u + sg_m, cu01, 32u);
    subgroupMatrixStore<col_major>(&wu_sm, sg_t * 32u + sg_m + 8u, cu10, 32u);
    subgroupMatrixStore<col_major>(&wu_sm, (sg_t + 8u) * 32u + sg_m + 8u, cu11, 32u);
    workgroupBarrier();

    for (var oi = 0u; oi < 2u; oi++) {
        let idx = tid + oi * 128u;
        let r_off = (idx & 7u) * 4u;
        let t = idx >> 3u;
        let tok = tok_start + t;
        if (tok >= p.tokens) { continue; }
        let sm_base = t * 32u + r_off;
        for (var j = 0u; j < 4u; j++) {
            let r_idx = r_off + j;
            if (row_start + r_idx >= p.rows) { break; }
            let g = wg_sm[sm_base + j];
            let u = wu_sm[sm_base + j];
            output[tok * p.output_width + p.row_base + row_start + r_idx] = (g / (1.0 + exp(-g))) * u;
        }
    }
}
