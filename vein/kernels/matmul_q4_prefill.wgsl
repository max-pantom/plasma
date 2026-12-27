// Four independent output rows, 32 lanes per row. Four lanes share one block.
// A prefill group reuses each unpacked weight word across four tokens.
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

var<workgroup> scratch: array<vec4<f32>, 128>;

fn load4(base: u32, column: u32) -> vec4<f32> {
    // A partial final block is zero-padded on the activation side.
    let at = base + column;
    if (column + 3u < p.width) {
        return vec4<f32>(input[at], input[at + 1u], input[at + 2u], input[at + 3u]);
    }
    var tail = vec4<f32>(0.0);
    for (var i = 0u; i < 4u && column + i < p.width; i++) {
        tail[i] = input[at + i];
    }
    return tail;
}

@compute @workgroup_size(32, 4)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    let row_lane = local.y;
    let row = group.x * 4u + row_lane;
    let blocks = (p.width + 31u) / 32u;
    let word = lane % 4u;
    let shifts = vec4<u32>(0u, 8u, 16u, 24u);
    var sum = vec4<f32>(0.0);
    for (var block_in_row = lane / 4u; row < p.rows && block_in_row < blocks; block_in_row += 8u) {
        let block = row * blocks + block_in_row;
        let scale = unpack2x16float(scales[block / 2u])[block % 2u];
        let packed = quants[block * 4u + word];
        let low = vec4<f32>((vec4<u32>(packed) >> shifts) & vec4<u32>(15u)) - 8.0;
        let high = vec4<f32>((vec4<u32>(packed) >> (shifts + 4u)) & vec4<u32>(15u)) - 8.0;
        let column = block_in_row * 32u + word * 4u;
        for (var t = 0u; t < 4u; t++) {
            let token = group.y * 4u + t;
            if (token < p.tokens) {
                let at = (p.input_token + token) * p.width;
                let partial = dot(low, load4(at, column)) + dot(high, load4(at, column + 16u));
                sum[t] = fma(scale, partial, sum[t]);
            }
        }
    }
    scratch[row_lane * 32u + lane] = sum;
    workgroupBarrier();
    for (var step = 16u; step != 0u; step /= 2u) {
        if (lane < step) {
            scratch[row_lane * 32u + lane] += scratch[row_lane * 32u + lane + step];
        }
        workgroupBarrier();
    }
    if (lane == 0u && row < p.rows) {
        for (var t = 0u; t < 4u; t++) {
            let token = group.y * 4u + t;
            if (token < p.tokens) {
                let out_index = token * p.output_width + p.row_base + row;
                var result = scratch[row_lane * 32u + lane][t];
                if (p.epilogue == 1u) { result += addend[p.row_base + row]; }
                if (p.epilogue == 2u) { result += addend[out_index]; }
                output[out_index] = result;
            }
        }
    }
}
