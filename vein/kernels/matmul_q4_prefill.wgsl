// A 32-token by 32-row tile, with a 32-column shared reduction tile.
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

// Each lane reads a pair of activations and reuses its weight vector for both.
var<workgroup> activations: array<vec2<f32>, 16 * 33>;
var<workgroup> weights: array<f32, 32 * 32>;

fn load_activation(token: u32, column: u32) -> f32 {
    if (token < p.tokens && column < p.width) {
        return input[(p.input_token + token) * p.width + column];
    }
    return 0.0;
}

fn store_rows(token: u32, first_row: u32, sum: vec4<f32>) {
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

@compute @workgroup_size(8, 16)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let row_start = group.x * 32u;
    let token = group.y * 32u + local.y;
    let load_row = local.y * 2u + local.x / 4u;
    let word = local.x % 4u;
    let packed_column = word * 4u;
    let output_row = local.x * 4u;
    let blocks = (p.width + 31u) / 32u;
    let shifts = vec4<u32>(0u, 8u, 16u, 24u);
    var sum = vec4<f32>(0.0);
    var next_sum = vec4<f32>(0.0);
    for (var block = 0u; block < blocks; block++) {
        var low = vec4<f32>(0.0);
        var high = vec4<f32>(0.0);
        if (row_start + load_row < p.rows) {
            let index = (row_start + load_row) * blocks + block;
            let scale = unpack2x16float(scales[index / 2u])[index % 2u];
            let packed = vec4<u32>(quants[index * 4u + word]);
            low = (vec4<f32>((packed >> shifts) & vec4<u32>(15u)) - 8.0) * scale;
            high = (vec4<f32>((packed >> (shifts + 4u)) & vec4<u32>(15u)) - 8.0) * scale;
        }
        for (var j = 0u; j < 4u; j++) {
            weights[(packed_column + j) * 32u + load_row] = low[j];
            weights[(packed_column + j + 16u) * 32u + load_row] = high[j];
            let column = block * 32u + local.x * 4u + j;
            activations[local.y * 33u + local.x * 4u + j] =
                vec2<f32>(load_activation(token, column), load_activation(token + 16u, column));
        }
        workgroupBarrier();
        for (var k = 0u; k < 32u; k++) {
            let w = k * 32u + output_row;
            let panel = vec4<f32>(weights[w], weights[w + 1u], weights[w + 2u], weights[w + 3u]);
            let pair = activations[local.y * 33u + k];
            sum = fma(vec4<f32>(pair.x), panel, sum);
            next_sum = fma(vec4<f32>(pair.y), panel, next_sum);
        }
        workgroupBarrier();
    }

    store_rows(token, row_start + output_row, sum);
    store_rows(token + 16u, row_start + output_row, next_sum);
}
