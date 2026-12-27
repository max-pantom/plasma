requires subgroup_id;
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

// Each subgroup owns a row and reduces independently. A subgroup may
// consume more than one row on devices with fewer than four per group.
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(subgroup_id) subgroup: u32,
        @builtin(num_subgroups) subgroup_count: u32,
        @builtin(subgroup_size) size: u32,
        @builtin(subgroup_invocation_id) lane: u32) {
    let first_row = group.x * 4u;
    let blocks = (p.width + 31u) / 32u;
    let shifts = vec4<u32>(0u, 8u, 16u, 24u);
    for (var r = subgroup; r < 4u && first_row + r < p.rows; r += subgroup_count) {
        let row = first_row + r;
        var sum = 0.0;
        for (var index = lane; index < blocks * 4u; index += size) {
            let block_in_row = index / 4u;
            let word = index % 4u;
            let block = row * blocks + block_in_row;
            let scale = unpack2x16float(scales[block / 2u])[block % 2u];
            let packed = quants[block * 4u + word];
            let low = vec4<f32>((vec4<u32>(packed) >> shifts) & vec4<u32>(15u)) - 8.0;
            let high = vec4<f32>((vec4<u32>(packed) >> (shifts + 4u)) & vec4<u32>(15u)) - 8.0;
            let column = block_in_row * 32u + word * 4u;
            let at = p.input_token * p.width;
            let partial = dot(low, load4(at, column)) + dot(high, load4(at, column + 16u));
            sum = fma(scale, partial, sum);
        }
        var result = subgroupAdd(sum);
        if (subgroupElect()) {
            let out_index = p.row_base + row;
            if (p.epilogue != 0u) { result += addend[out_index]; }
            output[out_index] = result;
        }
    }
}
