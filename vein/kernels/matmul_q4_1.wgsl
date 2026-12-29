struct Params {
    width: u32,
    rows: u32,
    tokens: u32,
    input_token: u32,
    output_width: u32,
    row_base: u32,
    epilogue: u32,
}

@group(0) @binding(0) var<storage, read> quants: array<u32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> addend: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> scratch: array<f32, 128>;

fn byte_at(i: u32) -> u32 {
    return (quants[i / 4u] >> (8u * (i % 4u))) & 255u;
}

@compute @workgroup_size(32, 4)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    let row = group.x * 4u + local.y;
    let i = local.y * 32u + lane;
    var sum = 0.0;
    if (row < p.rows) {
        for (var col = lane; col < p.width; col += 32u) {
            let block = (row * (p.width / 32u) + col / 32u) * 5u;
            let dm = unpack2x16float(quants[block]);
            let q = (byte_at(block * 4u + 4u + lane % 16u) >> (4u * (lane / 16u))) & 15u;
            let weight = dm.x * f32(q) + dm.y;
            sum = fma(weight, input[group.y * p.width + col], sum);
        }
    }
    scratch[i] = sum;
    workgroupBarrier();
    for (var step = 16u; step > 0u; step /= 2u) {
        if (lane < step) { scratch[i] += scratch[i + step]; }
        workgroupBarrier();
    }
    if (lane == 0u && row < p.rows) {
        let dst = group.y * p.output_width + p.row_base + row;
        var result = scratch[i];
        if (p.epilogue == 2u) { result += addend[dst]; }
        output[dst] = result;
    }
}
