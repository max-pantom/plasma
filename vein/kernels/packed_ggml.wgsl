// Direct GGML blocks. The embedding and product paths share the same decoder.
struct Params {
    width: u32,
    rows: u32,
    tokens: u32,
    format: u32,
    output_width: u32,
    row_base: u32,
    epilogue: u32, // 0 plain, 1 bias, 2 residual, 3 embedding lookup
}

@group(0) @binding(0) var<storage, read> quants: array<u32>;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read> addend: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

fn byte_at(i: u32) -> u32 {
    return (quants[i / 4u] >> (8u * (i % 4u))) & 255u;
}

fn half_at(i: u32) -> f32 {
    return unpack2x16float(quants[i / 4u])[(i / 2u) % 2u];
}

fn weight(row: u32, col: u32) -> f32 {
    if (p.format == 6u) {
        // Q5_0: fp16 scale, 32 high bits, then 16 pairs of low nibbles.
        let block = (row * (p.width / 32u) + col / 32u) * 22u;
        let j = col % 32u;
        let hi = (byte_at(block + 2u + j / 8u) >> (j % 8u)) & 1u;
        let lo = (byte_at(block + 6u + j % 16u) >> (4u * (j / 16u))) & 15u;
        return half_at(block) * f32(i32(lo | (hi << 4u)) - 16);
    }
    let index = row * (p.width / 256u) + col / 256u;
    let j = col % 256u;
    if (p.format == 12u) {
        // Q4_K: two fp16 factors and eight pairs of six-bit scales/minima.
        let block = index * 144u;
        let dm = unpack2x16float(quants[block / 4u]);
        let group = j / 32u;
        let s = byte_at(block + 4u + group % 4u);
        let m = byte_at(block + 8u + group % 4u);
        let low = byte_at(block + 12u + group % 4u);
        let scale = select(s & 63u, (low & 15u) | ((s >> 6u) << 4u), group >= 4u);
        let minimum = select(m & 63u, (low >> 4u) | ((m >> 6u) << 4u), group >= 4u);
        let pair = byte_at(block + 16u + (group / 2u) * 32u + j % 32u);
        let q = (pair >> (4u * (group % 2u))) & 15u;
        return dm.x * f32(scale * q) - dm.y * f32(minimum);
    }
    // Q6_K: signed scales per 16 values, packed in two groups of 128.
    let block = index * 210u;
    let quarter = (j / 32u) % 4u;
    let lo = byte_at(block + (j / 128u) * 64u + j % 64u);
    let hi = byte_at(block + 128u + (j / 128u) * 32u + j % 32u);
    let q = ((lo >> (4u * (quarter / 2u))) & 15u) | (((hi >> (2u * quarter)) & 3u) << 4u);
    let scale = i32(byte_at(block + 192u + j / 16u) ^ 128u) - 128;
    return half_at(block + 208u) * f32(scale * (i32(q) - 32));
}

var<workgroup> scratch: array<f32, 128>;

@compute @workgroup_size(32, 4)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let i = local.y * 32u + local.x;
    if (p.epilogue == 3u) {
        let col = group.x * 128u + i;
        let row = input[group.y] - p.row_base;
        if (row < p.rows && col < p.width) {
            output[group.y * p.width + col] = weight(row, col);
        }
        return;
    }
    let row = group.x * 4u + local.y;
    var sum = 0.0;
    if (row < p.rows) {
        for (var col = local.x; col < p.width; col += 32u) {
            sum = fma(weight(row, col), bitcast<f32>(input[group.y * p.width + col]), sum);
        }
    }
    scratch[i] = sum;
    workgroupBarrier();
    for (var step = 16u; step > 0u; step /= 2u) {
        if (local.x < step) { scratch[i] += scratch[i + step]; }
        workgroupBarrier();
    }
    if (local.x == 0u && row < p.rows) {
        let dst = group.y * p.output_width + p.row_base + row;
        var result = scratch[i];
        if (p.epilogue == 1u) { result += addend[p.row_base + row]; }
        if (p.epilogue == 2u) { result += addend[dst]; }
        output[dst] = result;
    }
}
