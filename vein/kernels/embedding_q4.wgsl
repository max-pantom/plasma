struct Params {
    width: u32,
    tokens: u32,
    row_base: u32,
    rows: u32,
}

@group(0) @binding(0) var<storage, read> scales: array<u32>;
@group(0) @binding(1) var<storage, read> quants: array<u32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

fn code_at(block: u32, i: u32) -> f32 {
    let word = quants[block * 4u + (i % 16u) / 4u];
    let code = (word >> ((i % 4u) * 8u + (i / 16u) * 4u)) & 15u;
    return f32(i32(code) - 8);
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.width || g.y >= p.tokens) { return; }
    let id = ids[g.y];
    if (id < p.row_base || id - p.row_base >= p.rows) { return; }
    let blocks = (p.width + 31u) / 32u;
    let block = (id - p.row_base) * blocks + g.x / 32u;
    let scale = unpack2x16float(scales[block / 2u])[block % 2u];
    output[g.y * p.width + g.x] = scale * code_at(block, g.x % 32u);
}
