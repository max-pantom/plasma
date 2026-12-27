struct Params {
    width: u32,
    tokens: u32,
}

@group(0) @binding(0) var<storage, read> left: array<f32>;
@group(0) @binding(1) var<storage, read> right: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x < p.width * p.tokens) {
        output[g.x] = (left[g.x] / (1.0 + exp(-left[g.x]))) * right[g.x];
    }
}
