struct Params {
    width: u32,
    input_token: u32,
    epsilon: f32,
}

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> sums: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let base = (p.input_token + group.x) * p.width;
    var sum = 0.0;
    for (var i = lane; i < p.width; i += 128u) {
        let x = input[base + i];
        sum = fma(x, x, sum);
    }
    sums[lane] = sum;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step /= 2u) {
        if (lane < step) { sums[lane] += sums[lane + step]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(sums[0] / f32(p.width) + p.epsilon);
    for (var i = lane; i < p.width; i += 128u) {
        output[group.x * p.width + i] = input[base + i] * inv * weight[i];
    }
}
