struct Params { bias: u32 }
@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(1)
fn sum() { out[0] = a[0] + b[0] + params.bias; }
