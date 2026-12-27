// The f16 twin of matmul_q4_prefill: a 32-token by 32-row tile.
// A Q4 weight is an integer code (nibble - 8) times one scale per 32 columns.
// The codes are exact in f16, so the shared panel holds unscaled codes at half
// the size and each 32-column partial sum is scaled once in f32. Activations,
// sums and outputs stay f32.
enable f16;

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
var<workgroup> codes: array<f16, 32 * 32>;
var<workgroup> factors: array<f32, 32>;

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
    let pairs = local.y * 33u;
    let blocks = (p.width + 31u) / 32u;
    let shifts = vec4<u32>(0u, 8u, 16u, 24u);
    var sum = vec4<f32>(0.0);
    var next_sum = vec4<f32>(0.0);
    for (var block = 0u; block < blocks; block++) {
        var low = vec4<f32>(0.0);
        var high = vec4<f32>(0.0);
        if (row_start + load_row < p.rows) {
            let index = (row_start + load_row) * blocks + block;
            if (word == 0u) { factors[load_row] = unpack2x16float(scales[index / 2u])[index % 2u]; }
            let packed = vec4<u32>(quants[index * 4u + word]);
            low = vec4<f32>((packed >> shifts) & vec4<u32>(15u)) - 8.0;
            high = vec4<f32>((packed >> (shifts + 4u)) & vec4<u32>(15u)) - 8.0;
        }
        for (var j = 0u; j < 4u; j++) {
            codes[(packed_column + j) * 32u + load_row] = f16(low[j]);
            codes[(packed_column + j + 16u) * 32u + load_row] = f16(high[j]);
            let column = block * 32u + local.x * 4u + j;
            activations[pairs + local.x * 4u + j] =
                vec2<f32>(load_activation(token, column), load_activation(token + 16u, column));
        }
        workgroupBarrier();
        // The 32 columns of the tile, unrolled by hand: a loop is slower here, and
        // so is a helper function.
        var part = vec4<f32>(0.0);
        var next_part = vec4<f32>(0.0);
        { let w = 0u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 0u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 32u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 1u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 64u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 2u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 96u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 3u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 128u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 4u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 160u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 5u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 192u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 6u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 224u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 7u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 256u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 8u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 288u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 9u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 320u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 10u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 352u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 11u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 384u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 12u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 416u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 13u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 448u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 14u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 480u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 15u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 512u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 16u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 544u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 17u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 576u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 18u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 608u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 19u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 640u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 20u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 672u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 21u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 704u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 22u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 736u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 23u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 768u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 24u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 800u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 25u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 832u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 26u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 864u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 27u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 896u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 28u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 928u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 29u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 960u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 30u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        { let w = 992u + output_row; let c = vec4<f32>(vec4<f16>(codes[w], codes[w + 1u], codes[w + 2u], codes[w + 3u])); let a = activations[pairs + 31u]; part = fma(vec4<f32>(a.x), c, part); next_part = fma(vec4<f32>(a.y), c, next_part); }
        // Rows past the end keep a stale factor; store_rows never writes them.
        let factor = vec4<f32>(factors[output_row], factors[output_row + 1u],
            factors[output_row + 2u], factors[output_row + 3u]);
        sum = fma(factor, part, sum);
        next_sum = fma(factor, next_part, next_sum);
        workgroupBarrier();
    }

    store_rows(token, row_start + output_row, sum);
    store_rows(token + 16u, row_start + output_row, next_sum);
}
