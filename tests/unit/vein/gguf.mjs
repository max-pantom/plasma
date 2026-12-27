// Only the header and explicitly requested tensor rows are read.
export async function openGguf(file) {
  const header = new DataView(await file.slice(0, 16 * 1024 * 1024).arrayBuffer());
  const decoder = new TextDecoder();
  let offset = 0;
  function read(method, width) {
    const value = header[method](offset, true);
    offset += width;
    return value;
  }
  const u32 = () => read('getUint32', 4);
  const u64 = () => {
    const value = Number(read('getBigUint64', 8));
    if (!Number.isSafeInteger(value)) throw Error('GGUF integer exceeds JS precision');
    return value;
  };
  function string() {
    const length = u64();
    const result = decoder.decode(new Uint8Array(header.buffer, offset, length));
    offset += length;
    return result;
  }
  function value(type, keep) {
    if (type === 8) {
      if (keep) return string();
      const length = u64();
      offset += length;
      return;
    }
    if (type === 9) {
      const subtype = u32();
      const length = u64();
      if (keep) return Array.from({ length }, () => value(subtype, true));
      for (let i = 0; i < length; i++) value(subtype, false);
      return;
    }
    const scalars = [
      ['getUint8', 1], ['getInt8', 1], ['getUint16', 2], ['getInt16', 2],
      ['getUint32', 4], ['getInt32', 4], ['getFloat32', 4], ['getUint8', 1],
      null, null, ['getBigUint64', 8], ['getBigInt64', 8], ['getFloat64', 8],
    ];
    const [method, width] = scalars[type];
    if (keep) return Number(read(method, width));
    offset += width;
  }
  if (u32() !== 0x46554747 || u32() !== 3) throw Error('Expected GGUF v3');
  const tensorCount = u64();
  const metadataCount = u64();
  const meta = {};
  for (let i = 0; i < metadataCount; i++) {
    const key = string();
    const type = u32();
    const keep = type !== 9;
    const entry = value(type, keep);
    if (keep) meta[key] = entry;
  }
  const tensors = {};
  for (let i = 0; i < tensorCount; i++) {
    const name = string();
    const shape = Array.from({ length: u32() }, u64);
    tensors[name] = { shape, type: u32(), offset: u64() };
  }
  const alignment = meta['general.alignment'] ?? 32;
  const dataStart = Math.ceil(offset / alignment) * alignment;
  async function rows(name, first, count) {
    const { shape: [width, rows = 1], type, offset } = tensors[name];
    const rowBytes = type === 0 ? width * 4 : width / 32 * ({ 2: 18, 8: 34 })[type];
    const start = dataStart + offset + first * rowBytes;
    const end = start + count * rowBytes;
    if (!Number.isInteger(rowBytes) || first + count > rows || end > file.size) {
      throw Error(`Invalid or unsupported tensor slice ${name}`);
    }
    return new Uint8Array(await file.slice(start, end).arrayBuffer());
  }
  return { meta, tensors, rows };
}

// CPU reference reads the original byte stream independently of the GPU layout.
export function half(bits) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 31;
  const fraction = (bits & 1023) / 1024;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return exponent ? sign * 2 ** (exponent - 15) * (1 + fraction) :
    sign * 2 ** -14 * fraction;
}
export function weightReader(bytes, bits) {
  const stride = bits === 4 ? 18 : 34;
  return index => {
    const base = Math.floor(index / 32) * stride;
    const i = index % 32;
    const scale = half(bytes[base] + 256 * bytes[base + 1]);
    const code = bytes[base + 2 + (bits === 4 ? i % 16 : i)];
    const quant = bits === 4 ? (i < 16 ? code % 16 : Math.floor(code / 16)) - 8 :
      code >= 128 ? code - 256 : code;
    return scale * quant;
  };
}
export function splitBlocks(bytes, bits) {
  const payload = bits === 4 ? 16 : 32;
  const count = bytes.length / (payload + 2);
  const scales = new Uint8Array(Math.ceil(count / 2) * 4);
  const quants = new Uint8Array(count * payload);
  for (let block = 0; block < count; block++) {
    const start = block * (payload + 2);
    scales.set(bytes.subarray(start, start + 2), block * 2);
    quants.set(bytes.subarray(start + 2, start + 2 + payload), block * payload);
  }
  return [scales, quants];
}
