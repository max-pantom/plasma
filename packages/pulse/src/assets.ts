// The WGSL kernels travel inside the package as JavaScript strings (kernels.js, written by the build script), so they
// work with every bundler and need no URL. Pulse's engine fetches kernels by URL, so each load makes short-lived
// blob: URLs for the manifest and the shaders and revokes them afterwards.
import { files, manifest } from "./kernels.js";

export async function withKernels<T>(override: string | URL | null | undefined, run: (kernelsUrl: string | URL) => Promise<T>): Promise<T> {
  if (override) return run(override);
  const urls: string[] = [];
  const blob = (text: string, type: string) => {
    const url = URL.createObjectURL(new Blob([text], { type }));
    urls.push(url);
    return url;
  };
  try {
    const parsed = JSON.parse(manifest);
    const list = ((parsed.kernels ?? parsed) as { file: string }[]).map((kernel) => ({ ...kernel, file: blob(files[kernel.file], "text/plain") }));
    return await run(blob(JSON.stringify(list), "application/json"));
  } finally {
    for (const url of urls) URL.revokeObjectURL(url);
  }
}
