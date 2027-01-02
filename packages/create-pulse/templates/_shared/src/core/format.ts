export function formatBytes(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return "–";
  if (n >= 1e9) return (n / 1e9).toFixed(2) + " GB";
  if (n >= 1e6) return n >= 1e8 && n % 1e6 === 0 ? n / 1e6 + " MB" : (n / 1e6).toFixed(1) + " MB";
  return Math.max(1, Math.round(n / 1e3)) + " KB";
}
export const formatShort = (n: number) => (n >= 1e9 ? (n / 1e9).toFixed(1) + " GB" : Math.round(n / 1e6) + " MB");
export const formatMs = (ms: number) => (!Number.isFinite(ms) || ms <= 0 ? "–" : ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : ms.toFixed(0) + " ms");
export const formatLeft = (s: number) => (s < 60 ? `${Math.max(1, Math.round(s))} s left` : s < 3600 ? `${Math.round(s / 60)} min left` : `${(s / 3600).toFixed(1)} h left`);
