// 16 grid, 1.5 stroke, square caps, mitred corners.
const svg = (d: string) => `<svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true"><path d="${d}"/></svg>`;

export const ICONS = {
  copy: svg("M5.5 5.5H13.5V13.5H5.5ZM2.5 10.5V2.5H10.5"),
  refresh: svg("M13.5 8V11.5H4.5M6.5 9.5 4.5 11.5 6.5 13.5M2.5 8V4.5H11.5M9.5 2.5 11.5 4.5 9.5 6.5"),
  trash: svg("M2 4.5H14M6 4.5V2.5H10V4.5M3.5 4.5 4.5 13.5H11.5L12.5 4.5M6.5 7V11M9.5 7V11"),
  download: svg("M8 2V9.5M4.5 6.5 8 10 11.5 6.5M2.5 11V13.5H13.5V11"),
  play: svg("M4.5 2.5 13 8 4.5 13.5Z"),
  warning: svg("M8 2 14.5 13.5H1.5ZM8 6.5V9.5M8 11.25V11.75"),
  close: svg("M3.5 3.5 12.5 12.5M12.5 3.5 3.5 12.5"),
  edit: svg("M2.5 13.5 3.5 10 11 2.5 13.5 5 6 12.5ZM9 4.5 11.5 7"),
};
export type IconName = keyof typeof ICONS;
