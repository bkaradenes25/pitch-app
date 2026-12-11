/** One colour per pitch type, shared by the 3D view and the page background (no three.js import here). */
const PITCH_COLORS: Record<string, number> = {
  FF: 0xe05252, SI: 0xe0884a, FC: 0xd9b84a, SL: 0x7ac74f, ST: 0x4fc7a8, SV: 0x4fa8c7,
  CU: 0x4f7ac7, KC: 0x6a4fc7, CH: 0xa84fc7, FS: 0xc74f9a, KN: 0x999999,
};
export const pitchColor = (type?: string | null): number => (type && PITCH_COLORS[type]) || 0xdddddd;
export const pitchColorCss = (type?: string | null): string => "#" + pitchColor(type).toString(16).padStart(6, "0");
