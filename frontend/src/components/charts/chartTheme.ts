/** Chart colour system.
 *
 *  Two rules that are not negotiable here:
 *  1. A series' colour follows the *entity* (which engine + precision it is), never its
 *     rank in the current sort or filter. Filtering the table must not repaint the
 *     surviving lines, or the reader's memory of "orange = ONNX Runtime FP16" is broken.
 *  2. Categorical hues are assigned in a fixed, validated order and never cycled. The
 *     dark values are their own steps chosen against the dark surface, not an inversion.
 *
 *  Recharts writes colours into SVG presentation attributes, which do not understand
 *  `var(--x)`, so the palette is mirrored here as literal hex and selected by theme.
 */

import { useEffect, useState } from "react";

const LIGHT = {
  surface: "#fcfcfb",
  grid: "#e1e0d9",
  baseline: "#c3c2b7",
  ink: "#0b0b0b",
  ink2: "#52514e",
  muted: "#898781",
  series: ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"],
};

const DARK = {
  surface: "#1a1a19",
  grid: "#2c2c2a",
  baseline: "#383835",
  ink: "#ffffff",
  ink2: "#c3c2b7",
  muted: "#898781",
  series: ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"],
};

export type Palette = typeof LIGHT;

export function useChartTheme(): Palette {
  const query = "(prefers-color-scheme: dark)";
  const [dark, setDark] = useState(
    () => typeof window !== "undefined" && window.matchMedia(query).matches,
  );
  useEffect(() => {
    const mq = window.matchMedia(query);
    const onChange = (e: MediaQueryListEvent) => setDark(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);
  return dark ? DARK : LIGHT;
}

const ENGINE_ORDER = ["pytorch", "onnxruntime", "tensorrt"];
const PRECISION_ORDER = ["fp32", "tf32", "fp16", "int8"];

/** Stable slot for an (engine, precision) pair - the entity, not its rank. */
export function seriesSlot(engine: string, precision: string): number {
  const e = ENGINE_ORDER.indexOf(engine);
  const p = PRECISION_ORDER.indexOf(precision);
  if (e < 0 || p < 0) return 7;
  // Engines are grouped, precisions vary within: neighbouring slots stay distinguishable
  // because the palette order is validated pairwise.
  return (e * 2 + (p >= 2 ? 1 : 0)) % 8;
}

export function seriesColor(palette: Palette, engine: string, precision: string): string {
  return palette.series[seriesSlot(engine, precision)];
}

export const axisProps = (p: Palette) => ({
  stroke: p.baseline,
  tick: { fill: p.muted, fontSize: 11 },
  tickLine: false,
});
