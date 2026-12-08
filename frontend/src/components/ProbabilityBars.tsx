import type { ClassProbability } from "../api/types";
import { classColor } from "./ui";

/** Probability bar chart. Takes ranked classes straight from the API. */
export default function ProbabilityBars({
  ranked,
  showNumbers = true,
}: {
  ranked: ClassProbability[];
  showNumbers?: boolean;
}) {
  const max = Math.max(...ranked.map((row) => row.probability), 0.001);

  return (
    <ul className="space-y-2.5">
      {ranked.map((row) => (
        <li key={row.name}>
          <div className="mb-1 flex items-baseline justify-between gap-3 text-sm">
            <span className="flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-sm" style={{ background: classColor(row.name) }} />
              <span className="font-medium">{row.label}</span>
            </span>
            {showNumbers && (
              <span className="tabular-nums text-slate-300">
                {(row.probability * 100).toFixed(row.probability < 0.005 ? 2 : 1)}%
              </span>
            )}
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-white/5">
            <div
              className="h-full rounded-full transition-[width] duration-500"
              style={{
                width: `${Math.max(row.probability / max * 100, 1.5)}%`,
                background: classColor(row.name),
                opacity: row.probability / max > 0.9 ? 1 : 0.55,
              }}
            />
          </div>
        </li>
      ))}
    </ul>
  );
}
