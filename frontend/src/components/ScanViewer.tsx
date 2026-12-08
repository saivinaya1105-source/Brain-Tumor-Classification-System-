import { useState } from "react";

export interface ImageView {
  image_url: string | null;
  heatmap_url: string | null;
}

/**
 * Shows the greyscale scan with the saved heat-map overlay cross-faded on top,
 * so the opacity of the saliency layer can be dialled down by hand.
 */
export default function ScanViewer({
  views,
  method,
  height = 380,
}: {
  views: ImageView;
  method?: string;
  height?: number;
}) {
  const [opacity, setOpacity] = useState(0.75);
  const [showHeat, setShowHeat] = useState(true);

  if (!views.image_url) {
    return (
      <div
        className="flex items-center justify-center rounded-lg border border-dashed border-white/10 bg-black/20 text-sm text-slate-500"
        style={{ height }}
      >
        No image stored for this prediction
      </div>
    );
  }

  const hasHeat = Boolean(views.heatmap_url) && views.heatmap_url !== views.image_url;

  return (
    <div>
      <div
        className="relative overflow-hidden rounded-lg border border-white/10 bg-black"
        style={{ height }}
      >
        <img
          src={views.image_url}
          alt="MRI slice"
          className="absolute inset-0 h-full w-full object-contain"
        />
        {hasHeat && (
          <img
            src={views.heatmap_url!}
            alt="Heat-map overlay"
            className="absolute inset-0 h-full w-full object-contain transition-opacity"
            style={{ opacity: showHeat ? opacity : 0 }}
          />
        )}
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-3">
        <button
          type="button"
          className="btn-ghost"
          aria-pressed={showHeat}
          onClick={() => setShowHeat((v) => !v)}
          disabled={!hasHeat}
        >
          {showHeat ? "Hide" : "Show"} overlay
        </button>
        <label className="flex flex-1 items-center gap-3 text-xs text-slate-400">
          <span className="whitespace-nowrap">Overlay opacity</span>
          <input
            type="range"
            min={0}
            max={100}
            value={Math.round(opacity * 100)}
            onChange={(event) => {
              setOpacity(Number(event.target.value) / 100);
              setShowHeat(true);
            }}
            disabled={!hasHeat}
            className="h-1 w-full min-w-24 accent-scan-500"
          />
          <span className="tabular-nums w-9 text-right">{Math.round(opacity * 100)}%</span>
        </label>
      </div>
      {method && <p className="mt-2 text-xs text-slate-500">Attribution method: {method}</p>}
      {!hasHeat && (
        <p className="mt-1 text-xs text-slate-500">
          This prediction has no separate heat-map image; only the scan is available.
        </p>
      )}
    </div>
  );
}
