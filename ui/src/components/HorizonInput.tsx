import React from "react";
import { useStore } from "../store/useStore";

export default function HorizonInput() {
  const { horizon, set } = useStore();
  return (
    <div className="rounded-2xl border bg-white/70 dark:bg-zinc-900/70 p-4 shadow-sm">
      <label className="text-xs font-medium text-zinc-500">
        Prediction Horizon (days)
      </label>
      <div className="mt-2 flex items-center gap-3">
        <input
          type="range"
          min={1}
          max={30}
          step={1}
          value={horizon}
          onChange={(e) => set({ horizon: parseInt(e.target.value) })}
          className="w-full"
        />
        <div className="w-10 text-center font-semibold">{horizon}</div>
      </div>
    </div>
  );
}
