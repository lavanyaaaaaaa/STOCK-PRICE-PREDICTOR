import React from "react";
import { Plus } from "lucide-react";
import { useStore } from "../store/useStore";

export default function SymbolPicker() {
  const { symbols, selected, adding, set, addSymbol } = useStore();

  return (
    <div className="rounded-2xl border bg-white/70 dark:bg-zinc-900/70 p-4 shadow-sm">
      <label className="text-xs font-medium text-zinc-500">Select Symbol</label>
      <div className="mt-2 flex gap-2">
        <select
          className="w-full rounded-xl border px-3 py-2 bg-white dark:bg-zinc-900"
          value={selected}
          onChange={(e) => set({ selected: e.target.value })}
        >
          {symbols.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </div>
      <div className="mt-3 flex gap-2">
        <input
          value={adding}
          onChange={(e) => set({ adding: e.target.value })}
          placeholder="Add symbol..."
          className="flex-1 rounded-xl border px-3 py-2 bg-white dark:bg-zinc-900"
        />
        <button
          onClick={addSymbol}
          className="inline-flex items-center gap-2 rounded-xl bg-zinc-900 text-white px-3 py-2 hover:opacity-90"
        >
          <Plus className="h-4 w-4" />
          Add
        </button>
      </div>
    </div>
  );
}
