import React, { useState } from "react";
import { useStore } from "../store/useStore";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

export default function BacktestPanel() {
  const { selected, horizon } = useStore();
  const [cost, setCost] = useState(10);
  const [pth, setPth] = useState(0.55);
  const [out, setOut] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true); setOut(null);
    const url = `${API_BASE}/backtest?symbol=${encodeURIComponent(selected)}&horizon_days=${horizon}&cost_bps=${cost}&probability_threshold=${pth}`;
    const r = await fetch(url);
    const data = await r.json();
    setOut(data);
    setLoading(false);
  }

  return (
    <div className="rounded-2xl border bg-white/70 dark:bg-zinc-900/70 p-4 shadow-sm space-y-3">
      <div className="font-semibold">Backtest</div>
      <div className="grid grid-cols-3 gap-2 text-sm">
        <label className="text-zinc-500">Cost (bps)</label>
        <input className="col-span-2 rounded-xl border px-3 py-2" type="number" value={cost} onChange={e=>setCost(parseFloat(e.target.value))}/>
        <label className="text-zinc-500">Prob. Threshold</label>
        <input className="col-span-2 rounded-xl border px-3 py-2" type="number" step="0.01" value={pth} onChange={e=>setPth(parseFloat(e.target.value))}/>
      </div>
      <button onClick={run} disabled={loading} className="w-full rounded-xl bg-zinc-900 text-white px-3 py-2 hover:opacity-90">
        {loading ? "Running..." : "Run Backtest"}
      </button>
      {out && <pre className="text-xs bg-zinc-50 dark:bg-zinc-800 p-3 rounded-xl overflow-auto">{JSON.stringify(out.results, null, 2)}</pre>}
    </div>
  );
}
