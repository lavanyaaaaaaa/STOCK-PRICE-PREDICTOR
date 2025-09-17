import React from "react";
import { Info, LineChart, Loader2, AlertTriangle, TrendingUp } from "lucide-react";
import { useStore } from "./store/useStore";
import SymbolPicker from "./components/SymbolPicker";
import HorizonInput from "./components/HorizonInput";
import Stats from "./components/Stats";
import Chart from "./components/Chart";
import BacktestPanel from "./components/BacktestPanel";

export default function App() {
  const { selected, resp, error, loading, fetchPrediction } = useStore();

  return (
    <div className="min-h-screen bg-gradient-to-b from-white to-zinc-100 dark:from-zinc-950 dark:to-zinc-900 text-zinc-900 dark:text-zinc-100">
      <div className="max-w-6xl mx-auto px-4 py-6">
        {/* Header */}
        <div className="flex items-center justify-between gap-4 mb-6">
          <div>
            <h1 className="text-3xl md:text-4xl font-bold tracking-tight flex items-center gap-3">
              <LineChart className="h-7 w-7 text-blue-600" /> Stock Price Predictor
            </h1>
            <p className="text-sm text-zinc-500 mt-1">
              FastAPI + React UI. Forecast close price and interval.
            </p>
          </div>
          <div className="hidden md:flex text-xs items-center gap-2 text-zinc-500">
            <Info className="h-4 w-4" /> Demo only. Not financial advice.
          </div>
        </div>

        {/* Controls */}
        <div className="grid md:grid-cols-3 gap-4 mb-6">
          <SymbolPicker />
          <HorizonInput />
          <div className="rounded-2xl border bg-white/70 dark:bg-zinc-900/70 p-4 shadow-sm flex items-end">
            <button
              onClick={fetchPrediction}
              disabled={loading}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-blue-600 text-white px-4 py-3 text-sm font-semibold hover:bg-blue-700 disabled:opacity-60"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <TrendingUp className="h-4 w-4" />}
              Predict Price
            </button>
          </div>
        </div>

        {/* Error */}
        {error && (
          <div className="mb-6 rounded-2xl border border-red-300 bg-red-50 text-red-800 p-4 flex items-center gap-2">
            <AlertTriangle className="h-4 w-4" /> {error}
          </div>
        )}

        {/* Main content */}
        <div className="grid lg:grid-cols-5 gap-5 items-start">
          <div className="lg:col-span-3 rounded-2xl border bg-white/70 dark:bg-zinc-900/70 p-4 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <div className="font-semibold">{selected} forecast</div>
              {resp && <div className="text-xs text-zinc-500">as of {resp.asof}</div>}
            </div>
            <Chart />
            <Stats />
          </div>

          <div className="lg:col-span-2 space-y-5">
            <div className="rounded-2xl border bg-white/70 dark:bg-zinc-900/70 p-4 shadow-sm">
              <div className="font-semibold mb-3">Model</div>
              {resp ? (
                <div className="grid grid-cols-2 gap-3 text-sm">
                  <div className="text-zinc-500">Name</div>
                  <div className="font-medium">{resp.model}</div>
                  <div className="text-zinc-500">MAE</div>
                  <div className="font-medium">{resp.metrics_snapshot?.MAE?.toFixed(4)}</div>
                  <div className="text-zinc-500">RMSE</div>
                  <div className="font-medium">{resp.metrics_snapshot?.RMSE?.toFixed(4)}</div>
                  <div className="text-zinc-500">R²</div>
                  <div className="font-medium">{resp.metrics_snapshot?.R2?.toFixed(2)}</div>
                  <div className="text-zinc-500">sMAPE</div>
                  <div className="font-medium">{resp.metrics_snapshot?.sMAPE?.toFixed(2)}%</div>
                </div>
              ) : (
                <div className="text-sm text-zinc-500">Run a prediction to see metrics.</div>
              )}
            </div>

            <div className="rounded-2xl border bg-white/70 dark:bg-zinc-900/70 p-4 shadow-sm">
              <div className="font-semibold mb-3">Recent Features</div>
              {resp ? (
                <div className="max-h-64 overflow-auto text-sm divide-y">
                  {Object.entries(resp.latest_features || {}).map(([k, v]) => (
                    <div key={k} className="py-1 flex justify-between gap-6">
                      <div className="text-zinc-500 truncate">{k}</div>
                      <div className="font-mono tabular-nums">
                        {typeof v === "number" ? v.toFixed(4) : String(v)}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-sm text-zinc-500">Nothing yet. Predict to populate.</div>
              )}
            </div>

            {/* Optional backtest panel */}
            <BacktestPanel />
          </div>
        </div>

        <div className="mt-8 text-xs text-zinc-500">
          Built for rapid exploration. Data and forecasts may be inaccurate.
        </div>
      </div>
    </div>
  );
}
