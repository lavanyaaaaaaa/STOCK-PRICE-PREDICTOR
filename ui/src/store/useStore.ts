import { create } from "zustand";

type Prediction = {
  symbol: string;
  horizon_days: number;
  asof: string;
  prediction: { close: number; pi_low: number; pi_high: number };
  latest_features: Record<string, number | string>;
  model: string;
  metrics_snapshot: { MAE: number; RMSE: number; R2: number; sMAPE: number };
};

type State = {
  symbols: string[];
  selected: string;
  horizon: number;
  adding: string;
  loading: boolean;
  error: string;
  resp: Prediction | null;
  set: (p: Partial<State>) => void;
  addSymbol: () => void;
  fetchPrediction: () => Promise<void>;
};

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

export const useStore = create<State>((set, get) => ({
  symbols: ["AAPL", "MSFT", "TSLA", "TCS.NS", "RELIANCE.NS", "^NSEI"],
  selected: "AAPL",
  horizon: 7,
  adding: "",
  loading: false,
  error: "",
  resp: null,
  set: (p) => set(p),
  addSymbol: () => {
    const { symbols, adding } = get();
    const s = adding.trim();
    if (!s) return;
    if (!symbols.includes(s)) set({ symbols: [s, ...symbols] });
    set({ selected: s, adding: "" });
  },
  fetchPrediction: async () => {
    const { selected, horizon } = get();
    set({ loading: true, error: "", resp: null });
    try {
      const r = await fetch(
        `${API_BASE}/predict?symbol=${encodeURIComponent(selected)}&horizon_days=${horizon}`
      );
      if (!r.ok) throw new Error((await r.json())?.detail || r.statusText);
      const data = await r.json();
      set({ resp: data });
    } catch (e: any) {
      set({ error: e.message || "Request failed" });
    } finally {
      set({ loading: false });
    }
  },
}));
