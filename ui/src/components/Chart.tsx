import React, { useMemo } from "react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  ResponsiveContainer,
} from "recharts";
import { useStore } from "../store/useStore";

export default function Chart() {
  const { resp } = useStore();

  const data = useMemo(() => {
    if (!resp) return [] as any[];
    const last = Number(resp?.latest_features?.Close ?? 0);
    const pred = Number(resp?.prediction?.close ?? 0);
    const lo = Number(resp?.prediction?.pi_low ?? NaN);
    const hi = Number(resp?.prediction?.pi_high ?? NaN);
    return [
      { label: "Last Close", value: last },
      { label: `${resp.horizon_days}d Forecast`, value: pred, lo, hi },
    ];
  }, [resp]);

  return (
    <div className="h-64">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 10, right: 24, left: 0, bottom: 0 }}>
          <defs>
            <linearGradient id="g" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#2563eb" stopOpacity={0.3} />
              <stop offset="95%" stopColor="#2563eb" stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
          <XAxis dataKey="label" />
          <YAxis />
          <Tooltip />
          {resp && (
            <ReferenceLine x={`${resp.horizon_days}d Forecast`} stroke="#e11d48" strokeDasharray="4 4" />
          )}
          <Area type="monotone" dataKey="value" stroke="#2563eb" fill="url(#g)" />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
