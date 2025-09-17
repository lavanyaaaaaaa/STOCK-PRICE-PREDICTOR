import React from "react";
import { TrendingUp, ShieldCheck, Info } from "lucide-react";
import { useStore } from "../store/useStore";

function Stat({
  icon: Icon,
  label,
  value,
  hint,
}: {
  icon: any;
  label: string;
  value: string;
  hint?: string;
}) {
  return (
    <div className="rounded-2xl border bg-white/70 dark:bg-zinc-900/70 p-4 shadow-sm flex gap-3 items-start">
      <div className="rounded-xl p-2 bg-zinc-50 dark:bg-zinc-800">
        <Icon className="h-5 w-5 text-zinc-600 dark:text-zinc-300" />
      </div>
      <div>
        <div className="text-xs uppercase tracking-wide text-zinc-500">
          {label}
        </div>
        <div className="text-xl font-semibold leading-tight">{value}</div>
        {hint ? <div className="text-xs text-zinc-500 mt-1">{hint}</div> : null}
      </div>
    </div>
  );
}

export default function Stats() {
  const { resp } = useStore();
  if (!resp) return null;

  return (
    <div className="grid sm:grid-cols-3 gap-3 mt-4">
      <Stat
        icon={TrendingUp}
        label="Predicted Price"
        value={`$${resp.prediction.close.toFixed(2)}`}
        hint={`${resp.horizon_days}d ahead`}
      />
      <Stat
        icon={ShieldCheck}
        label="Confidence Interval"
        value={`$${resp.prediction.pi_low.toFixed(2)} - $${resp.prediction.pi_high.toFixed(2)}`}
        hint="model PI"
      />
      <Stat
        icon={Info}
        label="Last Close"
        value={`$${Number(resp.latest_features?.Close ?? 0).toFixed(2)}`}
        hint={`as of ${resp.asof}`}
      />
    </div>
  );
}
