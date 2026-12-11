import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Info } from "lucide-react";
import type { DatasetId, ShapFeatureAttribution } from "../../types/aml";

export function ShapWaterfallChart({
  attributions,
  baseValue,
  calibratedProbability,
  datasetId,
}: {
  attributions: ShapFeatureAttribution[];
  baseValue: number;
  calibratedProbability: number;
  datasetId: DatasetId;
}): React.ReactElement {
  const chartData = attributions.map((item) => ({
    feature_name: item.feature_name,
    shortLabel:
      item.display_label.length > 34
        ? `${item.display_label.slice(0, 32)}..`
        : item.display_label,
    display_label: item.display_label,
    feature_group: item.feature_group,
    raw_value: item.raw_value,
    shap_value: Number(item.shap_value.toFixed(5)),
  }));

  const hasAnonymized = attributions.some(
    (a) => a.feature_group === "anonymized_local" || a.feature_group === "anonymized_neighbor_agg",
  );

  return (
    <div className="panel-card" data-testid="shap-waterfall-card">
      <div className="panel-header">
        <div>
          <h3 className="text-sm font-semibold text-white">Local TreeSHAP Feature Attributions</h3>
          <p className="text-xs text-slate-400">
            Base log-odds / margin: <span className="font-mono text-slate-200">{baseValue.toFixed(4)}</span>
            {" · "}Calibrated prob:{" "}
            <span className="font-mono text-sky-300">{(calibratedProbability * 100).toFixed(2)}%</span>
          </p>
        </div>
        <div className="flex items-center gap-3 text-[11px]">
          <span className="inline-flex items-center gap-1 text-rose-300">
            <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" /> Increases Risk
          </span>
          <span className="inline-flex items-center gap-1 text-emerald-300">
            <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500" /> Decreases Risk
          </span>
        </div>
      </div>

      <div className="p-4 space-y-3">
        {(datasetId === "elliptic" || hasAnonymized) && (
          <div className="rounded-lg border border-indigo-500/30 bg-indigo-950/40 px-3 py-2 text-xs text-indigo-200 flex items-start gap-2">
            <Info className="h-4 w-4 shrink-0 text-indigo-400 mt-0.5" />
            <span>
              Elliptic features <code className="font-mono">feat_2..feat_166</code> are anonymized in
              the public dataset and are displayed honestly without inventing semantic financial meanings.
            </span>
          </div>
        )}

        {chartData.length === 0 ? (
          <p className="text-xs text-slate-400 py-6 text-center">
            No local SHAP attributions returned for this record.
          </p>
        ) : (
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 6, right: 24, left: 10, bottom: 6 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                <XAxis
                  type="number"
                  stroke="#94a3b8"
                  tick={{ fontSize: 11, fill: "#94a3b8" }}
                  tickFormatter={(v) => Number(v).toFixed(2)}
                />
                <YAxis
                  type="category"
                  dataKey="shortLabel"
                  width={185}
                  stroke="#94a3b8"
                  tick={{ fontSize: 11, fill: "#cbd5e1" }}
                />
                <ReferenceLine x={0} stroke="#64748b" strokeWidth={1.5} />
                <Tooltip
                  cursor={{ fill: "rgba(30, 48, 84, 0.35)" }}
                  contentStyle={{
                    backgroundColor: "#091224",
                    borderColor: "#334155",
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                    color: "#f1f5f9",
                  }}
                  formatter={(value: number | string) => [Number(value).toFixed(5), "SHAP"]}
                  labelFormatter={(_lbl, payload) => {
                    const row = payload?.[0]?.payload as (typeof chartData)[number] | undefined;
                    if (!row) return "";
                    return `${row.display_label} (raw=${String(row.raw_value ?? "N/A")})`;
                  }}
                />
                <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>
                  {chartData.map((entry) => (
                    <Cell
                      key={entry.feature_name}
                      fill={entry.shap_value >= 0 ? "#f43f5e" : "#10b981"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  );
}
