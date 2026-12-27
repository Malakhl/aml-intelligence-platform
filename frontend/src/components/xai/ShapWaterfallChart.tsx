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
          <h3 className="font-semibold text-slate-900">What Raised or Lowered the Score (SHAP)</h3>
          <p className="text-xs text-slate-600">
            Starting value: <span className="font-mono text-slate-800">{baseValue.toFixed(4)}</span>
            {" · "}Model output:{" "}
            <span className="font-mono text-blue-700">{calibratedProbability.toFixed(4)}</span>
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs">
          <span className="inline-flex items-center gap-1 text-rose-700">
            <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" /> Raises the score
          </span>
          <span className="inline-flex items-center gap-1 text-emerald-700">
            <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500" /> Lowers the score
          </span>
        </div>
      </div>

      <div className="p-4 space-y-3">
        {(datasetId === "elliptic" || hasAnonymized) && (
          <div className="rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs text-indigo-700 flex items-start gap-2">
            <Info className="h-4 w-4 shrink-0 text-indigo-600 mt-0.5" />
            <span>
              Elliptic features <code className="font-mono">feat_2..feat_166</code> are anonymized in
              the public dataset and their real meaning is not known.
            </span>
          </div>
        )}

        {chartData.length === 0 ? (
          <p className="text-xs text-slate-600 py-6 text-center">
            No SHAP values for this transaction.
          </p>
        ) : (
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 6, right: 24, left: 10, bottom: 6 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                <XAxis
                  type="number"
                  stroke="#64748b"
                  tick={{ fontSize: 11, fill: "#64748b" }}
                  tickFormatter={(v) => Number(v).toFixed(2)}
                />
                <YAxis
                  type="category"
                  dataKey="shortLabel"
                  width={185}
                  stroke="#64748b"
                  tick={{ fontSize: 11, fill: "#475569" }}
                />
                <ReferenceLine x={0} stroke="#64748b" strokeWidth={1.5} />
                <Tooltip
                  cursor={{ fill: "rgba(47, 123, 246, 0.08)" }}
                  contentStyle={{
                    backgroundColor: "#ffffff",
                    borderColor: "#e2e8f0",
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                    color: "#0f172a",
                  }}
                  formatter={(value: number | string) => [Number(value).toFixed(5), "SHAP"]}
                  labelFormatter={(_lbl, payload) => {
                    const row = payload?.[0]?.payload as (typeof chartData)[number] | undefined;
                    if (!row) return "";
                    return `${row.display_label} (raw=${String(row.raw_value ?? "N/A")})`;
                  }}
                />
                <Bar isAnimationActive={false} dataKey="shap_value" radius={[0, 4, 4, 0]}>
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
