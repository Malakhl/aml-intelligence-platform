import React from "react";
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { FeatureGroup, ShapFeatureAttribution } from "../../types/aml";

const GROUP_LABELS: Record<FeatureGroup, { label: string; color: string }> = {
  tabular_domain: { label: "Transaction details", color: "#2f7bf6" },
  anonymized_local: { label: "Hidden features of the transaction", color: "#818cf8" },
  anonymized_neighbor_agg: { label: "Hidden features of its neighbours", color: "#a855f7" },
  graph_topology: { label: "Network features", color: "#f59e0b" },
};

export function FeatureGroupBreakdown({
  attributions,
  graphContributionRatio,
}: {
  attributions: ShapFeatureAttribution[];
  graphContributionRatio: number;
}): React.ReactElement {
  const totals: Record<FeatureGroup, number> = {
    tabular_domain: 0,
    anonymized_local: 0,
    anonymized_neighbor_agg: 0,
    graph_topology: 0,
  };

  let grandTotal = 0;
  for (const attr of attributions) {
    const absVal = Math.abs(attr.shap_value);
    totals[attr.feature_group] = (totals[attr.feature_group] ?? 0) + absVal;
    grandTotal += absVal;
  }

  const rows = (Object.keys(totals) as FeatureGroup[])
    .filter((k) => totals[k] > 0 || k === "graph_topology")
    .map((group) => ({
      group,
      label: GROUP_LABELS[group].label,
      color: GROUP_LABELS[group].color,
      sharePct: grandTotal > 0 ? Number(((totals[group] / grandTotal) * 100).toFixed(1)) : 0,
    }));

  return (
    <div className="panel-card" data-testid="feature-group-breakdown">
      <div className="panel-header">
        <div>
          <h3 className="font-semibold text-slate-900">Transaction Details vs Network</h3>
          <p className="text-xs text-slate-600">
            Bars: the main features only. Network share over all features:{" "}
            <span className="font-mono font-semibold text-amber-700">
              {(graphContributionRatio * 100).toFixed(1)}%
            </span>
          </p>
        </div>
      </div>

      <div className="p-4 space-y-3">
        <div className="h-44 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
              <XAxis
                type="number"
                domain={[0, 100]}
                tick={{ fontSize: 11, fill: "#64748b" }}
                tickFormatter={(v) => `${v}%`}
              />
              <YAxis
                type="category"
                dataKey="label"
                width={180}
                tick={{ fontSize: 11, fill: "#475569" }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#ffffff",
                  borderColor: "#e2e8f0",
                  borderRadius: "0.5rem",
                  fontSize: "12px",
                  color: "#0f172a",
                }}
                formatter={(v: number | string) => [`${v}%`, "Share"]}
              />
              <Bar isAnimationActive={false} dataKey="sharePct" radius={[0, 4, 4, 0]}>
                {rows.map((row) => (
                  <Cell key={row.group} fill={row.color} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
