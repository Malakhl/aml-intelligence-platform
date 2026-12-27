import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CheckCircle2, Info } from "lucide-react";
import { fetchAlerts, fetchModelEvaluation, fetchModels } from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { CHART_TOOLTIP, datasetName, PageHeader, Tabs } from "../components/common/Ui";
import { useAmlContext } from "../context/AmlContext";
import type { DatasetId } from "../types/aml";

const METHODS: Record<string, string> = {
  xgboost: "XGBoost",
  random_forest: "Random Forest",
  logistic_regression: "Logistic Regression",
  isolation_forest: "Isolation Forest",
  rule_baseline: "Simple rule",
};

function methodName(family: string): string {
  return METHODS[family] ?? family;
}

const TABS = [
  { id: "performance", label: "Model Performance" },
  { id: "shap", label: "SHAP Analysis" },
  { id: "importance", label: "Feature Importance" },
  { id: "compare", label: "Comparison Over Time" },
] as const;
type TabId = (typeof TABS)[number]["id"];

const GROUPS: Record<string, [string, string]> = {
  tabular_domain: ["Transaction details", "#2f7bf6"],
  anonymized_local: ["Hidden features of the transaction", "#818cf8"],
  anonymized_neighbor_agg: ["Hidden features of its neighbours", "#1f9d8f"],
  graph_topology: ["Network features", "#f59542"],
};

/** Confusion matrix cell. The shade is the share of its row, so rare classes stay visible. */
function MatrixCell({ value, rowTotal, label }: { value: number; rowTotal: number; label: string }): React.ReactElement {
  const share = rowTotal > 0 ? value / rowTotal : 0;
  return (
    <div
      className={`flex h-24 flex-col items-center justify-center rounded-lg ${share > 0.55 ? "text-white" : "text-slate-900"}`}
      style={{ backgroundColor: `rgba(31, 98, 214, ${0.08 + share * 0.92})` }}
    >
      <span className="text-lg font-bold tabular-nums">{value.toLocaleString("en-US")}</span>
      <span className="text-xs">{label}</span>
    </div>
  );
}

export function ModelsPage(): React.ReactElement {
  const { datasetId, setDatasetId } = useAmlContext();
  const [tab, setTab] = useState<TabId>("performance");

  const modelsQuery = useQuery({
    queryKey: ["models", datasetId],
    queryFn: ({ signal }) => fetchModels({ dataset_id: datasetId }, signal),
  });

  // Every saved score names its model, so the page shows the one that really gave the scores.
  const scoredQuery = useQuery({
    queryKey: ["alerts", "scoring-model", datasetId],
    queryFn: ({ signal }) => fetchAlerts({ dataset_id: datasetId, page: 1, page_size: 1 }, signal),
  });
  const usedRunId = scoredQuery.data?.items[0]?.model_run_id;
  const usedRun = modelsQuery.data?.find((r) => r.run_id === usedRunId);

  const evalQuery = useQuery({
    queryKey: ["model-evaluation", usedRun?.run_id],
    queryFn: ({ signal }) => fetchModelEvaluation(usedRun!.run_id, signal),
    enabled: Boolean(usedRun),
  });

  if (modelsQuery.isLoading || scoredQuery.isLoading) {
    return <LoadingState label="Loading the model..." />;
  }
  if (modelsQuery.error || scoredQuery.error) {
    return <ErrorAlert error={modelsQuery.error ?? scoredQuery.error} titleFallback="Models could not be loaded" />;
  }

  const runs = modelsQuery.data ?? [];
  if (!usedRun) {
    return (
      <EmptyState
        title={`No model has scored ${datasetName(datasetId)} yet`}
        description="Train a model and score the transactions, then reload this page."
      />
    );
  }

  // One bar per method: newest run, trained on the same data as the model in use. The rule has no training data.
  const comparisonData = runs
    .filter((r) => r.feature_track === usedRun.feature_track || r.model_family === "rule_baseline")
    .filter((r, i, all) => all.findIndex((o) => o.model_family === r.model_family) === i)
    .sort((a, b) => (b.test_pr_auc ?? 0) - (a.test_pr_auc ?? 0))
    .map((r) => ({
    name: methodName(r.model_family),
    run_id: r.run_id,
    test_pr_auc: Number(((r.test_pr_auc ?? 0) * 100).toFixed(1)),
    test_roc_auc: Number(((r.test_roc_auc ?? 0) * 100).toFixed(1)),
    brier_x100: r.test_brier_score !== null && r.test_brier_score !== undefined ? Number((r.test_brier_score * 100).toFixed(2)) : null,
  }));

  const detail = evalQuery.data;
  const precisionAtKData = Object.entries(detail?.test_metrics.precision_at_k ?? {}).map(
    ([k, v]) => ({
      budget: `Top ${k}`,
      precision_pct: v.precision !== null && v.precision !== undefined ? Number((v.precision * 100).toFixed(1)) : 0,
      evaluated_k: v.evaluated_k,
    }),
  );

  const recallAtFprData = Object.entries(detail?.test_metrics.recall_at_fpr ?? {}).map(
    ([fpr, recall]) => ({
      fpr: `${(Number(fpr) * 100).toFixed(2)}% FPR`,
      recall_pct: recall !== null && recall !== undefined ? Number((recall * 100).toFixed(1)) : 0,
    }),
  );

  const driftData = (detail?.per_step_drift ?? []).map((pt) => ({
    temporal_index: pt.temporal_index,
    pr_auc: pt.pr_auc !== null ? Number((pt.pr_auc * 100).toFixed(1)) : null,
    roc_auc: pt.roc_auc !== null ? Number((pt.roc_auc * 100).toFixed(1)) : null,
    brier: pt.brier_score !== null ? Number((pt.brier_score * 100).toFixed(1)) : null,
    pos_rate: Number((pt.pos_rate * 100).toFixed(1)),
  }));

  const topGlobalShap = (detail?.global_shap?.top_features ?? []).slice(0, 12).map((f) => ({
    label: f.display_label.length > 34 ? `${f.display_label.slice(0, 32)}..` : f.display_label,
    fullLabel: f.display_label,
    mean_abs_shap: Number(f.mean_abs_shap.toFixed(5)),
    group: f.feature_group,
    is_anonymized: f.is_anonymized,
  }));

  const cm = detail?.test_metrics.confusion_matrix;
  const metrics = detail?.test_metrics;
  const topFeatures = (detail?.global_shap?.top_features ?? []).slice(0, 6);
  const maxShap = Math.max(...topFeatures.map((f) => f.mean_abs_shap), 0.000001);
  const suspicious = datasetId === "paysim" ? "Fraud" : "Illicit";

  return (
    <div className="space-y-5">
      <PageHeader
        title="Models & Explainability"
        description="How well the model finds suspicious transactions, and which features it uses."
      >
        <select
          aria-label="Dataset"
          value={datasetId}
          onChange={(e) => setDatasetId(e.target.value as DatasetId)}
          className="field w-auto py-2"
        >
          <option value="paysim">PaySim</option>
          <option value="elliptic">Elliptic</option>
        </select>
      </PageHeader>

      <p className="panel-card flex flex-wrap items-center gap-2 px-5 py-3 text-sm text-slate-700">
        <CheckCircle2 className="h-5 w-5 text-emerald-600" aria-hidden />
        <span title={usedRun.run_id}>
          <strong className="font-semibold text-slate-900">{methodName(usedRun.model_family)}</strong> gives every risk
          score on {datasetName(datasetId)}. The results below are measured on test data it never saw in training.
        </span>
      </p>

      <Tabs tabs={[...TABS]} active={tab} onChange={setTab} label="Model sections" />

      {evalQuery.isLoading ? (
        <LoadingState label="Loading the results of this model..." />
      ) : evalQuery.error ? (
        <ErrorAlert error={evalQuery.error} titleFallback="The results could not be loaded" />
      ) : !detail || !metrics ? null : tab === "performance" ? (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-5">
            {(
              [
                ["Precision", metrics.precision_at_threshold, "Alerts that were correct"],
                ["Recall", metrics.recall_at_threshold, "Suspicious cases found"],
                ["F1-Score", metrics.f1_at_threshold, "Balance of the two"],
                ["ROC-AUC", metrics.roc_auc, "Overall ranking"],
                ["PR-AUC", metrics.pr_auc, "Ranking of the rare cases"],
              ] as Array<[string, number | null | undefined, string]>
            ).map(([label, value, hint]) => (
              <div key={label} className="panel-card p-4">
                <div className="text-sm text-slate-600">{label}</div>
                <div className="text-2xl font-bold tabular-nums text-slate-900">
                  {typeof value === "number" ? value.toFixed(3) : "N/A"}
                </div>
                <div className="text-xs text-slate-600">{hint}</div>
              </div>
            ))}
          </div>
          {datasetId === "elliptic" && (
            <p className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
              <Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
              These numbers cover the whole test period. Results fall sharply from step 43; see Comparison Over Time.
            </p>
          )}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <section className="panel-card p-5">
              <h2 className="font-semibold text-slate-900">Confusion Matrix</h2>
              {cm ? (
                <div className="mt-4 grid grid-cols-[auto_1fr_1fr] items-center gap-2 text-sm">
                  <span />
                  <span className="text-center text-slate-600">Predicted normal</span>
                  <span className="text-center text-slate-600">Predicted {suspicious.toLowerCase()}</span>
                  <span className="pr-2 text-slate-600">Normal</span>
                  <MatrixCell value={cm.tn} rowTotal={cm.tn + cm.fp} label="correct" />
                  <MatrixCell value={cm.fp} rowTotal={cm.tn + cm.fp} label="false alarms" />
                  <span className="pr-2 text-slate-600">{suspicious}</span>
                  <MatrixCell value={cm.fn} rowTotal={cm.fn + cm.tp} label="missed" />
                  <MatrixCell value={cm.tp} rowTotal={cm.fn + cm.tp} label="found" />
                </div>
              ) : (
                <p className="mt-2 text-sm text-slate-600">Not saved for this model.</p>
              )}
            </section>
            <section className="panel-card p-5">
              <h2 className="font-semibold text-slate-900">Top Features (SHAP)</h2>
              {topFeatures.length === 0 ? (
                <p className="mt-2 text-sm text-slate-600">SHAP values were not saved for this model.</p>
              ) : (
                <ul className="mt-4 space-y-3.5 text-sm">
                  {topFeatures.map((f) => (
                    <li key={f.feature_name}>
                      <div className="flex justify-between gap-3">
                        <span className="min-w-0 truncate text-slate-800" title={f.display_label}>
                          {f.display_label}
                        </span>
                        <span className="tabular-nums text-slate-900">{f.mean_abs_shap.toFixed(3)}</span>
                      </div>
                      <div className="mt-1 h-2.5 rounded bg-slate-100">
                        <div
                          className="h-2.5 rounded bg-brand-500"
                          style={{ width: `${(f.mean_abs_shap / maxShap) * 100}%` }}
                        />
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="panel-card">
              <div className="panel-header">
                <h3 className="font-semibold text-slate-900">Precision in the First K Alerts</h3>
              </div>
              <div className="p-4 h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={precisionAtKData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="budget" tick={{ fill: "#475569", fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: "#64748b", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={CHART_TOOLTIP}
                    />
                    <Line isAnimationActive={false} type="monotone" dataKey="precision_pct" name="Precision %" stroke="#2f7bf6" strokeWidth={2.5} dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-card">
              <div className="panel-header">
                <h3 className="font-semibold text-slate-900">Frauds Found at a Fixed False-Alarm Rate</h3>
              </div>
              <div className="p-4 h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={recallAtFprData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                    <XAxis dataKey="fpr" tick={{ fill: "#475569", fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: "#64748b", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={CHART_TOOLTIP}
                    />
                    <Bar isAnimationActive={false} dataKey="recall_pct" name="Recall %" fill="#10b981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      ) : tab === "shap" ? (
        !detail.global_shap ? (
          <EmptyState title="No SHAP values" description="They were not saved for this model." />
        ) : (
          <section className="panel-card p-5 text-sm">
            <h2 className="text-base font-semibold text-slate-900">Where the Score Comes From</h2>
            <p className="mt-1 text-slate-600">
              SHAP measures how much each feature raises or lowers the score. This is the share of each group, over{" "}
              {detail.global_shap.sample_count.toLocaleString("en-US")} transactions.
            </p>
            <ul className="mt-5 space-y-4">
              {Object.entries(detail.global_shap.feature_group_shares)
                .sort((a, b) => b[1] - a[1])
                .map(([group, share]) => (
                  <li key={group}>
                    <div className="flex justify-between gap-3">
                      <span className="text-slate-800">{GROUPS[group]?.[0] ?? group}</span>
                      <span className="tabular-nums text-slate-900">{(share * 100).toFixed(1)}%</span>
                    </div>
                    <div className="mt-1.5 h-3 rounded bg-slate-100">
                      <div
                        className="h-3 rounded"
                        style={{ width: `${share * 100}%`, backgroundColor: GROUPS[group]?.[1] ?? "#94a3b8" }}
                      />
                    </div>
                  </li>
                ))}
            </ul>
            <p className="mt-5 border-t border-slate-100 pt-3 text-slate-600">
              For one transaction, open it and choose AI Explainability.
            </p>
          </section>
        )
      ) : tab === "importance" ? (
            <div className="panel-card">
              <div className="panel-header">
                <div>
                  <h3 className="font-semibold text-slate-900">Feature Importance (average SHAP value)</h3>
                  {detail.global_shap && (
                    <p className="text-xs text-emerald-700 flex items-center gap-1">
                      <CheckCircle2 className="h-3 w-3" />
                      Largest difference between SHAP values and the model output: {detail.global_shap.max_additivity_error.toExponential(2)}
                    </p>
                  )}
                </div>
              </div>
              <div className="p-4 h-[460px]">
                {!detail.global_shap || topGlobalShap.length === 0 ? (
                  <div className="h-full flex flex-col items-center justify-center text-xs text-slate-600 text-center gap-2">
                    <Info className="h-5 w-5 text-slate-400" />
                    <span>SHAP values were not saved for this model.</span>
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={topGlobalShap}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                      <XAxis type="number" tick={{ fill: "#64748b", fontSize: 10 }} />
                      <YAxis type="category" dataKey="label" width={190} tick={{ fill: "#475569", fontSize: 10 }} />
                      <Tooltip
                        contentStyle={CHART_TOOLTIP}
                      />
                      <Bar isAnimationActive={false} dataKey="mean_abs_shap" name="Mean |SHAP|" radius={[0, 4, 4, 0]}>
                        {topGlobalShap.map((f) => (
                          <Cell
                            key={f.label}
                            fill={f.group === "graph_topology" ? "#f59e0b" : f.is_anonymized ? "#818cf8" : "#2f7bf6"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
      ) : (
        <div className="space-y-5">
            <div className="panel-card">
              <div className="panel-header">
<h3 className="font-semibold text-slate-900">Results Over Time (test period)</h3>
              </div>
              <div className="p-4 h-72">
                {driftData.length === 0 ? (
                  <p className="text-xs text-slate-600 py-10 text-center">
                    No results over time were saved for this model.
                  </p>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={driftData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="temporal_index" tick={{ fill: "#475569", fontSize: 11 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#64748b", fontSize: 11 }} />
                      <Tooltip
                        contentStyle={CHART_TOOLTIP}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Line isAnimationActive={false} type="monotone" dataKey="pr_auc" name="PR-AUC %" stroke="#2f7bf6" strokeWidth={2} connectNulls />
                      <Line isAnimationActive={false} type="monotone" dataKey="roc_auc" name="ROC-AUC %" stroke="#a855f7" strokeWidth={2} connectNulls />
                      <Line isAnimationActive={false} type="monotone" dataKey="brier" name="Brier x100" stroke="#f59e0b" strokeWidth={2} connectNulls />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
          <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <div className="panel-card">
          <div className="panel-header">
            <h2 className="font-semibold text-slate-900 flex items-center gap-2">
                            Methods Compared on the Test Data (%)
            </h2>
          </div>
          <div className="p-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData} margin={{ top: 8, right: 12, left: 0, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="name"
                  angle={-15}
                  textAnchor="end"
                  interval={0}
                  tick={{ fill: "#475569", fontSize: 10 }}
                  height={56}
                />
                <YAxis domain={[0, 100]} tick={{ fill: "#64748b", fontSize: 11 }} />
                <Tooltip
                  contentStyle={CHART_TOOLTIP}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar isAnimationActive={false} dataKey="test_pr_auc" name="PR-AUC %" fill="#2f7bf6" radius={[4, 4, 0, 0]} />
                <Bar isAnimationActive={false} dataKey="test_roc_auc" name="ROC-AUC %" fill="#818cf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-card">
          <div className="panel-header">
            <h2 className="font-semibold text-slate-900">Error of the Score (Brier x100, lower is better)</h2>
          </div>
          <div className="p-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData} margin={{ top: 8, right: 12, left: 0, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="name"
                  angle={-15}
                  textAnchor="end"
                  interval={0}
                  tick={{ fill: "#475569", fontSize: 10 }}
                  height={56}
                />
                <YAxis tick={{ fill: "#64748b", fontSize: 11 }} />
                <Tooltip
                  contentStyle={CHART_TOOLTIP}
                />
                <Bar isAnimationActive={false} dataKey="brier_x100" name="Brier x100" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
          </div>
        </div>
      )}
    </div>
  );
}
