import React, { useEffect, useState } from "react";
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
import { BarChart3, CheckCircle2, Info, Shield } from "lucide-react";
import { fetchModelEvaluation, fetchModels } from "../api/client";
import { EmptyState, ErrorAlert, LoadingState } from "../components/common/ErrorAlert";
import { useAmlContext } from "../context/AmlContext";
import type { ModelRunSummary } from "../types/aml";

function shortRunLabel(run: ModelRunSummary): string {
  const fam = run.model_family
    .replace("logistic_regression", "LogReg")
    .replace("random_forest", "RF")
    .replace("xgboost", "XGB")
    .replace("isolation_forest", "IsoForest")
    .replace("rule_baseline", "Rule");
  const track = run.feature_track
    .replace("paysim_", "")
    .replace("elliptic_", "")
    .replace("rule_isFlaggedFraud_only", "isFlaggedFraud");
  return `${fam} (${track})`;
}

export function ModelsPage(): React.ReactElement {
  const { datasetId } = useAmlContext();
  const [selectedRunId, setSelectedRunId] = useState<string>("");

  const modelsQuery = useQuery({
    queryKey: ["models", datasetId],
    queryFn: ({ signal }) => fetchModels({ dataset_id: datasetId }, signal),
  });

  useEffect(() => {
    const runs = modelsQuery.data ?? [];
    if (runs.length === 0) {
      setSelectedRunId("");
      return;
    }
    const preferred =
      runs.find((r) => r.model_family === "xgboost" && r.feature_track.includes("causal")) ??
      runs[0];
    setSelectedRunId(preferred.run_id);
  }, [datasetId, modelsQuery.data]);

  const evalQuery = useQuery({
    queryKey: ["model-evaluation", selectedRunId],
    queryFn: ({ signal }) => fetchModelEvaluation(selectedRunId, signal),
    enabled: Boolean(selectedRunId),
  });

  if (modelsQuery.isLoading) {
    return <LoadingState label={`Loading model runs & ablations for ${datasetId}...`} />;
  }
  if (modelsQuery.error) {
    return <ErrorAlert error={modelsQuery.error} titleFallback="Failed to Load Model Runs" />;
  }

  const runs = modelsQuery.data ?? [];
  if (runs.length === 0) {
    return (
      <EmptyState
        title={`No trained models registered for ${datasetId}`}
        description="Run `python scripts/run_training.py` to generate MLflow model bundles and evaluation metrics."
      />
    );
  }

  const comparisonData = runs.map((r) => ({
    name: shortRunLabel(r),
    run_id: r.run_id,
    test_pr_auc: Number(((r.test_pr_auc ?? 0) * 100).toFixed(1)),
    test_roc_auc: Number(((r.test_roc_auc ?? 0) * 100).toFixed(1)),
    brier_x100: r.test_brier_score !== null && r.test_brier_score !== undefined ? Number((r.test_brier_score * 100).toFixed(2)) : 0,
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

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-white">Model &amp; XAI Observatory</h1>
          <p className="text-xs text-slate-400">
            Causal ablation comparison, calibration metrics, temporal drift, and global TreeSHAP ({datasetId})
          </p>
        </div>

        <label className="flex items-center gap-2 text-xs">
          <span className="text-slate-400">Inspected Model Run:</span>
          <select
            value={selectedRunId}
            onChange={(e) => setSelectedRunId(e.target.value)}
            className="rounded-lg border border-slate-700 bg-navy-900 px-3 py-1.5 font-mono text-xs text-slate-100"
          >
            {runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {shortRunLabel(r)} — Test PR-AUC {(Number(r.test_pr_auc ?? 0) * 100).toFixed(1)}%
              </option>
            ))}
          </select>
        </label>
      </div>

      {/* Ablation & Baseline Comparison Table + BarChart */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-6 panel-card">
          <div className="panel-header">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <BarChart3 className="h-4 w-4 text-sky-400" />
              Test PR-AUC &amp; ROC-AUC Across Ablation Tracks (%)
            </h2>
          </div>
          <div className="p-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData} margin={{ top: 8, right: 12, left: 0, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                <XAxis
                  dataKey="name"
                  angle={-15}
                  textAnchor="end"
                  interval={0}
                  tick={{ fill: "#cbd5e1", fontSize: 10 }}
                  height={56}
                />
                <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#091224",
                    borderColor: "#334155",
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="test_pr_auc" name="Test PR-AUC %" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="test_roc_auc" name="Test ROC-AUC %" fill="#818cf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="xl:col-span-6 panel-card">
          <div className="panel-header">
            <h2 className="text-sm font-semibold text-white">Calibration Reliability (Brier Score x100 — lower is better)</h2>
          </div>
          <div className="p-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData} margin={{ top: 8, right: 12, left: 0, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                <XAxis
                  dataKey="name"
                  angle={-15}
                  textAnchor="end"
                  interval={0}
                  tick={{ fill: "#cbd5e1", fontSize: 10 }}
                  height={56}
                />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#091224",
                    borderColor: "#334155",
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="brier_x100" name="Test Brier Score (x100)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Selected Run Evaluation Detail */}
      {evalQuery.isLoading ? (
        <LoadingState label="Loading detailed evaluation metrics & TreeSHAP summary..." />
      ) : evalQuery.error ? (
        <ErrorAlert error={evalQuery.error} titleFallback="Model Evaluation Detail Error" />
      ) : detail ? (
        <div className="space-y-6">
          {/* Operating Point Curves + Calibration / Confusion Matrix */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="panel-card">
              <div className="panel-header">
                <h3 className="text-sm font-semibold text-white">Precision@K Analyst Budget Curve</h3>
              </div>
              <div className="p-4 h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={precisionAtKData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="budget" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#091224", borderColor: "#334155", fontSize: "12px" }}
                    />
                    <Line type="monotone" dataKey="precision_pct" name="Precision %" stroke="#38bdf8" strokeWidth={2.5} dot={{ r: 4 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-card">
              <div className="panel-header">
                <h3 className="text-sm font-semibold text-white">Recall @ Fixed FPR Budget</h3>
              </div>
              <div className="p-4 h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={recallAtFprData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                    <XAxis dataKey="fpr" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#091224", borderColor: "#334155", fontSize: "12px" }}
                    />
                    <Bar dataKey="recall_pct" name="Recall %" fill="#10b981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-card p-4 space-y-3 text-xs">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <h3 className="text-sm font-semibold text-white">Calibration &amp; Confusion Summary</h3>
                <Shield className="h-4 w-4 text-emerald-400" />
              </div>
              <dl className="space-y-1.5 font-mono">
                <div className="flex justify-between">
                  <dt className="text-slate-400">Calibration Method</dt>
                  <dd className="text-sky-300">{String(detail.params.calibration_method ?? "val_only")}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Val-Tuned Threshold</dt>
                  <dd className="text-slate-100">{String(detail.test_metrics.threshold ?? detail.params.decision_threshold ?? "N/A")}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Test ECE / Brier</dt>
                  <dd className="text-amber-300">
                    {detail.test_metrics.ece !== null && detail.test_metrics.ece !== undefined
                      ? detail.test_metrics.ece.toFixed(4)
                      : "N/A"}{" "}
                    /{" "}
                    {detail.test_metrics.brier_score !== null && detail.test_metrics.brier_score !== undefined
                      ? detail.test_metrics.brier_score.toFixed(4)
                      : "N/A"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Elliptic Unknowns Excluded</dt>
                  <dd className="text-indigo-300">
                    train {detail.unknown_excluded_counts.train ?? 0} / val {detail.unknown_excluded_counts.val ?? 0} / test {detail.unknown_excluded_counts.test ?? 0}
                  </dd>
                </div>
              </dl>
              {cm && (
                <div className="grid grid-cols-2 gap-2 pt-2 font-mono text-center">
                  <div className="rounded border border-slate-800 bg-navy-950 p-2">
                    <div className="text-[10px] text-slate-400">TN</div>
                    <div className="text-sm font-bold text-slate-200">{cm.tn}</div>
                  </div>
                  <div className="rounded border border-amber-500/30 bg-amber-950/20 p-2">
                    <div className="text-[10px] text-amber-300">FP</div>
                    <div className="text-sm font-bold text-amber-200">{cm.fp}</div>
                  </div>
                  <div className="rounded border border-rose-500/30 bg-rose-950/20 p-2">
                    <div className="text-[10px] text-rose-300">FN</div>
                    <div className="text-sm font-bold text-rose-200">{cm.fn}</div>
                  </div>
                  <div className="rounded border border-emerald-500/30 bg-emerald-950/20 p-2">
                    <div className="text-[10px] text-emerald-300">TP</div>
                    <div className="text-sm font-bold text-emerald-200">{cm.tp}</div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Temporal Drift & Global SHAP */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            <div className="xl:col-span-6 panel-card">
              <div className="panel-header">
                <h3 className="text-sm font-semibold text-white">
                  Per-Timestep Performance Drift ({datasetId === "elliptic" ? "Steps 35-49 Window" : "PaySim Test Steps"})
                </h3>
              </div>
              <div className="p-4 h-72">
                {driftData.length === 0 ? (
                  <p className="text-xs text-slate-400 py-10 text-center">
                    No per-step drift CSV recorded for this model run.
                  </p>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={driftData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="temporal_index" tick={{ fill: "#cbd5e1", fontSize: 11 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: "#091224", borderColor: "#334155", fontSize: "12px" }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Line type="monotone" dataKey="pr_auc" name="PR-AUC %" stroke="#38bdf8" strokeWidth={2} connectNulls />
                      <Line type="monotone" dataKey="roc_auc" name="ROC-AUC %" stroke="#a855f7" strokeWidth={2} connectNulls />
                      <Line type="monotone" dataKey="brier" name="Brier x100" stroke="#f59e0b" strokeWidth={2} connectNulls />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>

            <div className="xl:col-span-6 panel-card">
              <div className="panel-header">
                <div>
                  <h3 className="text-sm font-semibold text-white">Global Mean |TreeSHAP| Importance</h3>
                  {detail.global_shap && (
                    <p className="text-[11px] font-mono text-emerald-300 flex items-center gap-1">
                      <CheckCircle2 className="h-3 w-3" />
                      Additivity error: {detail.global_shap.max_additivity_error.toExponential(2)}
                    </p>
                  )}
                </div>
              </div>
              <div className="p-4 h-72">
                {!detail.global_shap || topGlobalShap.length === 0 ? (
                  <div className="h-full flex flex-col items-center justify-center text-xs text-slate-400 text-center gap-2">
                    <Info className="h-5 w-5 text-slate-500" />
                    <span>Global TreeSHAP summary applies to tree-based models (XGBoost / Random Forest).</span>
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={topGlobalShap}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                      <XAxis type="number" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                      <YAxis type="category" dataKey="label" width={190} tick={{ fill: "#cbd5e1", fontSize: 10 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: "#091224", borderColor: "#334155", fontSize: "12px" }}
                      />
                      <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" radius={[0, 4, 4, 0]}>
                        {topGlobalShap.map((f) => (
                          <Cell
                            key={f.label}
                            fill={f.group === "graph_topology" ? "#f59e0b" : f.is_anonymized ? "#818cf8" : "#38bdf8"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
