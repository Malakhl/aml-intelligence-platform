export type DatasetId = "paysim" | "elliptic";

export type GraphOntology =
  | "account_transfer_network"
  | "transaction_dependency_graph";

export type RiskTier = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";

export type DataSplit = "train" | "val" | "test";

export type PaySimTxType =
  | "CASH_IN"
  | "CASH_OUT"
  | "DEBIT"
  | "PAYMENT"
  | "TRANSFER";

export type AccountPrefix = "C" | "M" | "UNKNOWN";

export type FeatureGroup =
  | "tabular_domain"
  | "anonymized_local"
  | "anonymized_neighbor_agg"
  | "graph_topology";

export type AttributionDirection =
  | "increases_risk"
  | "decreases_risk"
  | "neutral";

export type DispositionStatus =
  | "PENDING"
  | "CONFIRMED_SUSPICIOUS"
  | "FALSE_POSITIVE"
  | "ESCALATED";

export type AgentName =
  | "triage_agent"
  | "explainability_agent"
  | "compliance_agent"
  | "supervisor_narrator_agent";

export type PredicateName =
  | "HAS_RISK_SCORE"
  | "HAS_CALIBRATED_PROBABILITY"
  | "HAS_RISK_TIER"
  | "HAS_TEMPORAL_INDEX"
  | "HAS_GRAPH_CONTRIBUTION_RATIO"
  | "HAS_SHAP_BASE_VALUE"
  | "HAS_SHAP_ATTRIBUTION"
  | "HAS_FEATURE_RAW_VALUE"
  | "ACCOUNT_HAS_PREFIX"
  | "ACCOUNT_HAS_IN_DEGREE"
  | "ACCOUNT_HAS_OUT_DEGREE"
  | "ACCOUNT_HAS_TOTAL_SENT"
  | "ACCOUNT_HAS_TOTAL_RECEIVED"
  | "TRANSFER_HAS_TYPE"
  | "TRANSFER_HAS_AMOUNT"
  | "TRANSFER_OCCURRED_AT_STEP"
  | "TX_HAS_IN_DEGREE"
  | "TX_HAS_OUT_DEGREE"
  | "TX_HAS_LOCAL_PAGERANK"
  | "TX_AT_TIMESTEP"
  | "EDGE_IS_CROSS_STEP"
  | "DETECTED_GRAPH_PATTERN"
  | "PATTERN_HAS_RULE_STRENGTH"
  | "MATCHES_TYPOLOGY_RULE"
  | "RECOMMENDS_DISPOSITION";

export type ActionCode =
  | "DISMISS_LOW_RISK"
  | "MONITOR"
  | "ENHANCED_DUE_DILIGENCE"
  | "ESCALATE_STR_REVIEW";

export type PatternType =
  | "LAYERING"
  | "SMURFING_STRUCTURING"
  | "CIRCULAR_TRANSACTIONS"
  | "FAN_IN"
  | "FAN_OUT"
  | "RAPID_TRANSFERS";

export interface ProblemDetail {
  type: string;
  title: string;
  status: number;
  detail: string;
  request_id: string;
}

export interface DependencyStatus {
  status: string;
  detail?: string | null;
  extra: Record<string, unknown>;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  app_env: string;
  llm_provider: string;
  dependencies: Record<string, DependencyStatus>;
}

export interface DatasetMetadataResponse {
  dataset_id: DatasetId;
  graph_ontology: GraphOntology;
  prediction_unit: string;
  operational_mode: string;
  train_cutoff: number;
  val_cutoff: number;
  test_start_step: number;
  label_semantics_disclaimer: string;
  ingested: boolean;
  raw_record_count?: number | null;
  file_sha256?: string | null;
  ingested_at?: string | null;
  scored_counts_by_tier: Record<string, number>;
}

export interface IngestRequest {
  profile?: "dev_window" | "test_plus_alerts" | "full" | null;
  dry_run?: boolean;
  skip_neo4j?: boolean;
  paysim_filename?: string | null;
}

export interface JobStatusResponse {
  job_id: string;
  dataset_id: DatasetId;
  status: "queued" | "running" | "completed" | "failed";
  dry_run: boolean;
  created_at: string;
  updated_at: string;
  result?: Record<string, unknown> | null;
  error?: string | null;
}

export interface ModelRunSummary {
  run_id: string;
  mlflow_run_id?: string | null;
  dataset_id: DatasetId;
  feature_track: string;
  model_family: string;
  val_pr_auc?: number | null;
  test_pr_auc?: number | null;
  test_roc_auc?: number | null;
  test_brier_score?: number | null;
  shap_max_additivity_error?: number | null;
  unknown_excluded_counts: Record<string, number>;
  created_at?: string | null;
}

export interface MetricPrecisionAtKEntry {
  precision?: number | null;
  evaluated_k: number;
}

export interface EvaluationMetricsSplit {
  status?: string;
  is_probability?: boolean;
  n_samples?: number;
  pos_count?: number;
  neg_count?: number;
  pos_rate?: number;
  threshold?: number;
  pr_auc?: number | null;
  roc_auc?: number | null;
  brier_score?: number | null;
  ece?: number | null;
  f1_at_threshold?: number | null;
  precision_at_threshold?: number | null;
  recall_at_threshold?: number | null;
  confusion_matrix?: {
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
  recall_at_fpr?: Record<string, number | null>;
  precision_at_k?: Record<string, MetricPrecisionAtKEntry>;
  calibration_method?: string;
  [key: string]: unknown;
}

export interface PerStepDriftPoint {
  temporal_index: number;
  n_samples: number;
  pos_count: number;
  neg_count: number;
  pos_rate: number;
  pr_auc: number | null;
  roc_auc: number | null;
  f1_at_threshold: number | null;
  brier_score: number | null;
  status: string;
}

export interface GlobalShapFeature {
  feature_name: string;
  display_label: string;
  feature_group: FeatureGroup;
  is_anonymized: boolean;
  mean_abs_shap: number;
}

export interface GlobalShapSummary {
  sample_count: number;
  base_value: number;
  max_additivity_error: number;
  feature_group_shares: Record<string, number>;
  top_features: GlobalShapFeature[];
}

export interface ModelEvaluationDetail {
  run_id: string;
  mlflow_run_id?: string | null;
  dataset_id: DatasetId;
  feature_track: string;
  model_family: string;
  params: Record<string, unknown>;
  feature_names: string[];
  val_metrics: EvaluationMetricsSplit;
  test_metrics: EvaluationMetricsSplit;
  per_step_drift: PerStepDriftPoint[];
  global_shap?: GlobalShapSummary | null;
  unknown_excluded_counts: Record<string, number>;
}

export interface PaySimAccountNode {
  node_kind: "account";
  account_id: string;
  account_prefix: AccountPrefix;
  in_degree_window: number;
  out_degree_window: number;
  total_sent_window: number;
  total_received_window: number;
}

export interface PaySimTransferEdge {
  edge_kind: "money_transfer";
  record_id: string;
  source_row_index: number;
  file_sha256: string;
  source_account: string;
  target_account: string;
  step: number;
  tx_type: PaySimTxType;
  amount: number;
  is_focal_record: boolean;
}

export interface NetworkXSubgraphMetrics {
  node_count: number;
  edge_count: number;
  density: number;
  weakly_connected_components: number;
  pagerank: Record<string, number>;
  in_degree_centrality: Record<string, number>;
  out_degree_centrality: Record<string, number>;
  focal_metrics: Record<string, unknown>;
}

export interface PaySimAccountGraphPayload {
  graph_ontology: "account_transfer_network";
  focal_record_id: string;
  hop_depth: number;
  truncated: boolean;
  nodes: PaySimAccountNode[];
  edges: PaySimTransferEdge[];
  networkx_metrics?: NetworkXSubgraphMetrics | null;
}

export interface EllipticTxNode {
  node_kind: "bitcoin_transaction";
  tx_id: string;
  time_step: number;
  label_at_evaluation: "masked_for_inference";
  in_degree: number;
  out_degree: number;
  local_pagerank: number;
  is_focal_record: boolean;
}

export interface EllipticFlowEdge {
  edge_kind: "transaction_dependency";
  edge_id: string;
  source_tx_id: string;
  target_tx_id: string;
  source_time_step: number;
  target_time_step: number;
  is_cross_step: boolean;
}

export interface EllipticTxGraphPayload {
  graph_ontology: "transaction_dependency_graph";
  focal_record_id: string;
  hop_depth: number;
  truncated: boolean;
  nodes: EllipticTxNode[];
  edges: EllipticFlowEdge[];
  networkx_metrics?: NetworkXSubgraphMetrics | null;
}

export type GraphSubgraphPayload =
  | PaySimAccountGraphPayload
  | EllipticTxGraphPayload;

export interface ShapFeatureAttribution {
  feature_name: string;
  display_label: string;
  feature_group: FeatureGroup;
  raw_value: number | string | null;
  shap_value: number;
  direction: AttributionDirection;
}

export interface CanonicalRiskAssessment {
  dataset_id: DatasetId;
  record_id: string;
  entity_focus_label: string;
  graph_ontology: GraphOntology;
  temporal_index: number;
  split?: DataSplit | null;
  model_run_id: string;
  raw_probability: number;
  calibrated_probability: number;
  risk_score: number;
  risk_tier: RiskTier;
  label_semantics_disclaimer: string;
  shap_base_value: number;
  top_attributions: ShapFeatureAttribution[];
  graph_contribution_ratio: number;
  subgraph: GraphSubgraphPayload;
}

export interface AlertQueueItem {
  dataset_id: DatasetId;
  record_id: string;
  split: string;
  temporal_index: number;
  entity_focus_label: string;
  model_run_id: string;
  feature_track: string;
  raw_probability: number;
  calibrated_probability: number;
  risk_score: number;
  risk_tier: RiskTier;
  graph_contrib_ratio: number;
  top_attributions: ShapFeatureAttribution[];
  scored_at: string;
}

export interface PaginatedAlertsResponse {
  dataset_id: DatasetId;
  total: number;
  page: number;
  page_size: number;
  sort_by: string;
  sort_order: string;
  items: AlertQueueItem[];
}

export interface AnalyzeRequest {
  dataset_id: DatasetId;
  record_id: string;
  feature_track?: string | null;
  hops?: number;
  max_nodes?: number;
  top_k?: number;
}

export interface PatternDetectionFinding {
  case_id: string;
  dataset_id: DatasetId;
  graph_ontology: GraphOntology;
  pattern_type: PatternType;
  involved_nodes: string[];
  relevant_edges: string[];
  amounts: Record<string, number>;
  metrics: Record<string, number | boolean | string>;
  temporal_window: string;
  detection_rule: string;
  evidence_details: string;
  rule_strength: number;
  disclaimer: string;
}

export interface PatternDetectionReport {
  case_id: string;
  dataset_id: DatasetId;
  graph_ontology: GraphOntology;
  node_count_evaluated: number;
  edge_count_evaluated: number;
  patterns_detected: PatternDetectionFinding[];
  pattern_counts: Record<string, number>;
  truncated_by_complexity_guard: boolean;
  disclaimer: string;
  complexity_notes: string;
  limitations: string[];
}

export interface EvidenceReference {
  record_id: string;
  source_path: string;
  expected_value: number | string | boolean;
}

export interface StructuredProposition {
  subject_id: string;
  predicate: PredicateName;
  operator: "==" | "!=" | ">=" | "<=" | ">" | "<" | "in";
  value: number | string | boolean | string[];
  unit?: string | null;
  attribute_key?: string | null;
}

export interface GroundedClaim {
  claim_id: string;
  section: string;
  proposition: StructuredProposition;
  evidence_refs: EvidenceReference[];
  rendered_statement: string;
}

export interface SentenceClaimBinding {
  section: "executive_summary" | "typology_mapping" | "recommended_next_steps";
  sentence_index: number;
  text: string;
  supporting_claim_ids: string[];
}

export interface TypologyMappingItem {
  typology_id: string;
  typology_label: string;
  rationale: string;
  supporting_claim_ids: string[];
}

export interface RecommendedStepItem {
  action_code: ActionCode;
  instruction: string;
  supporting_claim_ids: string[];
}

export interface InvestigationReport {
  executive_summary: string;
  summary_claims: GroundedClaim[];
  typology_mapping: TypologyMappingItem[];
  typology_claims: GroundedClaim[];
  recommended_next_steps: RecommendedStepItem[];
  next_step_claims: GroundedClaim[];
  sentence_bindings: SentenceClaimBinding[];
  limitations_and_uncertainty: string;
  benign_alternatives: string[];
  pattern_summary: Record<string, number>;
}

export type PatternAgentStatus =
  | "completed"
  | "max_iterations"
  | "provider_error"
  | "invalid_final_answer"
  | "deterministic_fallback";

export type PatternAgentMode = "react" | "deterministic";

export interface PatternEvidenceReference {
  pattern_type: string;
  case_id: string;
  involved_nodes: string[];
  relevant_edges: string[];
  source: string;
}

export interface PatternAnalysisResult {
  case_id: string;
  dataset_id: DatasetId;
  record_id: string;
  detected_patterns: PatternDetectionFinding[];
  evidence_references: PatternEvidenceReference[];
  graph_observations: Record<string, unknown>;
  relevant_typology_rules: string[];
  decision_summary: string;
  investigation_limitations: string[];
  execution_trace: Array<Record<string, unknown>>;
  llm_declared_pattern_types: string[];
  analyst_interpretation?: string | null;
  /** Provider that actually executed the analysis ("deterministic" on fallback). */
  provider: string;
  /** Provider that was configured and requested (for example "gemini"). */
  requested_provider: string;
  model: string;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  latency_ms: number;
  iterations: number;
  final_status: PatternAgentStatus;
  deterministic_fallback_used: boolean;
  fallback_reason?: string | null;
  pattern_report: PatternDetectionReport;
}

export interface InvestigationSummaryItem {
  investigation_id: string;
  dataset_id: DatasetId;
  record_id: string;
  model_run_id: string;
  /**
   * Source of the official report: "deterministic", "llm", "mixed", or "deterministic_fallback".
   * Older rows use only "llm" and "deterministic_fallback". A narrative never changes it.
   */
  execution_mode: string;
  status: string;
  grounding_verified: boolean;
  grounding_warnings: string[];
  recommended_action: string;
  analyst_disposition?: string | null;
  analyst_notes?: string | null;
  pattern_agent_mode?: PatternAgentMode | null;
  created_at: string;
  updated_at: string;
}

export interface InvestigationTraceItem {
  trace_id: string;
  investigation_id: string;
  step_order: number;
  agent_name: AgentName | string;
  iteration: number;
  input_digest: Record<string, unknown>;
  output_payload: Record<string, unknown>;
  latency_ms: number;
  token_usage?: Record<string, unknown> | null;
  created_at: string;
}

/** LLM wording stored apart from `final_report`. Rejected drafts are never sent by the API. */
export interface InvestigationNarrative {
  /** Provider that wrote the text, or "deterministic" when the canonical text was used instead. */
  source: string;
  sentences: SentenceClaimBinding[];
  omitted_claim_ids: string[];
  model: string | null;
  prompt_version: string;
  attempts: number;
  rejection_codes: string[][];
  /** null only when the LLM text was accepted. */
  fallback_reason: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  latency_ms: number | null;
}

export interface InvestigationDetailResponse extends InvestigationSummaryItem {
  final_report: InvestigationReport | Record<string, unknown>;
  reflection_trace?: Array<Record<string, unknown>>;
  traces: InvestigationTraceItem[];
  pattern_analysis?: PatternAnalysisResult | null;
  pattern_agent_fallback_reason?: string | null;
  requested_provider?: string | null;
  /** Provider(s) that produced the report; comma-separated when a run was mixed. */
  actual_provider?: string | null;
  /** null for investigations saved before this field existed. */
  deterministic_fallback_used?: boolean | null;
  /** Absent from servers older than this field; null when the feature is off. */
  narrative?: InvestigationNarrative | null;
}

export interface PaginatedInvestigationsResponse {
  total: number;
  page: number;
  page_size: number;
  items: InvestigationSummaryItem[];
}

export interface CaseDetailResponse {
  dataset_id: DatasetId;
  record_id: string;
  assessment: CanonicalRiskAssessment;
  pattern_report: PatternDetectionReport;
  latest_investigation?: InvestigationDetailResponse | null;
}

export interface InvestigationRunRequest {
  mode?: "auto" | "deterministic";
  feature_track?: string | null;
  hops?: number;
  max_nodes?: number;
}

export interface DispositionRequest {
  disposition: DispositionStatus;
  notes: string;
  actor: string;
  /** `updated_at` of the copy the analyst looked at. The API answers 409 if it changed since. */
  expected_updated_at?: string;
}

export interface SarReportListItem {
  report_id: string;
  investigation_id: string;
  dataset_id: DatasetId;
  record_id: string;
  recommended_action: string;
  grounding_verified: boolean;
  analyst_disposition: string;
  available_formats: Array<"json" | "html" | "pdf">;
  created_at: string;
  updated_at: string;
}

export interface PaginatedReportsResponse {
  total: number;
  page: number;
  page_size: number;
  items: SarReportListItem[];
}

export interface SarQualityRubric {
  cites_focal_record_and_score: 0 | 1;
  separates_raw_evidence_from_narrative: 0 | 1;
  includes_benign_alternatives: 0 | 1;
  includes_mandatory_non_proof_disclaimer: 0 | 1;
  zero_ground_truth_leakage: 0 | 1;
  verifier_grounding_passed: 0 | 1;
  rubric_score: number;
  max_score: 6;
  evaluation_mode: "deterministic_rubric" | "llm_judge_rubric";
  criterion_notes: Record<string, string>;
}

export type ToolName =
  | "get_case_subgraph"
  | "detect_aml_patterns"
  | "get_shap_explanation"
  | "get_typology_rules"
  | "run_sar_investigation";

export interface PlanStep {
  step: number;
  description: string;
  tool: ToolName;
  args: Record<string, unknown>;
}

export interface InvestigationPlan {
  plan: PlanStep[];
  planning_mode: "llm" | "deterministic_planner";
  rationale: string;
}

export interface PlanExecutionTraceItem {
  step: number;
  timestamp: string;
  tool: ToolName;
  description: string;
  args: Record<string, unknown>;
  injected_context_tools: string[];
  duration_ms: number;
  status: "success" | "failed" | "skipped";
  error?: string | null;
}

export interface PlanQueryRequest {
  question: string;
  dataset_id: DatasetId;
  record_id: string;
  max_turns?: number;
  mode?: "auto" | "deterministic";
}

export interface PlanQueryResponse {
  question: string;
  dataset_id: DatasetId;
  record_id: string;
  max_turns: number;
  turns_executed: number;
  halted_by_max_turns: boolean;
  halted_on_error: boolean;
  stop_reason: string;
  execution_mode: string;
  plan: InvestigationPlan;
  step_traces: PlanExecutionTraceItem[];
  tool_outputs: Record<string, unknown>;
  tool_schemas: Array<Record<string, unknown>>;
  grounded_answer: string;
}

export interface SarCaseFile {
  explanation: {
    source: "stored_investigation" | "recomputed" | "unavailable";
    source_note: string;
    paragraphs: Array<{ title: string; text: string }>;
    evidence: Array<{ claim_id: string; origin: string; source_paths: string[]; value: unknown }>;
  };
  export_check: { passed: boolean; stored_as_verified: boolean; issues: string[] };
  key_tables: Array<{ title: string; columns: string[]; rows: string[][]; total_rows: number }>;
  information_not_in_dataset: string[];
  review_checklist: string[];
}

export interface StructuredSarReport {
  header: {
    report_id: string;
    investigation_id: string;
    report_generated_at: string;
    investigation_created_at: string;
    investigation_updated_at: string;
    dataset_id: DatasetId;
    graph_ontology: GraphOntology;
    temporal_index: number;
    temporal_unit: "step" | "time_step";
    model_run_id: string;
    execution_mode: string;
    investigation_status: string;
  };
  raw_quantitative_evidence: {
    identifiers: {
      focal_record_id: string;
      entity_focus_label: string;
      account_ids: string[];
      transaction_ids: string[];
      transfer_record_ids: string[];
      flow_edge_ids: string[];
    };
    focal_entity_details: {
      record_kind: "transfer_edge" | "transaction_node";
      details: Record<string, unknown>;
    };
    detected_graph_patterns: PatternDetectionFinding[];
    pattern_counts: Record<string, number>;
    subgraph_summary: {
      hop_depth: number;
      truncated: boolean;
      node_count: number;
      edge_count: number;
      sample_nodes: Array<Record<string, unknown>>;
      sample_edges: Array<Record<string, unknown>>;
    };
    risk_scoring: {
      raw_probability: number;
      calibrated_probability: number;
      risk_score: number;
      risk_tier: RiskTier;
      recommended_action: string;
    };
    shap_explanation: {
      shap_base_value: number;
      graph_contribution_ratio: number;
      top_attributions: ShapFeatureAttribution[];
      anonymized_caveat?: string | null;
    };
  };
  verified_grounded_claims: {
    grounding_verified: boolean;
    grounding_warnings: string[];
    summary_claims: GroundedClaim[];
    typology_claims: GroundedClaim[];
    next_step_claims: GroundedClaim[];
  };
  compiled_agent_narrative: {
    executive_summary: string;
    typology_mapping: TypologyMappingItem[];
    recommended_next_steps: RecommendedStepItem[];
    sentence_bindings: SentenceClaimBinding[];
    benign_alternatives: string[];
    agent_trace_steps: Array<Record<string, unknown>>;
  };
  analyst_review: {
    analyst_disposition: string;
    analyst_notes: string;
    review_complete: boolean;
    incomplete_fields: string[];
  };
  disclaimers_and_limitations: {
    dataset_proxy_disclaimer: string;
    pattern_heuristic_disclaimer: string;
    investigation_limitations: string;
    legal_non_proof_caveat: string;
  };
  quality_rubric?: SarQualityRubric | null;
  case_file?: SarCaseFile | null;
}

export interface EvaluationLabelAuditDTO {
  dataset_id: DatasetId;
  record_id: string;
  split: string;
  proxy_ground_truth: string;
  label_source: string;
}

export type SseInvestigationEvent =
  | {
      event: "agent_started";
      data: {
        investigation_id: string;
        agent_name: string;
        step_order: number;
        iteration: number;
      };
    }
  | {
      event: "agent_completed";
      data: {
        investigation_id: string;
        agent_name: string;
        step_order: number;
        iteration: number;
        latency_ms: number;
        token_usage?: Record<string, unknown> | null;
      };
    }
  | {
      event: "done";
      data: {
        investigation_id: string;
        status: string;
        grounding_verified: boolean;
        recommended_action: string;
      };
    };
