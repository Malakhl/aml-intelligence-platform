import React, { useEffect, useMemo, useRef, useState } from "react";
import cytoscape from "cytoscape";
import { Compass, Layers, Search, Sparkles } from "lucide-react";
import type {
  EllipticFlowEdge,
  EllipticTxNode,
  GraphSubgraphPayload,
  PatternDetectionFinding,
  PaySimAccountNode,
  PaySimTransferEdge,
} from "../../types/aml";
import { formatMoney, OntologyPill, shortRecordId } from "../common/RiskBadge";
import { buildEllipticElements, ellipticStylesheet } from "./ellipticStyles";
import { buildPaySimElements, paysimStylesheet } from "./paysimStyles";

type LayoutName = "cose" | "breadthfirst" | "concentric";

type SelectedElement =
  | { ontology: "account_transfer_network"; kind: "node"; data: PaySimAccountNode }
  | { ontology: "account_transfer_network"; kind: "edge"; data: PaySimTransferEdge }
  | { ontology: "transaction_dependency_graph"; kind: "node"; data: EllipticTxNode }
  | { ontology: "transaction_dependency_graph"; kind: "edge"; data: EllipticFlowEdge }
  | null;

export function GraphExplorer({
  subgraph,
  patterns = [],
  hopDepth,
  onHopDepthChange,
  highlightedPatternIndex,
  onSelectPatternIndex,
  focusedRecordId,
}: {
  subgraph: GraphSubgraphPayload;
  patterns?: PatternDetectionFinding[];
  hopDepth: number;
  onHopDepthChange?: (nextHops: number) => void;
  highlightedPatternIndex: number | null;
  onSelectPatternIndex?: (idx: number | null) => void;
  focusedRecordId?: string | null;
}): React.ReactElement {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<cytoscape.Core | null>(null);

  const [layout, setLayout] = useState<LayoutName>("cose");
  const [searchTerm, setSearchTerm] = useState("");
  const [selected, setSelected] = useState<SelectedElement>(null);

  const activePattern =
    highlightedPatternIndex !== null ? patterns[highlightedPatternIndex] ?? null : null;

  const { highlightedNodes, highlightedEdges } = useMemo(() => {
    if (!activePattern) {
      return {
        highlightedNodes: new Set<string>(),
        highlightedEdges: new Set<string>(),
      };
    }
    return {
      highlightedNodes: new Set(activePattern.involved_nodes),
      highlightedEdges: new Set(activePattern.relevant_edges),
    };
  }, [activePattern]);

  const isPaySim = subgraph.graph_ontology === "account_transfer_network";
  const activeSelected =
    selected && selected.ontology === subgraph.graph_ontology ? selected : null;

  // Select focal element initially for clear immediate inspector context
  useEffect(() => {
    setSearchTerm("");
    if (subgraph.graph_ontology === "account_transfer_network") {
      const focalEdge = subgraph.edges.find((e) => e.is_focal_record) ?? subgraph.edges[0];
      if (focalEdge) {
        setSelected({ ontology: "account_transfer_network", kind: "edge", data: focalEdge });
      } else if (subgraph.nodes[0]) {
        setSelected({ ontology: "account_transfer_network", kind: "node", data: subgraph.nodes[0] });
      } else {
        setSelected(null);
      }
    } else {
      const focalNode = subgraph.nodes.find((n) => n.is_focal_record) ?? subgraph.nodes[0];
      if (focalNode) {
        setSelected({ ontology: "transaction_dependency_graph", kind: "node", data: focalNode });
      } else if (subgraph.edges[0]) {
        setSelected({ ontology: "transaction_dependency_graph", kind: "edge", data: subgraph.edges[0] });
      } else {
        setSelected(null);
      }
    }
  }, [subgraph]);

  // Mount & update Cytoscape safely (gracefully degrades if canvas unavailable in jsdom)
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const elements =
      subgraph.graph_ontology === "account_transfer_network"
        ? buildPaySimElements(subgraph, highlightedNodes, highlightedEdges)
        : buildEllipticElements(subgraph, highlightedNodes, highlightedEdges);

    const style =
      subgraph.graph_ontology === "account_transfer_network"
        ? paysimStylesheet
        : ellipticStylesheet;

    let cy: cytoscape.Core | null = null;
    try {
      const isJsdom = typeof navigator !== "undefined" && /jsdom/i.test(navigator.userAgent);
      cy = cytoscape({
        container: isJsdom ? undefined : container,
        headless: isJsdom,
        elements,
        style,
        layout: {
          name: layout,
          animate: false,
          padding: 28,
        },
        minZoom: 0.25,
        maxZoom: 3.0,
      });

      cy.on("tap", "node", (evt) => {
        const nodeId = String(evt.target.id());
        if (subgraph.graph_ontology === "account_transfer_network") {
          const match = subgraph.nodes.find((n) => n.account_id === nodeId);
          if (match) setSelected({ ontology: "account_transfer_network", kind: "node", data: match });
        } else {
          const match = subgraph.nodes.find((n) => n.tx_id === nodeId);
          if (match) setSelected({ ontology: "transaction_dependency_graph", kind: "node", data: match });
        }
      });

      cy.on("tap", "edge", (evt) => {
        const edgeId = String(evt.target.id());
        if (subgraph.graph_ontology === "account_transfer_network") {
          const match = subgraph.edges.find((e) => e.record_id === edgeId);
          if (match) setSelected({ ontology: "account_transfer_network", kind: "edge", data: match });
        } else {
          const match = subgraph.edges.find((e) => e.edge_id === edgeId);
          if (match) setSelected({ ontology: "transaction_dependency_graph", kind: "edge", data: match });
        }
      });

      cyRef.current = cy;
    } catch {
      cyRef.current = null;
    }

    return () => {
      if (cy) {
        cy.destroy();
      }
      cyRef.current = null;
    };
  }, [subgraph, layout, highlightedNodes, highlightedEdges]);

  // Focus Cytoscape element when an EvidenceReference or search query selects an ID
  const focusEntity = (query: string): void => {
    const trimmed = query.trim().toLowerCase();
    if (!trimmed) return;

    if (subgraph.graph_ontology === "account_transfer_network") {
      const nodeMatch = subgraph.nodes.find((n) => n.account_id.toLowerCase().includes(trimmed));
      if (nodeMatch) {
        setSelected({ ontology: "account_transfer_network", kind: "node", data: nodeMatch });
        const ele = cyRef.current?.getElementById(nodeMatch.account_id);
        if (ele && ele.length > 0) {
          ele.select();
          cyRef.current?.animate({ fit: { eles: ele.closedNeighborhood(), padding: 48 }, duration: 250 });
        }
        return;
      }
      const edgeMatch = subgraph.edges.find((e) => e.record_id.toLowerCase().includes(trimmed));
      if (edgeMatch) {
        setSelected({ ontology: "account_transfer_network", kind: "edge", data: edgeMatch });
        const ele = cyRef.current?.getElementById(edgeMatch.record_id);
        if (ele && ele.length > 0) {
          ele.select();
          cyRef.current?.animate({ fit: { eles: ele.connectedNodes(), padding: 48 }, duration: 250 });
        }
      }
    } else {
      const nodeMatch = subgraph.nodes.find((n) => n.tx_id.toLowerCase().includes(trimmed));
      if (nodeMatch) {
        setSelected({ ontology: "transaction_dependency_graph", kind: "node", data: nodeMatch });
        const ele = cyRef.current?.getElementById(nodeMatch.tx_id);
        if (ele && ele.length > 0) {
          ele.select();
          cyRef.current?.animate({ fit: { eles: ele.closedNeighborhood(), padding: 48 }, duration: 250 });
        }
        return;
      }
      const edgeMatch = subgraph.edges.find((e) => e.edge_id.toLowerCase().includes(trimmed));
      if (edgeMatch) {
        setSelected({ ontology: "transaction_dependency_graph", kind: "edge", data: edgeMatch });
      }
    }
  };

  useEffect(() => {
    if (focusedRecordId) {
      focusEntity(focusedRecordId);
    }
  }, [focusedRecordId]);

  return (
    <div className="panel-card overflow-hidden" data-testid="graph-explorer">
      <div className="panel-header flex-wrap">
        <div className="flex flex-wrap items-center gap-2.5">
          <h3 className="text-sm font-semibold text-white">
            {isPaySim ? "Account Transfer Network Explorer" : "Bitcoin UTXO Transaction Graph"}
          </h3>
          <OntologyPill ontology={subgraph.graph_ontology} />
          <span className="font-mono text-xs text-slate-400">
            {subgraph.nodes.length} nodes / {subgraph.edges.length} edges
          </span>
          {subgraph.truncated && (
            <span className="rounded border border-amber-500/40 bg-amber-950/60 px-2 py-0.5 text-[11px] text-amber-300">
              Bounded K-Hop Cap
            </span>
          )}
        </div>

        {/* Interactive Graph Toolbar */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") focusEntity(searchTerm);
              }}
              placeholder={isPaySim ? "Search account / record ID..." : "Search tx_id / edge ID..."}
              className="w-48 rounded-lg border border-slate-700 bg-navy-950 py-1.5 pl-8 pr-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
            />
          </div>

          {onHopDepthChange && (
            <label className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1 text-xs text-slate-300">
              <Layers className="h-3.5 w-3.5 text-sky-400" />
              <span>Hops:</span>
              <input
                type="range"
                min={1}
                max={3}
                step={1}
                value={hopDepth}
                onChange={(e) => onHopDepthChange(Number(e.target.value))}
                className="w-14 accent-sky-400"
                aria-label="Hop depth"
              />
              <span className="font-mono text-sky-300">{hopDepth}</span>
            </label>
          )}

          <label className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-950 px-2.5 py-1 text-xs text-slate-300">
            <Compass className="h-3.5 w-3.5 text-sky-400" />
            <select
              aria-label="Graph layout"
              value={layout}
              onChange={(e) => setLayout(e.target.value as LayoutName)}
              className="bg-transparent text-xs text-slate-100 focus:outline-none"
            >
              <option value="cose" className="bg-navy-900">Force (cose)</option>
              <option value="breadthfirst" className="bg-navy-900">Hierarchy (breadthfirst)</option>
              <option value="concentric" className="bg-navy-900">Radial (concentric)</option>
            </select>
          </label>
        </div>
      </div>

      {/* Detected Pattern Highlight Bar */}
      {patterns.length > 0 && (
        <div className="border-b border-slate-800/80 bg-navy-950/70 px-4 py-2 flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1 text-slate-400 font-medium">
            <Sparkles className="h-3.5 w-3.5 text-amber-400" />
            Highlight Pattern Path:
          </span>
          <button
            type="button"
            onClick={() => onSelectPatternIndex?.(null)}
            className={`rounded-md border px-2 py-0.5 font-mono text-[11px] ${
              highlightedPatternIndex === null
                ? "border-sky-500/50 bg-sky-950/60 text-sky-200"
                : "border-slate-700 bg-navy-900 text-slate-400 hover:text-slate-200"
            }`}
          >
            Focal Only
          </button>
          {patterns.map((p, idx) => {
            const active = highlightedPatternIndex === idx;
            return (
              <button
                key={`${p.pattern_type}-${idx}`}
                type="button"
                onClick={() => onSelectPatternIndex?.(active ? null : idx)}
                className={`rounded-md border px-2 py-0.5 font-mono text-[11px] transition-colors ${
                  active
                    ? "border-rose-500/60 bg-rose-950/70 text-rose-200"
                    : "border-slate-700 bg-navy-900 text-slate-300 hover:border-slate-500"
                }`}
              >
                {p.pattern_type} ({Math.round(p.rule_strength * 100)}%)
              </button>
            );
          })}
        </div>
      )}

      {/* Split Canvas + Ontology-Specific Detail Drawer */}
      <div className="grid grid-cols-1 xl:grid-cols-12">
        <div className="xl:col-span-8 relative min-h-[380px] bg-navy-950 border-b xl:border-b-0 xl:border-r border-slate-800/80">
          <div
            ref={containerRef}
            className="h-[380px] w-full"
            aria-label={isPaySim ? "PaySim account transfer Cytoscape canvas" : "Elliptic UTXO flow Cytoscape canvas"}
          />

          {/* Compact Legend Overlay */}
          <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-3 rounded-lg border border-slate-800 bg-navy-900/90 px-3 py-1.5 text-[11px] text-slate-300 backdrop-blur">
            {isPaySim ? (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-cyan-500" /> Customer (C)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-amber-500" /> Merchant (M)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-rose-500" /> Focal Transfer (thickness ~ log amount)
                </span>
              </>
            ) : (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rotate-45 bg-indigo-500" /> Bitcoin Tx (masked_for_inference)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-indigo-400" /> UTXO Payment Flow
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 border-t border-dashed border-purple-400" /> Cross-Step Flow
                </span>
              </>
            )}
          </div>
        </div>

        {/* Right Detail Inspector Drawer */}
        <div
          className="xl:col-span-4 p-4 bg-navy-900/70 space-y-3 text-xs"
          data-testid="graph-ontology-inspector"
        >
          <div className="flex items-center justify-between border-b border-slate-800 pb-2">
            <span className="font-semibold text-slate-200 uppercase tracking-wider text-[11px]">
              {isPaySim ? "Account / Transfer Inspector" : "Bitcoin UTXO Tx Inspector"}
            </span>
            <span className="font-mono text-[11px] text-slate-400">
              {activeSelected ? (activeSelected.kind === "node" ? "Node" : "Edge") : "Click graph"}
            </span>
          </div>

          {activeSelected === null ? (
            <p className="text-slate-400">Select any node or edge on the network graph to inspect its ontology properties.</p>
          ) : activeSelected.ontology === "account_transfer_network" ? (
            activeSelected.kind === "node" ? (
              (() => {
                const n = activeSelected.data;
                return (
                  <dl className="space-y-2">
                    <div className="flex justify-between">
                      <dt className="text-slate-400">Account ID</dt>
                      <dd className="font-mono text-cyan-300">{n.account_id}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-400">Entity Role</dt>
                      <dd className="font-mono text-slate-100">
                        {n.account_prefix === "C" ? "Customer (C)" : n.account_prefix === "M" ? "Merchant (M)" : "Unknown"}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-400">Window In / Out Degree</dt>
                      <dd className="font-mono text-slate-100">
                        {n.in_degree_window} in / {n.out_degree_window} out
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-400">Total Sent (Causal Window)</dt>
                      <dd className="font-mono text-amber-300">{formatMoney(n.total_sent_window)}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-400">Total Received</dt>
                      <dd className="font-mono text-emerald-300">{formatMoney(n.total_received_window)}</dd>
                    </div>
                  </dl>
                );
              })()
            ) : (
              (() => {
                const e = activeSelected.data;
                return (
                  <dl className="space-y-2">
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-400">Transfer Record ID</dt>
                      <dd className="font-mono text-cyan-300 text-right break-all" title={e.record_id}>
                        {shortRecordId(e.record_id, 14, 10)}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-400">Route</dt>
                      <dd className="font-mono text-slate-100">
                        {e.source_account} → {e.target_account}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-400">Tx Type &amp; Step</dt>
                      <dd className="font-mono text-slate-100">
                        {e.tx_type} @ step {e.step}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-400">Transfer Amount</dt>
                      <dd className="font-mono text-rose-300 font-semibold">{formatMoney(e.amount)}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-400">Source Row Index</dt>
                      <dd className="font-mono text-slate-300">{e.source_row_index}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-400">Focal Record</dt>
                      <dd className="font-mono text-slate-200">{e.is_focal_record ? "YES" : "NO"}</dd>
                    </div>
                  </dl>
                );
              })()
            )
          ) : activeSelected.kind === "node" ? (
            (() => {
              const n = activeSelected.data;
              return (
                <dl className="space-y-2">
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Bitcoin Tx ID</dt>
                    <dd className="font-mono text-indigo-300">{n.tx_id}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Time Step</dt>
                    <dd className="font-mono text-slate-100">step {n.time_step} (1–49)</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Inference Label State</dt>
                    <dd className="font-mono text-amber-300">{n.label_at_evaluation}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Causal Degrees (&le; t)</dt>
                    <dd className="font-mono text-slate-100">
                      {n.in_degree} in / {n.out_degree} out
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Local Causal PageRank</dt>
                    <dd className="font-mono text-sky-300">{n.local_pagerank.toExponential(3)}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Focal Transaction</dt>
                    <dd className="font-mono text-slate-200">{n.is_focal_record ? "YES" : "NO"}</dd>
                  </div>
                  <p className="mt-2 rounded border border-indigo-500/30 bg-indigo-950/40 p-2 text-[11px] text-indigo-200">
                    Unlabeled/unknown nodes are never merged into licit counts; graph inference remains strictly masked.
                  </p>
                </dl>
              );
            })()
          ) : (
            (() => {
              const e = activeSelected.data;
              return (
                <dl className="space-y-2">
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Edge Semantics</dt>
                    <dd className="font-mono text-indigo-300">UTXO Payment Flow</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Flow Edge ID</dt>
                    <dd className="font-mono text-slate-100">{e.edge_id}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Step Progression</dt>
                    <dd className="font-mono text-slate-100">
                      t={e.source_time_step} → t={e.target_time_step}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Cross-Step Edge</dt>
                    <dd className="font-mono text-purple-300">{e.is_cross_step ? "YES" : "NO (intra-step)"}</dd>
                  </div>
                </dl>
              );
            })()
          )}
        </div>
      </div>
    </div>
  );
}
