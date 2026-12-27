import React, { useEffect, useMemo, useRef, useState } from "react";
import cytoscape from "cytoscape";
import { Maximize, Minus, Plus, Search } from "lucide-react";
import type {
  EllipticFlowEdge,
  EllipticTxNode,
  GraphSubgraphPayload,
  PatternDetectionFinding,
  PaySimAccountNode,
  PaySimTransferEdge,
} from "../../types/aml";
import { formatMoney, OntologyPill, shortRecordId } from "../common/RiskBadge";
import { patternName } from "../common/Ui";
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
  const cardRef = useRef<HTMLDivElement | null>(null);

  const [isFullscreen, setIsFullscreen] = useState(false);
  useEffect(() => {
    const onChange = (): void => setIsFullscreen(document.fullscreenElement === cardRef.current);
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);
  useEffect(() => {
    cyRef.current?.resize();
    cyRef.current?.fit(undefined, 28);
  }, [isFullscreen]);

  const zoomBy = (factor: number): void => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.zoom({ level: cy.zoom() * factor, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } });
  };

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

      // Keep very small networks at a readable size instead of filling the canvas.
      if (cy.zoom() > 1.3) {
        cy.zoom(1.3);
        cy.center();
      }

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
    <div ref={cardRef} className="panel-card overflow-auto" data-testid="graph-explorer">
      <div className="panel-header flex-wrap">
        <div className="flex flex-wrap items-center gap-2.5">
          <h3 className="font-semibold text-slate-900">Network</h3>
          <OntologyPill ontology={subgraph.graph_ontology} />
          <span className="text-xs text-slate-600">
            {subgraph.nodes.length} {isPaySim ? "accounts" : "transactions"}, {subgraph.edges.length}{" "}
            {isPaySim ? "transfer" : "link"}
            {subgraph.edges.length === 1 ? "" : "s"}
          </span>
          {subgraph.truncated && (
            <span className="rounded border border-amber-200 bg-amber-50 px-2 py-0.5 text-xs text-amber-700">
              Partial network: size limit reached
            </span>
          )}
        </div>

        {/* Interactive Graph Toolbar */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") focusEntity(searchTerm);
              }}
              placeholder={isPaySim ? "Find an account" : "Find a transaction"}
              className="w-48 rounded-lg border border-slate-300 bg-white py-1.5 pl-8 pr-2.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none"
            />
          </div>

          {onHopDepthChange && (
            <label className="flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs text-slate-700">
              <span>Distance</span>
              <input
                type="range"
                min={1}
                max={3}
                step={1}
                value={hopDepth}
                onChange={(e) => onHopDepthChange(Number(e.target.value))}
                className="w-14 accent-blue-600"
                aria-label="Hop depth"
              />
              <span className="font-mono text-blue-700">{hopDepth}</span>
            </label>
          )}

          <label className="flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs text-slate-700">
            <span>Layout</span>
            <select
              aria-label="Graph layout"
              value={layout}
              onChange={(e) => setLayout(e.target.value as LayoutName)}
              className="bg-transparent text-xs text-slate-900 focus:outline-none"
            >
              <option value="cose" className="bg-white">Free</option>
              <option value="breadthfirst" className="bg-white">Tree</option>
              <option value="concentric" className="bg-white">Circle</option>
            </select>
          </label>
          <button
            type="button"
            aria-label={isFullscreen ? "Leave full screen" : "Full screen"}
            onClick={() =>
              void (isFullscreen ? document.exitFullscreen() : cardRef.current?.requestFullscreen())
            }
            className="btn-light px-2"
          >
            <Maximize className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Detected Pattern Highlight Bar */}
      {patterns.length > 0 && (
        <div className="border-b border-slate-200 bg-slate-50 px-4 py-2 flex flex-wrap items-center gap-2 text-xs">
          <span className="font-medium text-slate-600">Show a pattern:</span>
          <button
            type="button"
            onClick={() => onSelectPatternIndex?.(null)}
            className={`rounded-md border px-2.5 py-1 text-xs ${
              highlightedPatternIndex === null
                ? "border-blue-200 bg-blue-50 text-blue-700"
                : "border-slate-300 bg-white text-slate-600 hover:text-slate-800"
            }`}
          >
            None
          </button>
          {patterns.map((p, idx) => {
            const active = highlightedPatternIndex === idx;
            return (
              <button
                key={`${p.pattern_type}-${idx}`}
                type="button"
                onClick={() => onSelectPatternIndex?.(active ? null : idx)}
                className={`rounded-md border px-2.5 py-1 text-xs transition-colors ${
                  active
                    ? "border-violet-300 bg-violet-50 text-violet-800"
                    : "border-slate-300 bg-white text-slate-700 hover:border-slate-400"
                }`}
              >
                {patternName(p.pattern_type)}
              </button>
            );
          })}
        </div>
      )}

      {/* Split Canvas + Ontology-Specific Detail Drawer */}
      <div className="grid grid-cols-1 xl:grid-cols-12">
        <div className="xl:col-span-8 relative bg-white border-b xl:border-b-0 xl:border-r border-slate-200">
          <div
            ref={containerRef}
            className={`w-full ${isFullscreen ? "h-[80vh]" : "h-[440px]"}`}
            aria-label={isPaySim ? "PaySim account transfer Cytoscape canvas" : "Elliptic UTXO flow Cytoscape canvas"}
          />

          <div className="absolute left-3 top-3 flex flex-col gap-1">
            <button type="button" aria-label="Zoom in" onClick={() => zoomBy(1.3)} className="btn-light px-2">
              <Plus className="h-4 w-4" />
            </button>
            <button type="button" aria-label="Zoom out" onClick={() => zoomBy(1 / 1.3)} className="btn-light px-2">
              <Minus className="h-4 w-4" />
            </button>
          </div>

          {/* Legend */}
          <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-3 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-700">
            {isPaySim ? (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-brand-500" /> Customer account
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-[#f59542]" /> Merchant account
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#e02f3f]" /> Transfer under review
                </span>
              </>
            ) : (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-brand-500" /> Bitcoin transaction
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#e02f3f]" /> Transaction under review
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 border-t border-dashed border-[#f59542]" /> Link across time steps
                </span>
              </>
            )}
          </div>
        </div>

        {/* Right Detail Inspector Drawer */}
        <div
          className="xl:col-span-4 p-4 bg-white space-y-3 text-sm"
          data-testid="graph-ontology-inspector"
        >
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <span className="font-semibold text-slate-800 text-sm">
              {isPaySim ? "Account / Transfer Inspector" : "Bitcoin UTXO Tx Inspector"}
            </span>
            <span className="font-mono text-xs text-slate-600">
              {activeSelected ? (activeSelected.kind === "node" ? "Node" : "Edge") : "Click graph"}
            </span>
          </div>

          {activeSelected === null ? (
            <p className="text-slate-600">Click a point or a line in the network to see its details.</p>
          ) : activeSelected.ontology === "account_transfer_network" ? (
            activeSelected.kind === "node" ? (
              (() => {
                const n = activeSelected.data;
                return (
                  <dl className="space-y-2">
                    <div className="flex justify-between">
                      <dt className="text-slate-600">Account ID</dt>
                      <dd className="font-mono text-cyan-700">{n.account_id}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-600">Account type</dt>
                      <dd className="font-mono text-slate-900">
                        {n.account_prefix === "C" ? "Customer" : n.account_prefix === "M" ? "Merchant" : "Unknown"}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-600">Transfers in / out</dt>
                      <dd className="font-mono text-slate-900">
                        {n.in_degree_window} in / {n.out_degree_window} out
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-600">Total sent</dt>
                      <dd className="font-mono text-amber-700">{formatMoney(n.total_sent_window)}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-600">Total received</dt>
                      <dd className="font-mono text-emerald-700">{formatMoney(n.total_received_window)}</dd>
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
                      <dt className="text-slate-600">Transfer ID</dt>
                      <dd className="font-mono text-cyan-700 text-right break-all" title={e.record_id}>
                        {shortRecordId(e.record_id, 14, 10)}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-600">Route</dt>
                      <dd className="font-mono text-slate-900">
                        {e.source_account} → {e.target_account}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-600">Type and step</dt>
                      <dd className="font-mono text-slate-900">
                        {e.tx_type} @ step {e.step}
                      </dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-600">Amount</dt>
                      <dd className="font-mono text-rose-700 font-semibold">{formatMoney(e.amount)}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-600">Row in the source file</dt>
                      <dd className="font-mono text-slate-700">{e.source_row_index}</dd>
                    </div>
                    <div className="flex justify-between">
                      <dt className="text-slate-600">Under review</dt>
                      <dd className="font-mono text-slate-800">{e.is_focal_record ? "Yes" : "No"}</dd>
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
                    <dt className="text-slate-600">Transaction ID</dt>
                    <dd className="font-mono text-indigo-700">{n.tx_id}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-600">Time Step</dt>
                    <dd className="font-mono text-slate-900">step {n.time_step} (1–49)</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-600">Label</dt>
                    <dd className="font-mono text-amber-700">{n.label_at_evaluation}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-600">Links in / out</dt>
                    <dd className="font-mono text-slate-900">
                      {n.in_degree} in / {n.out_degree} out
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-600">PageRank (importance)</dt>
                    <dd className="font-mono text-blue-700">{n.local_pagerank.toExponential(3)}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-600">Under review</dt>
                    <dd className="font-mono text-slate-800">{n.is_focal_record ? "Yes" : "No"}</dd>
                  </div>
                  <p className="mt-2 rounded border border-indigo-200 bg-indigo-50 p-2 text-xs text-indigo-700">
                    The dataset label stays hidden here, so it cannot influence the analysis.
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
                    <dt className="text-slate-600">Link type</dt>
                    <dd className="font-mono text-indigo-700">Bitcoin flow</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-600">Link ID</dt>
                    <dd className="font-mono text-slate-900">{e.edge_id}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-600">Time steps</dt>
                    <dd className="font-mono text-slate-900">
                      t={e.source_time_step} → t={e.target_time_step}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-600">Across time steps</dt>
                    <dd className="font-mono text-purple-700">{e.is_cross_step ? "Yes" : "No"}</dd>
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
