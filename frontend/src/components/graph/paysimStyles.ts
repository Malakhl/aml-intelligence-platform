import type cytoscape from "cytoscape";
import type { PaySimAccountGraphPayload } from "../../types/aml";

export function buildPaySimElements(
  payload: PaySimAccountGraphPayload,
  highlightedNodes: Set<string>,
  highlightedEdges: Set<string>,
): cytoscape.ElementDefinition[] {
  const nodes: cytoscape.ElementDefinition[] = payload.nodes.map((node) => ({
    data: {
      id: node.account_id,
      label: node.account_id,
      node_kind: node.node_kind,
      account_prefix: node.account_prefix,
      in_degree_window: node.in_degree_window,
      out_degree_window: node.out_degree_window,
      total_sent_window: node.total_sent_window,
      total_received_window: node.total_received_window,
      is_pattern_hit: highlightedNodes.has(node.account_id) ? "yes" : "no",
    },
  }));

  const edges: cytoscape.ElementDefinition[] = payload.edges.map((edge) => {
    const thickness = Math.max(1.5, Math.min(7.0, 1.0 + Math.log10(1 + edge.amount)));
    return {
      data: {
        id: edge.record_id,
        source: edge.source_account,
        target: edge.target_account,
        label: `${edge.tx_type} $${edge.amount.toLocaleString(undefined, { maximumFractionDigits: 0 })} @t=${edge.step}`,
        edge_kind: edge.edge_kind,
        record_id: edge.record_id,
        tx_type: edge.tx_type,
        amount: edge.amount,
        step: edge.step,
        source_row_index: edge.source_row_index,
        file_sha256: edge.file_sha256,
        is_focal_record: edge.is_focal_record ? "yes" : "no",
        is_pattern_hit: highlightedEdges.has(edge.record_id) ? "yes" : "no",
        thickness,
      },
    };
  });

  return [...nodes, ...edges];
}

export const paysimStylesheet: cytoscape.StylesheetStyle[] = [
  {
    selector: "node",
    style: {
      "background-color": "#0e7490",
      "border-color": "#22d3ee",
      "border-width": 1.5,
      color: "#f1f5f9",
      label: "data(label)",
      "font-size": 10,
      "font-family": "JetBrains Mono, monospace",
      "text-valign": "bottom",
      "text-margin-y": 5,
      width: 28,
      height: 28,
      shape: "ellipse",
    },
  },
  {
    selector: 'node[account_prefix = "M"]',
    style: {
      shape: "round-rectangle",
      "background-color": "#b45309",
      "border-color": "#fbbf24",
    },
  },
  {
    selector: 'node[account_prefix = "UNKNOWN"]',
    style: {
      shape: "diamond",
      "background-color": "#475569",
      "border-color": "#94a3b8",
    },
  },
  {
    selector: 'node[is_pattern_hit = "yes"]',
    style: {
      "border-color": "#f43f5e",
      "border-width": 3,
      "background-color": "#881337",
    },
  },
  {
    selector: "edge",
    style: {
      width: "data(thickness)",
      "line-color": "#38bdf8",
      "target-arrow-color": "#38bdf8",
      "target-arrow-shape": "triangle",
      "curve-style": "bezier",
      opacity: 0.72,
      "font-size": 8,
      color: "#cbd5e1",
      "text-background-color": "#091224",
      "text-background-opacity": 0.85,
      "text-background-padding": "2px",
    },
  },
  {
    selector: 'edge[is_pattern_hit = "yes"]',
    style: {
      "line-color": "#fb7185",
      "target-arrow-color": "#fb7185",
      opacity: 0.95,
    },
  },
  {
    selector: 'edge[is_focal_record = "yes"]',
    style: {
      "line-color": "#f43f5e",
      "target-arrow-color": "#f43f5e",
      width: 4.5,
      opacity: 1,
      label: "data(label)",
    },
  },
  {
    selector: ":selected",
    style: {
      "border-color": "#ffffff",
      "border-width": 3,
      "line-color": "#ffffff",
      "target-arrow-color": "#ffffff",
      opacity: 1,
    },
  },
];
