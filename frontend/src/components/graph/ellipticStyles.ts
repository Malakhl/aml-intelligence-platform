import type cytoscape from "cytoscape";
import type { EllipticTxGraphPayload } from "../../types/aml";

export function buildEllipticElements(
  payload: EllipticTxGraphPayload,
  highlightedNodes: Set<string>,
  highlightedEdges: Set<string>,
): cytoscape.ElementDefinition[] {
  const nodes: cytoscape.ElementDefinition[] = payload.nodes.map((node) => {
    const degree = node.in_degree + node.out_degree;
    const size = Math.max(26, Math.min(46, 24 + degree * 2.5));
    return {
      data: {
        id: node.tx_id,
        label: `tx:${node.tx_id} (t=${node.time_step})`,
        node_kind: node.node_kind,
        tx_id: node.tx_id,
        time_step: node.time_step,
        label_at_evaluation: node.label_at_evaluation,
        in_degree: node.in_degree,
        out_degree: node.out_degree,
        local_pagerank: node.local_pagerank,
        is_focal_record: node.is_focal_record ? "yes" : "no",
        is_pattern_hit: highlightedNodes.has(node.tx_id) ? "yes" : "no",
        size,
      },
    };
  });

  const edges: cytoscape.ElementDefinition[] = payload.edges.map((edge) => ({
    data: {
      id: edge.edge_id,
      source: edge.source_tx_id,
      target: edge.target_tx_id,
      label: "UTXO Payment Flow",
      edge_kind: edge.edge_kind,
      edge_id: edge.edge_id,
      source_time_step: edge.source_time_step,
      target_time_step: edge.target_time_step,
      is_cross_step: edge.is_cross_step ? "yes" : "no",
      is_pattern_hit: highlightedEdges.has(edge.edge_id) ? "yes" : "no",
    },
  }));

  return [...nodes, ...edges];
}

export const ellipticStylesheet: cytoscape.StylesheetStyle[] = [
  {
    selector: "node",
    style: {
      shape: "hexagon",
      "background-color": "#3730a3",
      "border-color": "#818cf8",
      "border-width": 1.8,
      color: "#e0e7ff",
      label: "data(label)",
      "font-size": 9,
      "font-family": "JetBrains Mono, monospace",
      "text-valign": "bottom",
      "text-margin-y": 5,
      width: "data(size)",
      height: "data(size)",
    },
  },
  {
    selector: 'node[is_pattern_hit = "yes"]',
    style: {
      "background-color": "#9a3412",
      "border-color": "#fb923c",
      "border-width": 2.8,
    },
  },
  {
    selector: 'node[is_focal_record = "yes"]',
    style: {
      "background-color": "#9f1239",
      "border-color": "#fb7185",
      "border-width": 3.5,
    },
  },
  {
    selector: "edge",
    style: {
      width: 2.2,
      "line-color": "#6366f1",
      "target-arrow-color": "#818cf8",
      "target-arrow-shape": "triangle",
      "curve-style": "bezier",
      opacity: 0.78,
      "font-size": 8,
      color: "#a5b4fc",
    },
  },
  {
    selector: 'edge[is_cross_step = "yes"]',
    style: {
      "line-style": "dashed",
      "line-color": "#a855f7",
      "target-arrow-color": "#c084fc",
    },
  },
  {
    selector: 'edge[is_pattern_hit = "yes"]',
    style: {
      width: 3.4,
      "line-color": "#fb923c",
      "target-arrow-color": "#fb923c",
      opacity: 1,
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
