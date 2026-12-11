import React from "react";
import { AlertTriangle, ShieldCheck, Link2 } from "lucide-react";
import type { EvidenceReference, GroundedClaim } from "../../types/aml";

export function EvidenceGroundingBadge({
  verified,
  warnings = [],
  claims = [],
  onSelectEvidence,
}: {
  verified: boolean;
  warnings?: string[];
  claims?: GroundedClaim[];
  onSelectEvidence?: (ref: EvidenceReference) => void;
}): React.ReactElement {
  return (
    <div className="space-y-3" data-testid="evidence-grounding-panel">
      <div className="flex flex-wrap items-center gap-2">
        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${
            verified
              ? "border-emerald-500/40 bg-emerald-950/60 text-emerald-300"
              : "border-amber-500/40 bg-amber-950/60 text-amber-300"
          }`}
        >
          {verified ? (
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
          ) : (
            <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
          )}
          {verified ? "PROPOSITION GROUNDING VERIFIED" : "GROUNDING WARNINGS DETECTED"}
        </span>
        <span className="font-mono text-xs text-slate-400">{claims.length} verified claim(s)</span>
      </div>

      {warnings.length > 0 && (
        <ul className="rounded-lg border border-amber-500/30 bg-amber-950/30 p-2.5 text-xs text-amber-200 space-y-1">
          {warnings.map((w, idx) => (
            <li key={idx}>• {w}</li>
          ))}
        </ul>
      )}

      {claims.length > 0 && (
        <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
          {claims.map((claim) => (
            <div
              key={claim.claim_id}
              className="rounded-lg border border-slate-800 bg-navy-950/80 p-3 text-xs space-y-1.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono font-semibold text-sky-300">{claim.claim_id}</span>
                <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                  {claim.proposition.predicate} {claim.proposition.operator}{" "}
                  {Array.isArray(claim.proposition.value)
                    ? claim.proposition.value.join(", ")
                    : String(claim.proposition.value)}
                </span>
              </div>
              <p className="text-slate-200 leading-relaxed">{claim.rendered_statement}</p>
              <div className="flex flex-wrap gap-1.5 pt-1">
                {claim.evidence_refs.map((ref, rIdx) => (
                  <button
                    key={`${claim.claim_id}-${rIdx}`}
                    type="button"
                    onClick={() => onSelectEvidence?.(ref)}
                    className="inline-flex items-center gap-1 rounded border border-slate-700 bg-navy-900 px-2 py-0.5 font-mono text-[10px] text-cyan-300 hover:border-cyan-500/60 hover:bg-cyan-950/40"
                    title="Focus evidence entity in Graph Explorer"
                  >
                    <Link2 className="h-3 w-3" />
                    <span>{ref.source_path}</span>
                    <span className="text-slate-400">={String(ref.expected_value)}</span>
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
