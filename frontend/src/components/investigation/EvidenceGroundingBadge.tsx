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
              ? "border-emerald-200 bg-emerald-50 text-emerald-700"
              : "border-amber-200 bg-amber-50 text-amber-700"
          }`}
        >
          {verified ? (
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
          ) : (
            <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
          )}
          {verified ? "PROPOSITION GROUNDING VERIFIED" : "GROUNDING WARNINGS DETECTED"}
        </span>
        <span className="font-mono text-xs text-slate-500">{claims.length} verified claim(s)</span>
      </div>

      {warnings.length > 0 && (
        <ul className="rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-700 space-y-1">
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
              className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs space-y-1.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono font-semibold text-blue-700">{claim.claim_id}</span>
                <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[10px] text-slate-700">
                  {claim.proposition.predicate} {claim.proposition.operator}{" "}
                  {Array.isArray(claim.proposition.value)
                    ? claim.proposition.value.join(", ")
                    : String(claim.proposition.value)}
                </span>
              </div>
              <p className="text-slate-800 leading-relaxed">{claim.rendered_statement}</p>
              <div className="flex flex-wrap gap-1.5 pt-1">
                {claim.evidence_refs.map((ref, rIdx) => (
                  <button
                    key={`${claim.claim_id}-${rIdx}`}
                    type="button"
                    onClick={() => onSelectEvidence?.(ref)}
                    className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-0.5 font-mono text-[10px] text-cyan-700 hover:border-cyan-200 hover:bg-cyan-50"
                    title="Focus evidence entity in Graph Explorer"
                  >
                    <Link2 className="h-3 w-3" />
                    <span>{ref.source_path}</span>
                    <span className="text-slate-500">={String(ref.expected_value)}</span>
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
