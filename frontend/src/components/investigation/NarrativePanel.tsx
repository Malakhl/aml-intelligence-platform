import React from "react";
import { Info, Sparkles } from "lucide-react";
import type { InvestigationNarrative } from "../../types/aml";

/** True only for LLM text that passed validation. Fallback text repeats the official report. */
function isAccepted(
  narrative: InvestigationNarrative | null | undefined,
): narrative is InvestigationNarrative {
  return Boolean(
    narrative?.source &&
      narrative.source !== "deterministic" &&
      narrative.fallback_reason === null &&
      Array.isArray(narrative.sentences) &&
      narrative.sentences.length > 0,
  );
}

/** Optional LLM wording, shown apart from the official report. Renders nothing when there is none. */
export function NarrativePanel({
  narrative,
}: {
  narrative?: InvestigationNarrative | null;
}): React.ReactElement | null {
  if (!isAccepted(narrative)) return null;
  const writer = narrative.source === "gemini" ? "Gemini" : narrative.source;

  return (
    <section
      aria-labelledby="narrative-panel-title"
      data-testid="narrative-panel"
      className="rounded-lg border border-dashed border-violet-500/40 bg-violet-950/20 p-4 space-y-3 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3
          id="narrative-panel-title"
          className="flex items-center gap-2 text-sm font-semibold text-violet-100"
        >
          <Sparkles className="h-4 w-4 text-violet-300" />
          Additional Explanation Written by {writer}
        </h3>
        <span className="rounded border border-violet-500/40 px-2 py-0.5 font-mono text-[11px] text-violet-200">
          Not part of the official report
        </span>
      </div>

      <p className="flex items-start gap-1.5 text-slate-300">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-violet-300" />
        <span>
          This text rewords facts from the official report above. It is not an AML decision and adds
          no new evidence. If the two differ, rely on the official report.
        </span>
      </p>

      <ul className="space-y-2 border-t border-violet-500/20 pt-3">
        {narrative.sentences.map((sentence, index) => (
          <li key={index} className="leading-relaxed text-slate-200">
            {sentence.text}
            <span className="block break-words font-mono text-[10px] text-slate-400">
              Official claims: {sentence.supporting_claim_ids.join(", ")}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}
