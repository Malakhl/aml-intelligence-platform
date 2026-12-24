import React, { useEffect, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Check, ClipboardCheck } from "lucide-react";
import { updateDisposition } from "../../api/client";
import type { DispositionStatus } from "../../types/aml";
import { ErrorAlert } from "../common/ErrorAlert";
import { DispositionBadge } from "../common/RiskBadge";

const DISPOSITIONS: DispositionStatus[] = [
  "PENDING",
  "CONFIRMED_SUSPICIOUS",
  "ESCALATED",
  "FALSE_POSITIVE",
];

export function DispositionPanel({
  investigationId,
  initialDisposition,
  initialNotes,
  updatedAt,
}: {
  investigationId: string;
  initialDisposition?: string | null;
  initialNotes?: string | null;
  updatedAt?: string;
}): React.ReactElement {
  const queryClient = useQueryClient();
  const [disposition, setDisposition] = useState<DispositionStatus>(
    (initialDisposition as DispositionStatus) || "PENDING",
  );
  const [notes, setNotes] = useState(initialNotes ?? "");
  const [actor, setActor] = useState("aml_analyst");
  const [savedBanner, setSavedBanner] = useState(false);
  const [seenUpdatedAt, setSeenUpdatedAt] = useState(updatedAt);

  useEffect(() => {
    setSeenUpdatedAt(updatedAt);
  }, [investigationId, updatedAt]);

  useEffect(() => {
    setDisposition(((initialDisposition as DispositionStatus) || "PENDING"));
    setNotes(initialNotes ?? "");
  }, [investigationId, initialDisposition, initialNotes]);

  const mutation = useMutation({
    mutationFn: () =>
      updateDisposition(investigationId, {
        disposition,
        notes,
        actor: actor.trim() || "analyst",
        expected_updated_at: seenUpdatedAt,
      }),
    onSuccess: (saved) => {
      setSeenUpdatedAt(saved.updated_at);
      setSavedBanner(true);
      void queryClient.invalidateQueries({ queryKey: ["case"] });
      void queryClient.invalidateQueries({ queryKey: ["investigations"] });
      void queryClient.invalidateQueries({ queryKey: ["investigation-trace-detail"] });
      void queryClient.invalidateQueries({ queryKey: ["reports"] });
      void queryClient.invalidateQueries({ queryKey: ["sar-report"] });
      setTimeout(() => setSavedBanner(false), 3000);
    },
  });

  return (
    <div className="panel-card" data-testid="disposition-panel">
      <div className="panel-header">
        <div className="flex items-center gap-2">
          <ClipboardCheck className="h-4 w-4 text-amber-400" />
          <h3 className="text-sm font-semibold text-white">Human-in-the-Loop Analyst Disposition</h3>
        </div>
        <DispositionBadge disposition={disposition} />
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          mutation.mutate();
        }}
        className="p-4 space-y-3 text-xs"
      >
        {mutation.error && <ErrorAlert error={mutation.error} titleFallback="Disposition Update Failed" />}

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <span className="block text-slate-400 font-medium">Analyst Decision</span>
            <select
              value={disposition}
              onChange={(e) => setDisposition(e.target.value as DispositionStatus)}
              className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
            >
              {DISPOSITIONS.map((d) => (
                <option key={d} value={d} className="bg-navy-900">
                  {d}
                </option>
              ))}
            </select>
          </label>

          <label className="space-y-1">
            <span className="block text-slate-400 font-medium">Analyst Actor ID</span>
            <input
              type="text"
              value={actor}
              onChange={(e) => setActor(e.target.value)}
              required
              className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
            />
          </label>
        </div>

        <label className="block space-y-1">
          <span className="block text-slate-400 font-medium">Investigative Sign-Off Notes (included in SAR Section 11)</span>
          <textarea
            rows={3}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Document corroboration evidence, counterparty checks, or false-positive rationale..."
            className="w-full rounded-lg border border-slate-700 bg-navy-950 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
          />
        </label>

        <div className="flex items-center justify-between gap-3">
          <button
            type="submit"
            disabled={mutation.isPending}
            className="rounded-lg bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-60"
          >
            {mutation.isPending ? "Saving Sign-Off..." : "Submit Analyst Disposition"}
          </button>

          {savedBanner && (
            <span className="inline-flex items-center gap-1 text-emerald-400 font-medium">
              <Check className="h-3.5 w-3.5" /> Audit log updated
            </span>
          )}
        </div>
      </form>
    </div>
  );
}
