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

const DECISION_NAMES: Record<DispositionStatus, string> = {
  PENDING: "Waiting",
  CONFIRMED_SUSPICIOUS: "Suspicious",
  ESCALATED: "Escalated",
  FALSE_POSITIVE: "False alarm",
};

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
          <ClipboardCheck className="h-4 w-4 text-amber-600" />
          <h3 className="text-sm font-semibold text-slate-900">Analyst Decision</h3>
        </div>
        <DispositionBadge disposition={disposition} />
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          mutation.mutate();
        }}
        className="p-5 space-y-4 text-sm"
      >
        {mutation.error && <ErrorAlert error={mutation.error} titleFallback="The decision could not be saved" />}

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <span className="block text-slate-600 font-medium">Decision</span>
            <select
              value={disposition}
              onChange={(e) => setDisposition(e.target.value as DispositionStatus)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none"
            >
              {DISPOSITIONS.map((d) => (
                <option key={d} value={d} className="bg-white">
                  {DECISION_NAMES[d]}
                </option>
              ))}
            </select>
          </label>

          <label className="space-y-1">
            <span className="block text-slate-600 font-medium">Analyst name</span>
            <input
              type="text"
              value={actor}
              onChange={(e) => setActor(e.target.value)}
              required
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none"
            />
          </label>
        </div>

        <label className="block space-y-1">
          <span className="block text-slate-600 font-medium">Notes (added to the report)</span>
          <textarea
            rows={3}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Explain the decision: what was checked, and why."
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none"
          />
        </label>

        <div className="flex items-center justify-between gap-3">
          <button
            type="submit"
            disabled={mutation.isPending}
            className="rounded-lg bg-brand-700 px-4 py-2 text-sm font-semibold text-white hover:bg-brand-800 disabled:opacity-60"
          >
            {mutation.isPending ? "Saving..." : "Save Decision"}
          </button>

          {savedBanner && (
            <span className="inline-flex items-center gap-1 text-emerald-600 font-medium">
              <Check className="h-3.5 w-3.5" /> Decision saved
            </span>
          )}
        </div>
      </form>
    </div>
  );
}
