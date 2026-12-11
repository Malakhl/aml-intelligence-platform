import React from "react";
import { AlertTriangle, Loader2, Inbox } from "lucide-react";
import { ApiProblemError } from "../../api/client";

export function ErrorAlert({
  error,
  titleFallback = "Request Error",
  onRetry,
}: {
  error: unknown;
  titleFallback?: string;
  onRetry?: () => void;
}): React.ReactElement | null {
  if (!error) return null;

  const isProblem = error instanceof ApiProblemError;
  const problem = isProblem ? error.problem : null;
  const status = isProblem ? error.status : null;
  const requestId = isProblem ? error.requestId : null;
  const title = problem?.title ?? titleFallback;
  const detail =
    problem?.detail ??
    (error instanceof Error ? error.message : "An unexpected API error occurred.");

  return (
    <div
      role="alert"
      data-testid="rfc7807-error-alert"
      className="rounded-xl border border-rose-500/40 bg-rose-950/40 p-4 text-sm text-rose-100"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2 font-semibold text-rose-200">
              <span>{title}</span>
              {status !== null && (
                <span className="rounded bg-rose-900/70 px-1.5 py-0.5 font-mono text-xs text-rose-200">
                  HTTP {status}
                </span>
              )}
              {problem?.type && (
                <span className="font-mono text-xs font-normal text-rose-300/80">
                  RFC 7807
                </span>
              )}
            </div>
            <p className="text-rose-100/90 leading-relaxed">{detail}</p>
            {requestId && (
              <p className="font-mono text-xs text-rose-300/80">
                X-Request-ID: <span data-testid="error-request-id">{requestId}</span>
              </p>
            )}
          </div>
        </div>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="shrink-0 rounded-lg border border-rose-400/40 bg-rose-900/50 px-3 py-1 text-xs font-medium text-rose-100 hover:bg-rose-800/60"
          >
            Retry
          </button>
        )}
      </div>
    </div>
  );
}

export function LoadingState({ label = "Loading operational telemetry..." }: { label?: string }): React.ReactElement {
  return (
    <div className="panel-card flex items-center justify-center gap-3 p-10 text-sm text-slate-400">
      <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
      <span>{label}</span>
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}): React.ReactElement {
  return (
    <div className="panel-card flex flex-col items-center justify-center gap-2 p-10 text-center">
      <Inbox className="h-8 w-8 text-slate-500" />
      <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
      <p className="max-w-md text-xs text-slate-400">{description}</p>
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}
