import React, { useState } from "react";
import { Download, FileCode2, FileJson, FileText, Loader2 } from "lucide-react";
import { downloadSarExport } from "../../api/client";
import { ErrorAlert } from "../common/ErrorAlert";

export function SarExportButtons({
  investigationId,
  compact = false,
}: {
  investigationId: string;
  compact?: boolean;
}): React.ReactElement {
  const [downloadingFmt, setDownloadingFmt] = useState<"json" | "html" | "pdf" | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [lastSaved, setLastSaved] = useState<string | null>(null);

  const handleDownload = async (format: "json" | "html" | "pdf"): Promise<void> => {
    setError(null);
    setLastSaved(null);
    setDownloadingFmt(format);
    try {
      const res = await downloadSarExport(investigationId, format);
      setLastSaved(`${res.filename} (${res.bytes.toLocaleString()} B)`);
    } catch (err) {
      setError(err);
    } finally {
      setDownloadingFmt(null);
    }
  };

  const buttons: Array<{ fmt: "json" | "html" | "pdf"; label: string; icon: React.ComponentType<{ className?: string }> }> = [
    { fmt: "json", label: "JSON", icon: FileJson },
    { fmt: "html", label: "HTML", icon: FileCode2 },
    { fmt: "pdf", label: "PDF", icon: FileText },
  ];

  return (
    <div className="space-y-2" data-testid="sar-export-buttons">
      <div className="flex flex-wrap items-center gap-2">
        {buttons.map(({ fmt, label, icon: Icon }) => {
          const busy = downloadingFmt === fmt;
          return (
            <button
              key={fmt}
              type="button"
              disabled={downloadingFmt !== null}
              onClick={() => void handleDownload(fmt)}
              className={`inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-navy-950 font-medium text-slate-200 hover:border-sky-500/60 hover:text-sky-200 disabled:opacity-50 ${
                compact ? "px-2.5 py-1 text-xs" : "px-3 py-1.5 text-xs"
              }`}
            >
              {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-400" /> : <Icon className="h-3.5 w-3.5 text-sky-400" />}
              <span>{compact ? label : `Export ${label}`}</span>
              {!compact && <Download className="h-3 w-3 opacity-70" />}
            </button>
          );
        })}
        {lastSaved && <span className="font-mono text-[11px] text-emerald-400">Saved {lastSaved}</span>}
      </div>
      {Boolean(error) && <ErrorAlert error={error} titleFallback="SAR Export Error" />}
    </div>
  );
}
