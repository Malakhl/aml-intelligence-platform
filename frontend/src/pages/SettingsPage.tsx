import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { fetchHealth } from "../api/client";
import { PageHeader } from "../components/common/Ui";
import { useAmlContext } from "../context/AmlContext";

export function SettingsPage(): React.ReactElement {
  const { analystName, setAnalystName, apiKey, setApiKey, researchOverlayEnabled, setResearchOverlayEnabled } =
    useAmlContext();
  const [name, setName] = useState(analystName);
  const [key, setKey] = useState(apiKey);
  const [saved, setSaved] = useState(false);
  const healthQuery = useQuery({ queryKey: ["health"], queryFn: ({ signal }) => fetchHealth(signal) });

  return (
    <div className="max-w-3xl space-y-5">
      <PageHeader title="Settings" />

      <form
        className="panel-card space-y-4 p-5"
        onSubmit={(e) => {
          e.preventDefault();
          setAnalystName(name);
          setApiKey(key);
          setSaved(true);
        }}
      >
        <label className="block space-y-1.5 text-sm font-medium text-slate-800">
          <span>Display name</span>
          <input
            className="field"
            value={name}
            onChange={(e) => {
              setName(e.target.value);
              setSaved(false);
            }}
          />
          <span className="block text-xs font-normal text-slate-600">
            Shown in this browser only. The platform has no user accounts.
          </span>
        </label>
        <label className="block space-y-1.5 text-sm font-medium text-slate-800">
          <span>Platform API key</span>
          <input
            type="password"
            autoComplete="off"
            className="field"
            value={key}
            onChange={(e) => {
              setKey(e.target.value);
              setSaved(false);
            }}
          />
          <span className="block text-xs font-normal text-slate-600">
            Needed only if the backend asks for one. It is forgotten when the page is reloaded.
          </span>
        </label>
        <div className="flex items-center gap-3">
          <button type="submit" className="btn-primary">
            Save
          </button>
          {saved && (
            <span role="status" className="text-sm font-medium text-emerald-700">
              Saved
            </span>
          )}
        </div>
      </form>

      <section className="panel-card space-y-4 p-5 text-sm">
        <label className="flex items-start gap-3">
          <input
            type="checkbox"
            className="mt-0.5 h-4 w-4 accent-blue-600"
            checked={researchOverlayEnabled}
            onChange={(e) => setResearchOverlayEnabled(e.target.checked)}
          />
          <span>
            <span className="block font-medium text-slate-900">Show the dataset label on a transaction</span>
            <span className="text-slate-600">
              For research only. The agents and the model never see this label during an investigation.
            </span>
          </span>
        </label>
        <dl className="border-t border-slate-100 pt-4">
          <div className="flex justify-between gap-4">
            <dt className="text-slate-600">AI provider set on the server</dt>
            <dd className="font-medium text-slate-900">{healthQuery.data?.llm_provider ?? "not available"}</dd>
          </div>
        </dl>
      </section>
    </div>
  );
}
