import React, { createContext, useContext, useMemo, useState } from "react";
import { getRuntimeApiKey, setRuntimeApiKey } from "../api/client";
import type { DatasetId, GraphOntology } from "../types/aml";

interface AmlContextValue {
  datasetId: DatasetId;
  setDatasetId: (dataset: DatasetId) => void;
  graphOntology: GraphOntology;
  researchOverlayEnabled: boolean;
  setResearchOverlayEnabled: (enabled: boolean) => void;
  apiKey: string;
  setApiKey: (key: string) => void;
}

const AmlContext = createContext<AmlContextValue | undefined>(undefined);

export function getOntologyForDataset(datasetId: DatasetId): GraphOntology {
  return datasetId === "paysim"
    ? "account_transfer_network"
    : "transaction_dependency_graph";
}

export function AmlProvider({
  children,
  initialDataset = "paysim",
}: {
  children: React.ReactNode;
  initialDataset?: DatasetId;
}): React.ReactElement {
  const [datasetId, setDatasetId] = useState<DatasetId>(initialDataset);
  const [researchOverlayEnabled, setResearchOverlayEnabled] = useState<boolean>(false);
  const [apiKey, setApiKeyState] = useState<string>(() => getRuntimeApiKey());

  const setApiKey = (nextKey: string): void => {
    setRuntimeApiKey(nextKey);
    setApiKeyState(nextKey.trim());
  };

  const value = useMemo<AmlContextValue>(
    () => ({
      datasetId,
      setDatasetId,
      graphOntology: getOntologyForDataset(datasetId),
      researchOverlayEnabled,
      setResearchOverlayEnabled,
      apiKey,
      setApiKey,
    }),
    [datasetId, researchOverlayEnabled, apiKey],
  );

  return <AmlContext.Provider value={value}>{children}</AmlContext.Provider>;
}

export function useAmlContext(): AmlContextValue {
  const ctx = useContext(AmlContext);
  if (!ctx) {
    throw new Error("useAmlContext must be used inside AmlProvider");
  }
  return ctx;
}
