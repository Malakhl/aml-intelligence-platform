import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/layout/AppShell";
import { AmlProvider } from "./context/AmlContext";
import { AgentExecutionPage } from "./pages/AgentExecutionPage";
import { AlertsPage } from "./pages/AlertsPage";
import { AuditLogsPage } from "./pages/AuditLogsPage";
import { CaseWorkbenchPage } from "./pages/CaseWorkbenchPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { GraphPage } from "./pages/GraphPage";
import { InvestigationsPage } from "./pages/InvestigationsPage";
import { ModelsPage } from "./pages/ModelsPage";
import { MonitoringPage } from "./pages/MonitoringPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PatternsPage } from "./pages/PatternsPage";
import { ReportsPage } from "./pages/ReportsPage";
import { SettingsPage } from "./pages/SettingsPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 15_000,
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

export function AppRoutes(): React.ReactElement {
  return (
    <AppShell>
      <Routes>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/alerts" element={<AlertsPage />} />
        <Route path="/datasets" element={<DatasetsPage />} />
        <Route path="/graph" element={<GraphPage />} />
        <Route path="/explorer" element={<Navigate to="/graph" replace />} />
        <Route path="/agents" element={<AgentExecutionPage />} />
        <Route path="/monitoring" element={<MonitoringPage />} />
        <Route path="/audit-logs" element={<AuditLogsPage />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="/cases/:dataset/:recordId" element={<CaseWorkbenchPage />} />
        <Route path="/patterns" element={<PatternsPage />} />
        <Route path="/models" element={<ModelsPage />} />
        <Route path="/investigations" element={<InvestigationsPage />} />
        <Route path="/reports" element={<ReportsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </AppShell>
  );
}

export function App(): React.ReactElement {
  return (
    <QueryClientProvider client={queryClient}>
      <AmlProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </AmlProvider>
    </QueryClientProvider>
  );
}

export default App;
