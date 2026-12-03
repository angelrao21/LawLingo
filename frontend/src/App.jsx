import React, { useEffect, useState } from "react";
import { MotionConfig } from "framer-motion";
import Sidebar from "./components/Sidebar";
import TopBar from "./components/TopBar";
import { PageTransition } from "./components/MotionPrimitives";
import OverviewPage from "./pages/OverviewPage";
import PrecedentSearchPage from "./pages/PrecedentSearchPage";
import DocumentIntelligencePage from "./pages/DocumentIntelligencePage";
import NLPLaboratoryPage from "./pages/NLPLaboratoryPage";
import ModelTrainingPage from "./pages/ModelTrainingPage";
import ResearchEvaluationPage from "./pages/ResearchEvaluationPage";
import CitationNetworkPage from "./pages/CitationNetworkPage";
import CaseExplorerPage from "./pages/CaseExplorerPage";
import { api } from "./api/client";

export default function App() {
  const [activePage, setActivePage] = useState("overview");
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState(null);
  const [selectedCaseId, setSelectedCaseId] = useState(null);

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => {});
  }, []);

  const openCaseInExplorer = (caseId) => {
    setSelectedCaseId(caseId);
    setActivePage("cases");
  };

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen bg-ivory-50 text-navy-900 flex">
        <Sidebar
          activePage={activePage}
          onSelectPage={setActivePage}
          collapsed={collapsed}
          onToggleCollapse={() => setCollapsed((c) => !c)}
          mobileOpen={mobileOpen}
          onCloseMobile={() => setMobileOpen(false)}
        />

        <div
          className={`flex-1 flex flex-col min-w-0 transition-all duration-200 pl-0 ${
            collapsed ? "md:pl-16" : "md:pl-64"
          }`}
        >
          <TopBar
            activePage={activePage}
            health={health}
            onOpenMobile={() => setMobileOpen(true)}
          />

          <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
            <PageTransition pageKey={activePage}>
              {activePage === "overview" && <OverviewPage onNavigate={setActivePage} />}
              {activePage === "search" && <PrecedentSearchPage onOpenCase={openCaseInExplorer} />}
              {activePage === "intelligence" && <DocumentIntelligencePage />}
              {activePage === "lab" && <NLPLaboratoryPage />}
              {activePage === "training" && <ModelTrainingPage />}
              {activePage === "evaluation" && <ResearchEvaluationPage />}
              {activePage === "citations" && <CitationNetworkPage onOpenCase={openCaseInExplorer} />}
              {activePage === "cases" && <CaseExplorerPage initialCaseId={selectedCaseId} />}
            </PageTransition>
          </main>
        </div>
      </div>
    </MotionConfig>
  );
}
