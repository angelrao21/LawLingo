import React, { useEffect, useState } from "react";
import { MotionConfig } from "framer-motion";
import TopNav from "./components/TopNav";
import { PageTransition } from "./components/MotionPrimitives";
import HomePage from "./pages/HomePage";
import AIWorkspacePage from "./pages/AIWorkspacePage";
import BehindAIPage from "./pages/BehindAIPage";
import { api } from "./api/client";

export default function App() {
  const [activeSection, setActiveSection] = useState("home"); // home | workspace | behind
  const [health, setHealth] = useState(null);
  const [launchQuery, setLaunchQuery] = useState(null);
  const [launchCaseId, setLaunchCaseId] = useState(null);

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => {});
  }, []);

  const handleLaunchQuery = (q) => {
    setLaunchQuery(q);
    setActiveSection("workspace");
  };

  const handleOpenCaseInWorkspace = (docKey) => {
    setLaunchCaseId(docKey);
    setActiveSection("workspace");
  };

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen bg-ivory-100 text-obsidian flex flex-col overflow-x-hidden">
        <TopNav
          activeSection={activeSection}
          onSelectSection={setActiveSection}
          health={health}
        />

        <main className="flex-1">
          <PageTransition pageKey={activeSection}>
            {activeSection === "home" && (
              <HomePage
                onNavigate={setActiveSection}
                onLaunchQuery={handleLaunchQuery}
                onOpenCaseInWorkspace={handleOpenCaseInWorkspace}
              />
            )}
            {activeSection === "workspace" && (
              <AIWorkspacePage
                initialQuery={launchQuery}
                initialCaseId={launchCaseId}
                onConsumedInitial={() => {
                  setLaunchQuery(null);
                  setLaunchCaseId(null);
                }}
              />
            )}
            {activeSection === "behind" && <BehindAIPage />}
          </PageTransition>
        </main>
      </div>
    </MotionConfig>
  );
}
