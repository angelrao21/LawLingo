import React, { useEffect, useState } from "react";
import { MotionConfig } from "framer-motion";
import Lenis from "lenis";
import TopNav from "./components/TopNav";
import IntroReveal from "./components/IntroReveal";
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
  const [introDone, setIntroDone] = useState(
    () => typeof window !== "undefined" && sessionStorage.getItem("lawlingo_intro_seen") === "1"
  );

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => {});
  }, []);

  useEffect(() => {
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (reduced) return;

    const lenis = new Lenis({ duration: 1.05, smoothWheel: true });
    let rafId;
    function raf(time) {
      lenis.raf(time);
      rafId = requestAnimationFrame(raf);
    }
    rafId = requestAnimationFrame(raf);
    return () => {
      cancelAnimationFrame(rafId);
      lenis.destroy();
    };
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
        {!introDone && <IntroReveal onComplete={() => setIntroDone(true)} />}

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
