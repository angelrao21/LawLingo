import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import Hero from './components/Hero';
import SearchBoxes from './components/SearchBoxes';
import SearchResults from './components/SearchResults';
import AboutSection from './components/AboutSection';
import HowItWorks from './components/HowItWorks';
import TechnologySection from './components/TechnologySection';
import Footer from './components/Footer';
import JudgmentModal from './components/JudgmentModal';

export default function App() {
  const [activeSection, setActiveSection] = useState('search');
  const [healthData, setHealthData] = useState(null);
  const [sampleQueries, setSampleQueries] = useState([]);
  const [isSearching, setIsSearching] = useState(false);
  const [searchError, setSearchError] = useState(null);
  const [searchResponse, setSearchResponse] = useState(null);
  const [selectedCaseId, setSelectedCaseId] = useState(null);

  // Fetch initial system health and sample queries on app load
  useEffect(() => {
    fetch('/api/health')
      .then((res) => res.json())
      .then((data) => setHealthData(data))
      .catch((err) => console.warn('Backend health check warning:', err));

    fetch('/api/sample-queries')
      .then((res) => res.json())
      .then((data) => setSampleQueries(data))
      .catch((err) => console.warn('Could not load sample queries:', err));
  }, []);

  // Hybrid Legal Search Execution
  const handleSearch = async ({ query, topK = 5 }) => {
    setIsSearching(true);
    setSearchError(null);

    try {
      const res = await fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k: topK, mode: 'document' }),
      });

      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || `Search failed with status ${res.status}`);
      }

      const data = await res.json();
      setSearchResponse(data);

      // Smooth scroll to results
      setTimeout(() => {
        const resultsElem = document.getElementById('search-results-section');
        if (resultsElem) {
          resultsElem.scrollIntoView({ behavior: 'smooth' });
        }
      }, 100);
    } catch (err) {
      console.error('Search request error:', err);
      setSearchError(err.message || 'An unexpected error occurred during search.');
    } finally {
      setIsSearching(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#070D1E] text-slate-100 flex flex-col selection:bg-amber-500/30 selection:text-white">
      {/* Persistent Navigation */}
      <Navbar
        activeSection={activeSection}
        setActiveSection={setActiveSection}
        healthData={healthData}
      />

      {/* Main Content Sections */}
      <main className="flex-1">
        {/* 1. Hero Section with Animated Scales & Two Search Option Cards */}
        <Hero
          onSelectSearchMode={(mode) => {
            setActiveSection('search');
          }}
        />

        {/* 2. Dual Search Boxes (Box 1: NLP Pipeline, Box 2: LLM Coming Soon) */}
        <SearchBoxes
          onSearch={handleSearch}
          isSearching={isSearching}
          searchError={searchError}
          sampleQueries={sampleQueries}
        />

        {/* 3. Search Results Section (Renders when search has completed) */}
        {searchResponse && (
          <SearchResults
            searchResponse={searchResponse}
            onViewFullText={(caseId) => setSelectedCaseId(caseId)}
          />
        )}

        {/* 4. About LawLingo Narrative */}
        <AboutSection />

        {/* 5. How It Works 6-Step Workflow */}
        <HowItWorks />

        {/* 6. Technology Deep-Dive Showcase */}
        <TechnologySection />
      </main>

      {/* Persistent Footer with Mandatory Disclaimer */}
      <Footer />

      {/* Full Judgment Text Modal Drawer */}
      {selectedCaseId && (
        <JudgmentModal
          caseId={selectedCaseId}
          onClose={() => setSelectedCaseId(null)}
        />
      )}
    </div>
  );
}

