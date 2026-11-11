import React, { useState } from 'react';
import { Scale, BookOpen, Cpu, Search, HelpCircle, ShieldCheck, Menu, X, Activity } from 'lucide-react';

export default function Navbar({ activeSection, setActiveSection, healthData }) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const navItems = [
    { id: 'search', label: 'Legal Search', icon: Search },
    { id: 'about', label: 'About LawLingo', icon: BookOpen },
    { id: 'how-it-works', label: 'How It Works', icon: HelpCircle },
    { id: 'technology', label: 'Technology', icon: Cpu },
  ];

  const handleNavClick = (id) => {
    setActiveSection(id);
    setMobileMenuOpen(false);
    const elem = document.getElementById(id);
    if (elem) {
      elem.scrollIntoView({ behavior: 'smooth' });
    }
  };

  const isHealthy = healthData?.status === 'healthy';

  return (
    <nav className="fixed top-0 left-0 right-0 z-50 bg-[#070D1E]/85 backdrop-blur-md border-b border-legal-border/70">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-18">
          {/* Logo */}
          <button
            onClick={() => handleNavClick('hero')}
            className="flex items-center gap-3 group text-left focus:outline-none"
          >
            <div className="w-10 h-10 rounded-lg bg-gradient-to-br from-legal-card to-legal-navy border border-legal-gold/40 flex items-center justify-center shadow-gold-glow group-hover:border-legal-gold transition-all">
              <Scale className="w-5 h-5 text-legal-gold" />
            </div>
            <div>
              <span className="font-serif text-2xl font-bold tracking-wider gold-gradient-text block leading-none">
                LawLingo
              </span>
              <span className="text-[10px] tracking-widest text-slate-400 font-sans uppercase">
                Legal Intelligence Framework
              </span>
            </div>
          </button>

          {/* Desktop Nav Links */}
          <div className="hidden md:flex items-center space-x-1 lg:space-x-2">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeSection === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => handleNavClick(item.id)}
                  className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-sm font-medium transition-all ${
                    isActive
                      ? 'text-legal-gold bg-legal-navy/80 border border-legal-gold/30 shadow-sm'
                      : 'text-slate-300 hover:text-white hover:bg-slate-800/50'
                  }`}
                >
                  <Icon className={`w-4 h-4 ${isActive ? 'text-legal-gold' : 'text-slate-400'}`} />
                  {item.label}
                </button>
              );
            })}
          </div>

          {/* System Status Pill */}
          <div className="hidden lg:flex items-center gap-2 px-3 py-1.5 rounded-full bg-legal-card/90 border border-legal-border text-xs">
            <span className="relative flex h-2 w-2">
              <span
                className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${
                  isHealthy ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
              />
              <span
                className={`relative inline-flex rounded-full h-2 w-2 ${
                  isHealthy ? 'bg-emerald-500' : 'bg-amber-500'
                }`}
              />
            </span>
            <span className="text-slate-300 font-mono text-[11px]">
              {healthData?.corpus
                ? `${healthData.corpus.judgment_count.toLocaleString()} Judgments (2023–2025)`
                : 'Corpus Online'}
            </span>
          </div>

          {/* Mobile Menu Button */}
          <div className="md:hidden">
            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="p-2 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 focus:outline-none"
            >
              {mobileMenuOpen ? <X className="w-6 h-6" /> : <Menu className="w-6 h-6" />}
            </button>
          </div>
        </div>
      </div>

      {/* Mobile Menu Dropdown */}
      {mobileMenuOpen && (
        <div className="md:hidden bg-legal-card/95 border-b border-legal-border px-4 pt-2 pb-4 space-y-1 backdrop-blur-xl">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                onClick={() => handleNavClick(item.id)}
                className="w-full flex items-center gap-3 px-3 py-2.5 rounded-md text-base font-medium text-slate-200 hover:text-legal-gold hover:bg-slate-800/70 text-left"
              >
                <Icon className="w-5 h-5 text-legal-gold" />
                {item.label}
              </button>
            );
          })}
        </div>
      )}
    </nav>
  );
}

