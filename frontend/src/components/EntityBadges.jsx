import React from 'react';
import { Tag, Building, MapPin, User, Landmark, Book, FileText, Calendar, Hash } from 'lucide-react';

export default function EntityBadges({ entityExplanation }) {
  if (!entityExplanation) {
    return <p className="text-slate-400 text-xs italic">No entity data extracted.</p>;
  }

  const {
    statutes_invoked = [],
    sections_invoked = [],
    courts_mentioned = [],
    parties_involved = [],
    all_unique_entities_by_type = {},
  } = entityExplanation;

  const categoryConfigs = {
    STATUTE: { label: 'Statutes & Acts', icon: Book, color: 'bg-amber-500/15 text-amber-300 border-amber-500/30' },
    SECTION: { label: 'Sections & Articles', icon: Hash, color: 'bg-blue-500/15 text-blue-300 border-blue-500/30' },
    COURT: { label: 'Courts Mentioned', icon: Landmark, color: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30' },
    PERSON: { label: 'Persons / Advocates', icon: User, color: 'bg-purple-500/15 text-purple-300 border-purple-500/30' },
    ORGANIZATION: { label: 'Organizations & Authorities', icon: Building, color: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30' },
    LOCATION: { label: 'Locations', icon: MapPin, color: 'bg-rose-500/15 text-rose-300 border-rose-500/30' },
    DATE: { label: 'Dates Referenced', icon: Calendar, color: 'bg-teal-500/15 text-teal-300 border-teal-500/30' },
  };

  return (
    <div className="space-y-4">
      {/* 1. Deduplicated Statutory Provisions (Most Important) */}
      {(statutes_invoked.length > 0 || sections_invoked.length > 0) && (
        <div className="p-3.5 rounded-xl bg-[#091024] border border-legal-gold/25 space-y-3">
          <h4 className="text-xs font-mono uppercase tracking-wider text-amber-300 flex items-center gap-1.5">
            <Book className="w-3.5 h-3.5 text-legal-gold" />
            <span>Key Statutory Provisions Invoked (Deduplicated)</span>
          </h4>

          {/* Statutes */}
          {statutes_invoked.length > 0 && (
            <div>
              <span className="text-[11px] text-slate-400 block mb-1.5 font-sans">Statutes / Acts:</span>
              <div className="flex flex-wrap gap-2">
                {statutes_invoked.map((s, idx) => (
                  <span
                    key={idx}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-amber-500/15 text-amber-200 border border-amber-500/40"
                  >
                    <span>{s.statute}</span>
                    {s.mention_count > 1 && (
                      <span className="text-[10px] px-1.5 py-0.2 rounded bg-amber-400/20 text-amber-300 font-mono">
                        {s.mention_count}x
                      </span>
                    )}
                    {s.confidence && (
                      <span className="text-[10px] text-slate-400 font-mono">
                        ({(s.confidence * 100).toFixed(0)}%)
                      </span>
                    )}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Sections */}
          {sections_invoked.length > 0 && (
            <div>
              <span className="text-[11px] text-slate-400 block mb-1.5 font-sans">Sections / Articles:</span>
              <div className="flex flex-wrap gap-2">
                {sections_invoked.map((sec, idx) => (
                  <span
                    key={idx}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-blue-500/15 text-blue-200 border border-blue-500/40"
                  >
                    <span className="font-semibold">{sec.section}</span>
                    {sec.parent_statute && (
                      <span className="text-[10px] text-blue-300/80">of {sec.parent_statute}</span>
                    )}
                    {sec.mention_count > 1 && (
                      <span className="text-[10px] px-1.5 py-0.2 rounded bg-blue-400/20 text-blue-300 font-mono">
                        {sec.mention_count}x
                      </span>
                    )}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* 2. All Extracted Entities Grouped by Category */}
      <div className="space-y-3">
        <h4 className="text-xs font-mono uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
          <Tag className="w-3.5 h-3.5 text-legal-gold" />
          <span>Extracted Entities by InLegalBERT LegalNER (8 Classes)</span>
        </h4>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {Object.entries(all_unique_entities_by_type).map(([category, items]) => {
            if (!items || items.length === 0) return null;
            const config = categoryConfigs[category] || {
              label: category,
              icon: Tag,
              color: 'bg-slate-700/30 text-slate-300 border-slate-600',
            };
            const Icon = config.icon;

            return (
              <div
                key={category}
                className="p-3 rounded-lg bg-[#080E1E] border border-legal-border/70 space-y-1.5"
              >
                <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-300">
                  <Icon className="w-3.5 h-3.5 text-legal-gold" />
                  <span>{config.label}</span>
                  <span className="text-[10px] text-slate-500 font-mono">({items.length})</span>
                </div>
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {items.slice(0, 8).map((itemText, i) => (
                    <span
                      key={i}
                      className={`inline-block px-2 py-0.5 rounded text-[11px] font-sans border ${config.color}`}
                    >
                      {itemText}
                    </span>
                  ))}
                  {items.length > 8 && (
                    <span className="text-[10px] text-slate-500 px-1 py-0.5 font-mono">
                      +{items.length - 8} more
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

