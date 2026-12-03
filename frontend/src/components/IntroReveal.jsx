import React, { useEffect, useRef, useState } from "react";
import gsap from "gsap";
import { ArrowRight } from "lucide-react";

export default function IntroReveal({ onComplete }) {
  const containerRef = useRef(null);
  const pathRef = useRef(null);
  const titleRef = useRef(null);
  const subRef = useRef(null);
  const [dismissed, setDismissed] = useState(false);

  const finish = () => {
    if (dismissed) return;
    setDismissed(true);
    sessionStorage.setItem("lawlingo_intro_seen", "1");
    if (onComplete) onComplete();
  };

  useEffect(() => {
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (reduced || sessionStorage.getItem("lawlingo_intro_seen") === "1") {
      finish();
      return;
    }

    const onKey = (e) => {
      if (e.key === "Escape") finish();
    };
    window.addEventListener("keydown", onKey);

    const ctx = gsap.context(() => {
      const tl = gsap.timeline({ onComplete: finish });
      if (pathRef.current) {
        const len = pathRef.current.getTotalLength?.() || 220;
        gsap.set(pathRef.current, { strokeDasharray: len, strokeDashoffset: len });
        tl.to(pathRef.current, { strokeDashoffset: 0, duration: 0.75, ease: "power2.out" });
      }
      tl.fromTo(
        titleRef.current,
        { opacity: 0, y: 18 },
        { opacity: 1, y: 0, duration: 0.45, ease: "power3.out" },
        "-=0.3"
      )
        .fromTo(
          subRef.current,
          { opacity: 0, y: 10 },
          { opacity: 1, y: 0, duration: 0.35, ease: "power2.out" },
          "-=0.2"
        )
        .to(containerRef.current, { opacity: 0, duration: 0.45, delay: 0.35, ease: "power2.inOut" });
    }, containerRef);

    return () => {
      window.removeEventListener("keydown", onKey);
      ctx.revert();
    };
  }, []);

  if (dismissed) return null;

  return (
    <div
      ref={containerRef}
      role="dialog"
      aria-label="LawLingo Opening"
      className="fixed inset-0 z-50 bg-obsidian text-ivory-100 flex flex-col items-center justify-center p-6 select-none overflow-hidden"
    >
      {/* Subtle Gold Dust Particles */}
      <div className="absolute inset-0 pointer-events-none opacity-35">
        <svg className="w-full h-full" viewBox="0 0 800 600" fill="none">
          {[
            [120, 140], [260, 90], [410, 120], [580, 160], [690, 100],
            [180, 420], [340, 480], [520, 430], [640, 390], [90, 310],
          ].map(([cx, cy], idx) => (
            <circle key={idx} cx={cx} cy={cy} r={idx % 2 === 0 ? 1.8 : 1.1} fill="#C9B58A" />
          ))}
        </svg>
      </div>

      <div className="relative z-10 flex flex-col items-center text-center space-y-5">
        <svg viewBox="0 0 120 120" className="w-24 h-24" fill="none">
          <circle cx="60" cy="60" r="54" stroke="#C9B58A" strokeOpacity="0.3" strokeWidth="1" />
          <path
            ref={pathRef}
            d="M60 22V82M34 38C44 38 52 33 60 30C68 33 76 38 86 38M34 38L24 62H44L34 38ZM86 38L76 62H96L86 38ZM28 84C38 78 50 79 60 85C70 79 82 78 92 84"
            stroke="#C9B58A"
            strokeWidth="2.4"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>

        <div ref={titleRef} className="font-serif text-4xl sm:text-5xl font-semibold tracking-tight text-ivory-50">
          LawLingo
        </div>
        <div ref={subRef} className="font-mono text-xs uppercase tracking-[0.28em] text-gold">
          Grounded Legal Intelligence
        </div>

        <button
          type="button"
          onClick={finish}
          data-testid="skip-intro"
          className="mt-4 inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full border border-gold/40 text-xs text-gold hover:bg-gold hover:text-obsidian transition-colors"
        >
          <span>Skip Intro</span>
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  );
}
