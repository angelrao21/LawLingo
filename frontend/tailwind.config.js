/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        legal: {
          navy: '#0B132B',
          dark: '#070D1E',
          card: '#111C3A',
          border: '#1E2D56',
          gold: '#D4AF37',
          goldLight: '#F5DE88',
          goldDark: '#9E7E1D',
          charcoal: '#121824',
          ivory: '#F8F9FA',
          parchment: '#F5E6CA',
          crimson: '#881337',
        },
      },
      fontFamily: {
        serif: ['Cinzel', 'Playfair Display', 'Georgia', 'serif'],
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      boxShadow: {
        'gold-glow': '0 0 20px -3px rgba(212, 175, 55, 0.35)',
        'blue-glow': '0 0 25px -5px rgba(59, 130, 246, 0.3)',
      },
      backgroundImage: {
        'court-pattern': "radial-gradient(ellipse at top, #1C2B54 0%, #0B132B 65%, #050A18 100%)",
        'card-gradient': "linear-gradient(135deg, rgba(28, 43, 84, 0.6) 0%, rgba(11, 19, 43, 0.8) 100%)",
        'gold-gradient': "linear-gradient(135deg, #F5DE88 0%, #D4AF37 50%, #9E7E1D 100%)",
      },
    },
  },
  plugins: [],
}

