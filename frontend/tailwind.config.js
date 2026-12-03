/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        obsidian: "#111510",
        forest: "#20251E",
        gold: {
          DEFAULT: "#C9B58A",
          light: "#DFCFA8",
          dark: "#9E875B",
        },
        ivory: {
          50: "#F7F4EC",
          100: "#F2EDE1",
          200: "#E8E1D1",
          300: "#D5CCB8",
        },
        muted: "#B4B8AE",
        navy: {
          50: "#F0F4F8",
          100: "#D9E2EC",
          200: "#BCCCDC",
          500: "#486581",
          600: "#334E68",
          700: "#243B53",
          800: "#102A43",
          900: "#111510",
          950: "#0A0D09",
        },
        brass: {
          50: "#FBF7EA",
          100: "#F4E8C1",
          200: "#E8CE85",
          400: "#C9B58A",
          500: "#C9B58A",
          600: "#9E875B",
          700: "#78633C",
        },
        teal: {
          50: "#F0FDFA",
          100: "#CCFBF1",
          500: "#14B8A6",
          600: "#0D9488",
          700: "#0F766E",
          800: "#115E59",
        },
      },
      fontFamily: {
        serif: ["Playfair Display", "Georgia", "Times New Roman", "serif"],
        sans: ["Inter", "Noto Sans Devanagari", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};
