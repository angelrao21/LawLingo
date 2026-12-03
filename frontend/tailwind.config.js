/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          50: "#F0F4F8",
          100: "#D9E2EC",
          200: "#BCCCDC",
          500: "#486581",
          600: "#334E68",
          700: "#243B53",
          800: "#102A43",
          900: "#0B192C",
          950: "#06101E",
        },
        ivory: {
          50: "#FDFBF7",
          100: "#FAF6EE",
          200: "#F3ECE0",
          300: "#E8DEC9",
        },
        brass: {
          50: "#FBF7EA",
          100: "#F4E8C1",
          200: "#E8CE85",
          400: "#D4AF37",
          500: "#C59B27",
          600: "#A67C1B",
          700: "#855F13",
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
