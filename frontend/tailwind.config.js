/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#FAFAF9",
        surface: "#FFFFFF",
        hairline: "#E4E4E7",
        ink: "#18181B",
        teal: {
          clinical: "#0F766E",
          subtle: "#F0FDFA",
          border: "#99F6E4",
        },
        amber: {
          clinical: "#B45309",
          subtle: "#FFFBEB",
        },
        crimson: {
          clinical: "#BE123C",
          subtle: "#FFF1F2",
        },
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', "system-ui", "sans-serif"],
        serif: ['"Newsreader"', "Georgia", "serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};
