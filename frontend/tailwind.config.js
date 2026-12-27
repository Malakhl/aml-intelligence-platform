/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        // Dark navy of the sidebar and the main buttons; bright blue for active items and charts.
        brand: {
          50: "#eef5ff",
          100: "#dbe9ff",
          500: "#2f7bf6",
          600: "#1f62d6",
          700: "#0f2f66",
          800: "#0b244f",
          900: "#0b1c38",
          950: "#081529",
        },
      },
      boxShadow: {
        card: "0 1px 2px rgba(15, 47, 102, 0.05), 0 6px 20px rgba(15, 47, 102, 0.06)",
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "Consolas", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};
