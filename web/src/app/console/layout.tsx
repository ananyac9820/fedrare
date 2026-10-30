import type { Metadata } from "next";
import localFont from "next/font/local";

/* The console has its own typeface set, deliberately unrelated to the research site's
   Inter/Fraunces: Bricolage Grotesque for anything large, Instrument Sans for reading,
   Spline Sans Mono for figures. Self-hosted, so nothing is fetched at runtime. */
const bricolage = localFont({
  src: "../../../node_modules/@fontsource-variable/bricolage-grotesque/files/bricolage-grotesque-latin-wght-normal.woff2",
  variable: "--console-display",
  weight: "200 800",
  display: "swap",
});
const instrument = localFont({
  src: "../../../node_modules/@fontsource-variable/instrument-sans/files/instrument-sans-latin-wght-normal.woff2",
  variable: "--console-sans",
  weight: "400 700",
  display: "swap",
});
const spline = localFont({
  src: "../../../node_modules/@fontsource-variable/spline-sans-mono/files/spline-sans-mono-latin-wght-normal.woff2",
  variable: "--console-mono",
  weight: "300 700",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Console",
  description: "The live federated system: hospitals contribute, the model learns, clinics diagnose.",
};

/** The console opts out of the research site's chrome and runs its own type system. */
export default function ConsoleLayout({ children }: { children: React.ReactNode }) {
  return (
    <div
      className={`${bricolage.variable} ${instrument.variable} ${spline.variable} min-h-dvh bg-[#faf7f1]`}
      style={{ fontFamily: "var(--console-sans), ui-sans-serif, system-ui, sans-serif" }}
    >
      {children}
    </div>
  );
}
