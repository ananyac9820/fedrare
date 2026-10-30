"use client";

import { motion, useReducedMotion } from "framer-motion";
import Image from "next/image";

/* Printed-page console: warm paper, hairline rules, photographic plates, no gradients
   and nothing dark except the photographs themselves. Chrome colours are declared here
   rather than in the global theme so the published research site is untouched.

   The colours that encode data (meters, the trust heatmap) are taken from a validated
   categorical/sequential palette and are kept separate from the brand chrome: blue for
   magnitude, orange only for "this is you", never both for the same quantity. */

export const C = {
  // surfaces
  bg: "#faf7f1",
  panel: "#ffffff",
  wash: "#f3efe6",
  line: "#e7e1d6",
  lineBright: "#cfc7b8",
  // ink
  text: "#16191c",
  muted: "#4b5257",
  faint: "#7e858a",
  // brand chrome
  accent: "#18407a",
  accentSoft: "#e7edf7",
  // data encoding
  data: "#2a78d6",
  dataSoft: "#cde2fb",
  dataDeep: "#1c5cab",
  you: "#eb6834",
  youDeep: "#b8471d",
  youSoft: "#fbe6db",
  // state
  good: "#1d7348",
  warn: "#8f5d00",
  bad: "#ae2330",
  // aliases kept so every tab keeps compiling against one vocabulary
  violet: "#1c5cab",
  cyan: "#0e7a54",
  amber: "#8f5d00",
  rose: "#ae2330",
  green: "#1d7348",
};

/** Sequential blue ramp, light to dark, for the trust heatmap. */
export const RAMP = ["#edf4fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"];

export function rampStep(t: number): { fill: string; ink: string } {
  const i = Math.min(RAMP.length - 1, Math.max(0, Math.round(t * (RAMP.length - 1))));
  return { fill: RAMP[i], ink: i >= 4 ? "#ffffff" : C.text };
}

export const DISPLAY = "var(--console-display), ui-sans-serif, system-ui, sans-serif";
export const MONO = "var(--console-mono), ui-monospace, monospace";

/* --------------------------------------------------------------- photography */

export type PhotoName =
  | "brain"
  | "dna"
  | "neurons"
  | "dermoscopy"
  | "dermatoscope"
  | "servers"
  | "culture"
  | "molecular";

/** Credits live beside the files in public/photos/CREDITS.json; this is the short form. */
export const PHOTO_CREDIT: Record<PhotoName, string> = {
  brain: "Human brain, sagittal section · Themium · CC0",
  dna: "DNA helix, space-filling model · Ude · public domain",
  neurons: "A Star of Neurons · M. Simões-Abade · CC BY-SA 4.0",
  dermoscopy: "Intradermal melanocytic naevus, dermoscopy · R. Pastor · CC BY 4.0",
  dermatoscope: "Contact dermatoscope · Marcobiomed · CC BY-SA 4.0",
  servers: "Server racks · NOIRLab/NSF/AURA/T. Slovinský · CC BY 4.0",
  culture: "Bacterial culture grown in a double-helix · S. S. Islam · CC BY-SA 4.0",
  molecular: "RecA and DNA · David S. Goodsell · CC BY-SA 4.0",
};

/**
 * A photographic plate. Real photographs, printed on the page the way a journal
 * prints a figure: hairline frame, caption underneath, credit in small type.
 */
export function Plate({
  name,
  alt,
  caption,
  ratio = "4 / 3",
  priority = false,
  className = "",
  rounded = "rounded-xl",
}: {
  name: PhotoName;
  alt: string;
  caption?: string;
  ratio?: string;
  priority?: boolean;
  className?: string;
  rounded?: string;
}) {
  const reduced = useReducedMotion() ?? false;
  return (
    <figure className={className}>
      <motion.div
        initial={reduced ? false : { opacity: 0, scale: 1.02 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
        className={`relative overflow-hidden border ${rounded}`}
        style={{ aspectRatio: ratio, borderColor: C.line, background: C.wash }}
      >
        <Image
          src={`/photos/${name}.webp`}
          alt={alt}
          fill
          priority={priority}
          sizes="(max-width: 768px) 100vw, 40vw"
          className="object-cover"
        />
      </motion.div>
      {caption && (
        <figcaption className="mt-3 text-[13px] leading-relaxed" style={{ color: C.muted }}>
          {caption}
          <span className="mt-1 block text-[11px]" style={{ color: C.faint, fontFamily: MONO }}>
            {PHOTO_CREDIT[name]}
          </span>
        </figcaption>
      )}
    </figure>
  );
}

/* ------------------------------------------------------------------- chrome */

/** Faint graph-paper ruling, the way the research site does it. No gradients. */
export function Paper() {
  return (
    <div
      aria-hidden
      className="pointer-events-none absolute inset-0"
      style={{
        backgroundImage:
          "linear-gradient(rgba(22,25,28,0.035) 1px, transparent 1px)," +
          "linear-gradient(90deg, rgba(22,25,28,0.035) 1px, transparent 1px)",
        backgroundSize: "36px 36px",
        maskImage: "linear-gradient(180deg, #000 0, #000 32rem, transparent 42rem)",
        WebkitMaskImage: "linear-gradient(180deg, #000 0, #000 32rem, transparent 42rem)",
      }}
    />
  );
}

export function Panel({
  children,
  className = "",
  glow = false,
}: {
  children: React.ReactNode;
  className?: string;
  glow?: boolean;
}) {
  return (
    <div
      className={`relative rounded-xl border ${className}`}
      style={{
        borderColor: glow ? C.lineBright : C.line,
        background: glow ? C.wash : C.panel,
        boxShadow: glow ? "none" : "0 1px 2px rgba(22,25,28,0.04), 0 14px 34px -28px rgba(22,25,28,0.5)",
      }}
    >
      {children}
    </div>
  );
}

/** Small capitalised label above a block. 13px, not the 10px it used to be. */
export function Eyebrow({ children, colour = C.faint }: { children: React.ReactNode; colour?: string }) {
  return (
    <p
      className="text-[12px] font-medium uppercase tracking-[0.14em]"
      style={{ color: colour, fontFamily: MONO }}
    >
      {children}
    </p>
  );
}

/** Headline for a tab: a rule, a title, and a line of explanation. */
export function SectionHead({
  eyebrow,
  title,
  body,
  aside,
}: {
  eyebrow: string;
  title: string;
  body?: string;
  aside?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-6 border-b pb-6" style={{ borderColor: C.line }}>
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
        className="max-w-2xl"
      >
        <Eyebrow colour={C.accent}>{eyebrow}</Eyebrow>
        <h2
          className="mt-3 text-[30px] leading-[1.1] tracking-[-0.02em] sm:text-[38px]"
          style={{ fontFamily: DISPLAY, fontWeight: 600, color: C.text }}
        >
          {title}
        </h2>
        {body && (
          <p className="mt-3 text-[16px] leading-[1.6]" style={{ color: C.muted }}>
            {body}
          </p>
        )}
      </motion.div>
      {aside}
    </div>
  );
}

export function Stat({
  label,
  value,
  sub,
  accent = C.text,
  delay = 0,
}: {
  label: string;
  value: string;
  sub?: string;
  accent?: string;
  delay?: number;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, delay, ease: [0.22, 1, 0.36, 1] }}
    >
      <Panel className="h-full p-6">
        <p className="text-[13px] leading-snug" style={{ color: C.muted }}>
          {label}
        </p>
        <p
          className="mt-3 text-[40px] leading-none tabular-nums"
          style={{ fontFamily: DISPLAY, fontWeight: 600, color: accent, letterSpacing: "-0.03em" }}
        >
          {value}
        </p>
        {sub && (
          <p className="mt-2.5 text-[13px] leading-relaxed" style={{ color: C.faint }}>
            {sub}
          </p>
        )}
      </Panel>
    </motion.div>
  );
}

/**
 * One magnitude, drawn as a bar. A single hue: the reference mark is ink, not a
 * second colour, so nothing here reads as two competing series.
 */
export function Meter({
  value,
  reference,
  colour = C.data,
  height = 10,
}: {
  value: number;
  reference?: number;
  colour?: string;
  height?: number;
}) {
  const reduced = useReducedMotion() ?? false;
  const w = Math.min(100, Math.max(0, value * 100));
  return (
    <div
      className="relative w-full overflow-hidden rounded-[4px]"
      style={{ height, background: C.wash, outline: `1px solid ${C.line}`, outlineOffset: -1 }}
    >
      <motion.div
        className="h-full rounded-r-[4px]"
        style={{ background: colour }}
        initial={{ width: reduced ? `${w}%` : 0 }}
        animate={{ width: `${w}%` }}
        transition={{ duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
      />
      {reference !== undefined && (
        <div
          className="absolute top-0 h-full"
          style={{
            left: `${Math.min(100, reference * 100)}%`,
            width: 2,
            background: C.text,
            transform: "translateX(-1px)",
          }}
          title={`equal share: ${(reference * 100).toFixed(1)}%`}
        />
      )}
    </div>
  );
}

export function Button({
  children,
  onClick,
  variant = "solid",
  disabled,
  type = "button",
  full,
}: {
  children: React.ReactNode;
  onClick?: () => void;
  variant?: "solid" | "ghost" | "danger";
  disabled?: boolean;
  type?: "button" | "submit";
  full?: boolean;
}) {
  const styles: Record<string, React.CSSProperties> = {
    solid: { background: C.accent, color: "#ffffff", border: `1px solid ${C.accent}` },
    ghost: { background: C.panel, color: C.text, border: `1px solid ${C.lineBright}` },
    danger: { background: C.panel, color: C.bad, border: `1px solid ${C.bad}55` },
  };
  return (
    <motion.button
      type={type}
      onClick={onClick}
      disabled={disabled}
      whileHover={disabled ? undefined : { y: -1 }}
      whileTap={disabled ? undefined : { y: 1 }}
      className={`inline-flex items-center justify-center gap-2 rounded-lg px-5 py-3 text-[15px] font-semibold transition disabled:opacity-40 ${full ? "w-full" : ""}`}
      style={styles[variant]}
    >
      {children}
    </motion.button>
  );
}

export function Spinner({ label }: { label?: string }) {
  const reduced = useReducedMotion() ?? false;
  return (
    <div className="flex items-center gap-3">
      <motion.span
        aria-hidden
        className="block h-4 w-4 rounded-full border-2 border-t-transparent"
        style={{ borderColor: `${C.accent} transparent ${C.accent} ${C.accent}` }}
        animate={reduced ? {} : { rotate: 360 }}
        transition={{ duration: 0.9, repeat: Infinity, ease: "linear" }}
      />
      {label && (
        <span className="text-[13px] uppercase tracking-[0.14em]" style={{ color: C.muted, fontFamily: MONO }}>
          {label}
        </span>
      )}
    </div>
  );
}

export function Empty({ title, body, photo }: { title: string; body: string; photo?: PhotoName }) {
  return (
    <Panel className="overflow-hidden">
      <div className={photo ? "grid items-center gap-0 sm:grid-cols-[minmax(0,1fr)_14rem]" : ""}>
        <div className="p-8">
          <p className="text-[20px] leading-tight" style={{ fontFamily: DISPLAY, fontWeight: 600, color: C.text }}>
            {title}
          </p>
          <p className="mt-2.5 max-w-md text-[15px] leading-[1.65]" style={{ color: C.muted }}>
            {body}
          </p>
        </div>
        {photo && (
          <div className="relative hidden h-full min-h-[11rem] border-l sm:block" style={{ borderColor: C.line }}>
            <Image src={`/photos/${photo}.webp`} alt="" fill sizes="14rem" className="object-cover" />
          </div>
        )}
      </div>
    </Panel>
  );
}
