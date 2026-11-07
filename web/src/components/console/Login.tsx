"use client";

import { motion } from "framer-motion";
import Image from "next/image";
import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ApiError, type Role, type User } from "@/lib/console-api";
import { Button, C, DISPLAY, Eyebrow, MONO, Panel, Plate, Paper, Spinner } from "./Shell";

const ROLES: { role: Role; blurb: string; colour: string }[] = [
  {
    role: "hospital",
    blurb: "Submit labelled cases, join a training round, and see what your data earned you.",
    colour: C.data,
  },
  { role: "clinic", blurb: "Send an image, get a diagnosis from the federated model.", colour: C.cyan },
  { role: "admin", blurb: "Every hospital, every round, the trust matrix, and the controls.", colour: C.you },
];

const QUICK: { username: string; label: string }[] = [
  { username: "hospital1", label: "Hospital 1" },
  { username: "hospital3", label: "Hospital 3" },
  { username: "hospital7", label: "India" },
  { username: "clinic", label: "Clinic" },
  { username: "admin", label: "Admin" },
];

const FIELD =
  "w-full rounded-lg border px-4 py-3 text-[16px] outline-none transition focus:border-[#18407a]";

export function Login({ onSignedIn }: { onSignedIn: (u: User) => void }) {
  const [counts, setCounts] = useState<{ n: number; classes: number } | null>(null);
  useEffect(() => {
    api
      .meta()
      .then((m) => setCounts({ n: m.n_hospitals, classes: m.classes.length }))
      .catch(() => setCounts(null));
  }, []);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(e?: React.FormEvent) {
    e?.preventDefault();
    if (!username || !password) {
      setError("Both fields are needed.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      onSignedIn(await api.login(username, password));
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : "Could not reach the server. Start it with: python server/app.py",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="relative min-h-dvh overflow-hidden" style={{ background: C.bg, color: C.text }}>
      <Paper />

      <div className="relative mx-auto max-w-6xl px-5 py-10 sm:px-8 sm:py-14">
        {/* masthead */}
        <div className="flex flex-wrap items-baseline justify-between gap-4 border-b pb-5" style={{ borderColor: C.lineBright }}>
          <Link href="/" className="text-[22px] tracking-[-0.03em]" style={{ fontFamily: DISPLAY, fontWeight: 700 }}>
            earn
            <span style={{ color: C.you }}>.</span>
            <span className="ml-3 text-[12px] uppercase tracking-[0.2em]" style={{ color: C.faint, fontFamily: MONO }}>
              federated console
            </span>
          </Link>
          <p className="text-[13px]" style={{ color: C.faint, fontFamily: MONO }}>
            {counts ? `${counts.n} hospitals · ${counts.classes} diagnoses` : "Fed-ISIC2019"}
          </p>
        </div>

        <div className="mt-12 grid gap-12 lg:grid-cols-[1.08fr_minmax(0,0.92fr)] lg:gap-16">
          {/* the pitch */}
          <div>
            <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, ease: [0.22, 1, 0.36, 1] }}>
              <Eyebrow colour={C.accent}>A system that is running right now</Eyebrow>
              <h1
                className="mt-5 text-balance text-[44px] leading-[0.98] tracking-[-0.035em] sm:text-[60px]"
                style={{ fontFamily: DISPLAY, fontWeight: 600 }}
              >
                Six hospitals.
                <br />
                One model.
                <br />
                <span style={{ color: C.accent }}>No shared images.</span>
              </h1>
              <p className="mt-7 max-w-lg text-[17px] leading-[1.65]" style={{ color: C.muted }}>
                Hospitals contribute what they have seen. The system weighs each one by what it can
                show, audits that claim against its own record, and never moves a patient image off
                the machine it was taken on.
              </p>
              <p className="mt-4 max-w-lg text-[15px] leading-[1.65]" style={{ color: C.faint }}>
                Six is the real hospital split of Fed-ISIC2019. A seventh has since joined —
                Indian clinical photography rather than dermoscopy — and it does not look like the
                others. What the system does about that is the most interesting thing on here.
              </p>
            </motion.div>

            <div className="mt-10 grid gap-px overflow-hidden rounded-xl border" style={{ borderColor: C.line, background: C.line }}>
              {ROLES.map(({ role, blurb, colour }, i) => (
                <motion.div
                  key={role}
                  initial={{ opacity: 0, x: -8 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: 0.2 + i * 0.08, duration: 0.5 }}
                  className="flex flex-wrap items-baseline gap-x-4 gap-y-1 p-5"
                  style={{ background: C.panel }}
                >
                  <span className="flex items-center gap-2.5">
                    <span aria-hidden className="h-2.5 w-2.5 rounded-full" style={{ background: colour }} />
                    <span className="text-[15px] font-semibold capitalize" style={{ color: C.text }}>
                      {role}
                    </span>
                  </span>
                  <span className="flex-1 text-[15px] leading-[1.6]" style={{ color: C.muted }}>
                    {blurb}
                  </span>
                </motion.div>
              ))}
            </div>
          </div>

          {/* the form */}
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1, duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
          >
            <Panel className="overflow-hidden">
              <div className="relative h-36 border-b sm:h-44" style={{ borderColor: C.line }}>
                <Image
                  src="/photos/molecular.webp"
                  alt="Molecular illustration of DNA being read inside a living cell"
                  fill
                  priority
                  sizes="(max-width: 1024px) 100vw, 46vw"
                  className="object-cover"
                  style={{ objectPosition: "50% 35%" }}
                />
              </div>

              <div className="p-7 sm:p-8">
                <h2 className="text-[26px] leading-tight tracking-[-0.02em]" style={{ fontFamily: DISPLAY, fontWeight: 600 }}>
                  Sign in
                </h2>
                <p className="mt-2 text-[15px] leading-[1.6]" style={{ color: C.muted }}>
                  Use a demonstration account, or your own if one was created for you.
                </p>

                <form onSubmit={submit} className="mt-7 grid gap-5">
                  <label className="grid gap-2">
                    <span className="text-[13px] font-medium" style={{ color: C.text }}>
                      Username
                    </span>
                    <input
                      value={username}
                      onChange={(e) => setUsername(e.target.value)}
                      autoComplete="username"
                      className={FIELD}
                      style={{ borderColor: C.lineBright, background: C.bg, color: C.text }}
                      placeholder="hospital1"
                    />
                  </label>
                  <label className="grid gap-2">
                    <span className="text-[13px] font-medium" style={{ color: C.text }}>
                      Password
                    </span>
                    <input
                      type="password"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      autoComplete="current-password"
                      className={FIELD}
                      style={{ borderColor: C.lineBright, background: C.bg, color: C.text }}
                      placeholder="••••••••"
                    />
                  </label>

                  {error && (
                    <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="text-[15px]" style={{ color: C.bad }}>
                      {error}
                    </motion.p>
                  )}

                  <div className="mt-1">
                    {busy ? <Spinner label="signing in" /> : <Button type="submit" full>Enter the console</Button>}
                  </div>
                </form>

                <div className="mt-8 border-t pt-6" style={{ borderColor: C.line }}>
                  <Eyebrow>Demonstration accounts · password “fedrare”</Eyebrow>
                  <div className="mt-3.5 flex flex-wrap gap-2">
                    {QUICK.map((q) => (
                      <button
                        key={q.username}
                        type="button"
                        onClick={() => {
                          setUsername(q.username);
                          setPassword("fedrare");
                          setError(null);
                        }}
                        className="rounded-lg border px-3.5 py-2 text-[14px] transition hover:border-[#18407a] hover:text-[#18407a]"
                        style={{ borderColor: C.line, color: C.muted }}
                      >
                        {q.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </Panel>
          </motion.div>
        </div>

        {/* plate strip */}
        <div className="mt-16 border-t pt-10" style={{ borderColor: C.line }}>
          <Eyebrow colour={C.accent}>Plates</Eyebrow>
          <h3 className="mt-3 max-w-2xl text-[24px] leading-tight tracking-[-0.02em] sm:text-[28px]" style={{ fontFamily: DISPLAY, fontWeight: 600 }}>
            What the system actually touches, and what it never does
          </h3>
          <div className="mt-8 grid gap-7 sm:grid-cols-2 lg:grid-cols-4">
            <Plate
              name="dermoscopy"
              alt="A dermoscopic photograph of a pigmented skin lesion"
              caption="The input. A dermoscopy photograph — this is what a hospital uploads and what a clinic asks about."
              priority
            />
            <Plate
              name="dna"
              alt="Space-filling model of a DNA double helix"
              caption="What never leaves. The patient behind the image, and everything identifying about them, stays put."
            />
            <Plate
              name="neurons"
              alt="Fluorescence micrograph of a cluster of neurons"
              caption="The model. A frozen vision network turns each image into 1,024 numbers; only the last layer is federated."
            />
            <Plate
              name="culture"
              alt="A bacterial culture grown in the shape of a double helix"
              caption="The rare case. Two of the eight diagnoses are so uncommon that most hospitals have almost none."
            />
          </div>
        </div>

        <p className="mt-14 border-t pt-6 text-[13px] leading-relaxed" style={{ borderColor: C.line, color: C.faint }}>
          Sandbox system — anything trained here is kept apart from the published study.{" "}
          <Link href="/" className="underline underline-offset-4" style={{ color: C.muted }}>
            Back to the research site
          </Link>
        </p>
      </div>
    </div>
  );
}
