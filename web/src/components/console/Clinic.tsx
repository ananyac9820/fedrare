"use client";

import { motion } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { api, ApiError, pct, type Prediction, type Status, type User } from "@/lib/console-api";
import { Button, C, DISPLAY, Empty, Eyebrow, Meter, MONO, Panel, Plate, SectionHead, Spinner, Stat } from "./Shell";
import type { TabDef } from "./Console";

interface Props {
  user: User;
  status: Status | null;
  refresh: () => void;
}

function Diagnose({ status }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const [model, setModel] = useState<"sandbox" | "research">("sandbox");
  const [busy, setBusy] = useState(false);
  const [out, setOut] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const rare = status?.rare_classes ?? [];

  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url);
  }, [url]);

  function choose(f: File | undefined) {
    if (!f || !/\.(jpe?g|png)$/i.test(f.name)) {
      setError("Pick a JPEG or PNG image.");
      return;
    }
    if (url) URL.revokeObjectURL(url);
    setFile(f);
    setUrl(URL.createObjectURL(f));
    setOut(null);
    setError(null);
  }

  async function run() {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      setOut(await api.diagnose(file, model));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The diagnosis failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-9">
      <SectionHead
        eyebrow="Clinic"
        title="Examine an image"
        body="Drop a dermoscopy photograph and the federated model will name the most likely diagnosis, with how confident it is about each of the eight."
      />

      <div className="grid gap-8 lg:grid-cols-[minmax(0,0.88fr)_minmax(0,1.12fr)]">
        <div className="grid gap-5">
          <motion.div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              choose(e.dataTransfer.files[0]);
            }}
            animate={{ scale: dragging ? 1.005 : 1 }}
            className="overflow-hidden rounded-xl border-2 border-dashed"
            style={{
              borderColor: dragging ? C.accent : C.lineBright,
              background: dragging ? C.accentSoft : C.panel,
            }}
          >
            {url ? (
              // eslint-disable-next-line @next/next/no-img-element -- local object URL
              <img src={url} alt="the image being examined" className="aspect-square w-full object-cover" />
            ) : (
              <div className="flex aspect-square flex-col items-center justify-center p-8 text-center">
                <p className="text-[22px] leading-tight tracking-[-0.02em]" style={{ fontFamily: DISPLAY, fontWeight: 600 }}>
                  Drop an image
                </p>
                <p className="mt-3 max-w-xs text-[15px] leading-[1.65]" style={{ color: C.muted }}>
                  A dermoscopy photograph. It is examined on this machine and never sent anywhere
                  else.
                </p>
                <div className="mt-7">
                  <Button variant="ghost" onClick={() => inputRef.current?.click()}>
                    Choose an image
                  </Button>
                </div>
              </div>
            )}
            <input
              ref={inputRef}
              type="file"
              accept="image/png,image/jpeg"
              className="sr-only"
              onChange={(e) => {
                choose(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
          </motion.div>

          <Panel className="p-6">
            <Eyebrow>Which model</Eyebrow>
            <div className="mt-4 grid gap-3 sm:grid-cols-2">
              {(
                [
                  ["sandbox", "Live system", "Trained by the hospitals signed in here"],
                  ["research", "Published model", "The study's own checkpoint, frozen"],
                ] as const
              ).map(([id, title, sub]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setModel(id)}
                  className="rounded-lg border p-4 text-left transition"
                  style={{
                    borderColor: model === id ? C.accent : C.line,
                    background: model === id ? C.accentSoft : C.panel,
                  }}
                >
                  <p className="text-[15px] font-semibold" style={{ color: model === id ? C.accent : C.text }}>
                    {title}
                  </p>
                  <p className="mt-1 text-[14px] leading-[1.55]" style={{ color: C.muted }}>
                    {sub}
                  </p>
                </button>
              ))}
            </div>
            <div className="mt-6">
              {busy ? (
                <Spinner label="examining" />
              ) : (
                <Button onClick={run} full>
                  {file ? "Diagnose" : "Choose an image first"}
                </Button>
              )}
            </div>
            {error && (
              <p className="mt-3 text-[15px]" style={{ color: C.bad }}>
                {error}
              </p>
            )}
          </Panel>
        </div>

        <div className="grid content-start gap-6">
          {out ? (
            <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="grid gap-6">
              <Panel glow className="p-8">
                <Eyebrow colour={C.accent}>Most likely</Eyebrow>
                <p
                  className="mt-4 text-balance text-[38px] leading-[1.03] tracking-[-0.035em] sm:text-[46px]"
                  style={{ fontFamily: DISPLAY, fontWeight: 600 }}
                >
                  {out.predicted.name}
                </p>
                <p className="mt-4 text-[15px] leading-[1.6]" style={{ color: C.muted }}>
                  <span className="tabular-nums">{pct(out.predicted.confidence)}</span> confident ·
                  next most likely {out.runner_up.name} at{" "}
                  <span className="tabular-nums">{pct(out.runner_up.confidence)}</span> ·{" "}
                  <span className="tabular-nums">{out.inference_ms} ms</span>
                </p>
                {rare.includes(out.predicted.name) && (
                  <p
                    className="mt-5 rounded-lg px-4 py-3 text-[15px]"
                    style={{ background: C.panel, color: C.accent, border: `1px solid ${C.accent}33` }}
                  >
                    This is one of the rare classes the system is built around.
                  </p>
                )}
              </Panel>

              <Panel className="p-7">
                <Eyebrow>Across all eight diagnoses</Eyebrow>
                <div className="mt-6 grid gap-3.5">
                  {out.probabilities.map((p) => {
                    const top = p.index === out.predicted.index;
                    return (
                      <div key={p.index}>
                        <div className="flex items-baseline justify-between gap-3">
                          <span className="truncate text-[15px]" style={{ fontWeight: top ? 600 : 400 }}>
                            {p.name}
                          </span>
                          <span className="text-[13px] tabular-nums" style={{ color: C.muted, fontFamily: MONO }}>
                            {pct(p.probability)}
                          </span>
                        </div>
                        <div className="mt-1.5">
                          <Meter value={p.probability} colour={top ? C.dataDeep : C.dataSoft} height={8} />
                        </div>
                      </div>
                    );
                  })}
                </div>
                <p className="mt-7 border-t pt-5 text-[14px] leading-[1.65]" style={{ borderColor: C.line, color: C.muted }}>
                  A research prototype on public data, not a medical device. It is right about two
                  times in five across the eight classes, so treat a confident answer as a suggestion
                  and nothing more.
                </p>
              </Panel>
            </motion.div>
          ) : (
            <div className="grid gap-6">
              <Empty
                title="No image examined yet"
                body="Drop a dermoscopy image on the left and choose which model should look at it. The live system's model changes as hospitals contribute; the published one never does."
              />
              <Plate
                name="dermoscopy"
                alt="A dermoscopic photograph of a pigmented skin lesion"
                ratio="16 / 10"
                caption="An image of the kind this model was trained on: a lesion photographed through a dermatoscope, filling the frame, lit flat."
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function History() {
  const [rows, setRows] = useState<Awaited<ReturnType<typeof api.diagnoses>> | null>(null);
  useEffect(() => {
    api.diagnoses().then(setRows).catch(() => setRows([]));
  }, []);

  if (!rows) return <Spinner label="loading" />;
  if (!rows.length)
    return <Empty title="No history yet" body="Images you examine are listed here, newest first." photo="dermatoscope" />;

  return (
    <div className="grid gap-7">
      <SectionHead eyebrow="Record" title="What has been examined" body="Newest first. Nothing here left this machine." />
      <Panel className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[34rem] text-left text-[15px]">
            <thead>
              <tr className="border-b text-[12px] uppercase tracking-[0.12em]" style={{ borderColor: C.line, color: C.faint }}>
                <th className="px-6 py-4 font-medium" style={{ fontFamily: MONO }}>When</th>
                <th className="px-6 py-4 font-medium" style={{ fontFamily: MONO }}>Image</th>
                <th className="px-6 py-4 font-medium" style={{ fontFamily: MONO }}>Model</th>
                <th className="px-6 py-4 font-medium" style={{ fontFamily: MONO }}>Result</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} className="border-b last:border-0" style={{ borderColor: C.line }}>
                  <td className="px-6 py-4 text-[13px] tabular-nums" style={{ color: C.faint, fontFamily: MONO }}>
                    {r.created_at.slice(11, 16)} · {r.created_at.slice(0, 10)}
                  </td>
                  <td className="max-w-[12rem] truncate px-6 py-4" style={{ color: C.muted }}>
                    {r.filename}
                  </td>
                  <td className="px-6 py-4" style={{ color: r.model === "sandbox" ? C.accent : C.muted }}>
                    {r.model}
                  </td>
                  <td className="px-6 py-4">
                    {r.predicted}{" "}
                    <span className="text-[13px] tabular-nums" style={{ color: C.faint, fontFamily: MONO }}>
                      {pct(r.confidence)}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}

function About({ status }: Props) {
  const s = status;
  return (
    <div className="grid gap-9">
      <SectionHead
        eyebrow="Reference"
        title="Two models, and why both exist"
        body="One of them moves while you watch. The other is frozen, which is the only reason the research numbers stay comparable."
      />

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label="Live model round"
          value={`${s?.sandbox.round ?? 0}`}
          sub="rounds the hospitals have run here"
          accent={C.accent}
        />
        <Stat label="Live rare recall" value={s?.sandbox.metrics ? pct(s.sandbox.metrics.rare_recall) : "—"} delay={0.05} />
        <Stat
          label="Published balanced accuracy"
          value={s ? pct(s.research.metrics.balanced_accuracy) : "—"}
          sub="frozen; the study's number"
          delay={0.1}
        />
        <Stat label="Published rare F1" value={s ? s.research.metrics.rare_macro_f1.toFixed(3) : "—"} delay={0.15} />
      </div>

      <div className="grid gap-8 lg:grid-cols-[1.25fr_minmax(0,1fr)]">
        <Panel className="p-7">
          <Eyebrow>How to read this</Eyebrow>
          <p className="mt-5 max-w-2xl text-[16px] leading-[1.7]" style={{ color: C.muted }}>
            The <strong style={{ color: C.accent }}>live system</strong> model began as a copy of the
            published one and changes every time hospitals here run a round — so its numbers move,
            and they will get worse before they get better if the data fed to it is poor. The{" "}
            <strong style={{ color: C.text }}>published model</strong> is the study&apos;s own
            checkpoint. Nothing in this console can write to it.
          </p>
          <p className="mt-4 max-w-2xl text-[16px] leading-[1.7]" style={{ color: C.muted }}>
            Both predict the same eight diagnoses, and both see an image only as 1,024 numbers
            produced by a frozen vision network — never as a picture.
          </p>
        </Panel>

        <Plate
          name="brain"
          alt="A human brain, cut in half along the midline, preserved in a specimen block"
          caption="A brain, halved. The comparison is not flattery: this model has one trainable layer and no memory between rounds — it is a single linear judgement laid on top of frozen sight."
        />
      </div>
    </div>
  );
}

export function ClinicTabs(props: Props): TabDef[] {
  return [
    { id: "diagnose", label: "Diagnose", render: () => <Diagnose {...props} /> },
    { id: "history", label: "History", render: () => <History /> },
    { id: "about", label: "The models", render: () => <About {...props} /> },
  ];
}
