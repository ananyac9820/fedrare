"use client";

import { motion } from "framer-motion";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  ApiError,
  pct,
  type Contribution,
  type Round,
  type Status,
  type User,
} from "@/lib/console-api";
import { Button, C, DISPLAY, Empty, Eyebrow, Meter, MONO, Panel, Plate, SectionHead, Spinner, Stat } from "./Shell";
import type { TabDef } from "./Console";
import { MyHospital } from "./Directory";

interface Props {
  user: User;
  status: Status | null;
  refresh: () => void;
}

const FIELD = "w-full rounded-lg border px-3.5 py-2.5 text-[15px] outline-none transition focus:border-[#18407a]";

/* ------------------------------------------------------------------ submit */

interface Staged {
  file: File;
  label: number | null;
  url: string;
}

function Submit({ status, refresh }: Props) {
  const [staged, setStaged] = useState<Staged[]>([]);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ accepted: number; declared: Record<string, number> } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const classes = status?.classes ?? [];

  const add = useCallback((files: FileList | File[]) => {
    const next = Array.from(files)
      .filter((f) => /\.(jpe?g|png)$/i.test(f.name))
      .map((f) => ({ file: f, label: null, url: URL.createObjectURL(f) }));
    setStaged((s) => [...s, ...next]);
    setResult(null);
    setError(null);
  }, []);

  useEffect(() => () => staged.forEach((s) => URL.revokeObjectURL(s.url)), [staged]);

  const labelled = staged.filter((s) => s.label !== null);

  async function send() {
    if (!labelled.length) {
      setError("Give each image a diagnosis before submitting — that is the declaration the system audits.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const labels: Record<string, number> = {};
      labelled.forEach((s) => {
        labels[s.file.name] = s.label as number;
      });
      const out = await api.submit(labelled.map((s) => s.file), labels, note);
      setResult({ accepted: out.accepted, declared: out.declared });
      setStaged([]);
      setNote("");
      refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The upload did not go through.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-9">
      <SectionHead
        eyebrow="Step one"
        title="Declare what you have seen"
        body="Label every case you upload. The labels are a claim about what your hospital holds, and every later round is checked against them."
      />

      <div className="grid items-start gap-8 lg:grid-cols-[1.45fr_minmax(0,1fr)]">
        <div className="grid content-start gap-6">
          <motion.div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              add(e.dataTransfer.files);
            }}
            animate={{ scale: dragging ? 1.005 : 1 }}
            className="rounded-xl border-2 border-dashed p-12 text-center transition"
            style={{
              borderColor: dragging ? C.accent : C.lineBright,
              background: dragging ? C.accentSoft : C.panel,
            }}
          >
            <p className="text-[22px] leading-tight tracking-[-0.02em]" style={{ fontFamily: DISPLAY, fontWeight: 600 }}>
              Drop labelled cases here
            </p>
            <p className="mx-auto mt-3 max-w-md text-[15px] leading-[1.65]" style={{ color: C.muted }}>
              JPEG or PNG dermoscopy images. Nothing leaves this machine: each image is turned into
              1,024 numbers, and only those numbers take part in training.
            </p>
            <div className="mt-7">
              <Button variant="ghost" onClick={() => inputRef.current?.click()}>
                Choose files
              </Button>
            </div>
            <input
              ref={inputRef}
              type="file"
              multiple
              accept="image/png,image/jpeg"
              className="sr-only"
              onChange={(e) => {
                if (e.target.files) add(e.target.files);
                e.target.value = "";
              }}
            />
          </motion.div>

          {staged.length > 0 && (
            <Panel className="p-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="text-[15px] font-semibold">
                  {staged.length} staged · {labelled.length} labelled
                </p>
                <button
                  type="button"
                  onClick={() => setStaged([])}
                  className="text-[14px] underline underline-offset-4"
                  style={{ color: C.muted }}
                >
                  clear
                </button>
              </div>

              <ul className="mt-6 grid gap-3 sm:grid-cols-2">
                {staged.map((s, i) => (
                  <motion.li
                    key={s.url}
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: i * 0.03 }}
                    className="flex items-center gap-3.5 rounded-lg border p-3"
                    style={{ borderColor: C.line, background: C.bg }}
                  >
                    {/* eslint-disable-next-line @next/next/no-img-element -- local object URL */}
                    <img src={s.url} alt="" className="h-16 w-16 shrink-0 rounded-md object-cover" />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-[13px]" style={{ color: C.faint, fontFamily: MONO }}>
                        {s.file.name}
                      </p>
                      <select
                        value={s.label ?? ""}
                        onChange={(e) =>
                          setStaged((prev) =>
                            prev.map((p, j) =>
                              j === i ? { ...p, label: e.target.value === "" ? null : Number(e.target.value) } : p,
                            ),
                          )
                        }
                        className="mt-2 w-full rounded-lg border px-2.5 py-2 text-[14px] outline-none"
                        style={{
                          borderColor: s.label === null ? C.bad + "66" : C.lineBright,
                          background: C.panel,
                          color: C.text,
                        }}
                      >
                        <option value="">— diagnosis —</option>
                        {classes.map((c, ci) => (
                          <option key={c} value={ci}>
                            {c}
                          </option>
                        ))}
                      </select>
                    </div>
                  </motion.li>
                ))}
              </ul>

              <div className="mt-7 grid gap-4 sm:grid-cols-[1fr_auto] sm:items-end">
                <label className="grid gap-2">
                  <span className="text-[13px] font-medium">Note (optional)</span>
                  <input
                    value={note}
                    onChange={(e) => setNote(e.target.value)}
                    placeholder="e.g. referrals from the rare-lesion clinic"
                    className={FIELD}
                    style={{ borderColor: C.lineBright, background: C.bg, color: C.text }}
                  />
                </label>
                {busy ? <Spinner label="extracting features" /> : <Button onClick={send}>Submit batch</Button>}
              </div>

              {error && (
                <p className="mt-4 text-[15px]" style={{ color: C.bad }}>
                  {error}
                </p>
              )}
            </Panel>
          )}

          {result && (
            <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
              <Panel glow className="p-7">
                <p className="text-[20px] leading-tight" style={{ fontFamily: DISPLAY, fontWeight: 600, color: C.good }}>
                  {result.accepted} cases accepted
                </p>
                <p className="mt-2.5 max-w-xl text-[15px] leading-[1.65]" style={{ color: C.muted }}>
                  This is now your declaration. Each training round checks whether your updates stay
                  consistent with it.
                </p>
                <ul className="mt-5 grid gap-2.5 sm:grid-cols-2">
                  {Object.entries(result.declared).map(([name, n]) => (
                    <li
                      key={name}
                      className="flex items-baseline justify-between gap-3 border-b pb-2 text-[15px]"
                      style={{ borderColor: C.line }}
                    >
                      <span>{name}</span>
                      <span className="tabular-nums" style={{ color: C.muted, fontFamily: MONO }}>
                        {n}
                      </span>
                    </li>
                  ))}
                </ul>
              </Panel>
            </motion.div>
          )}
        </div>

        <div className="grid content-start gap-7">
          <Panel className="p-7">
            <Eyebrow colour={C.accent}>How this works</Eyebrow>
            <ol className="mt-6 grid gap-6">
              {[
                ["Label every case", "Your labels are a claim about what you hold. The system records it."],
                ["Images stay here", "Each becomes 1,024 numbers. Only those join the round."],
                ["Train together", "Your update is merged with the other hospitals'."],
                [
                  "Earn influence",
                  "Agreement with peers and with your own record builds trust, and trust buys say on a disease.",
                ],
              ].map(([title, body], i) => (
                <li key={title} className="flex gap-4">
                  <span
                    className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-[13px] font-semibold"
                    style={{ background: C.accentSoft, color: C.accent, fontFamily: MONO }}
                  >
                    {i + 1}
                  </span>
                  <div>
                    <p className="text-[15px] font-semibold">{title}</p>
                    <p className="mt-1 text-[14px] leading-[1.6]" style={{ color: C.muted }}>
                      {body}
                    </p>
                  </div>
                </li>
              ))}
            </ol>
          </Panel>

          <Plate
            name="dermatoscope"
            alt="A contact dermatoscope, the instrument used to photograph skin lesions"
            caption="A contact dermatoscope. Every image in this system began at an instrument like this one, pressed against skin in a clinic."
          />
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ train */

function Train({ user, status, refresh }: Props) {
  const [busy, setBusy] = useState(false);
  const [round, setRound] = useState<Round | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [rule, setRule] = useState<"earn" | "fedavg">("earn");
  const mine = status?.hospitals.find((h) => h.id === user.hospital_id);

  async function run() {
    setBusy(true);
    setError(null);
    try {
      setRound(await api.train(rule));
      refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The round did not run.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-9">
      <SectionHead
        eyebrow="Step two"
        title="Run a training round"
        body="Every hospital that has uploaded takes part. Each trains locally, the updates are merged by the rule you pick, and the result is scored on a held-out set nobody trained on."
      />

      <div className="grid items-start gap-8 lg:grid-cols-[1.4fr_minmax(0,1fr)]">
        <Panel className="p-7">
          <Eyebrow>Merge rule</Eyebrow>
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            {(
              [
                ["earn", "EARN", "Weighs each hospital by trust it has earned on that disease"],
                ["fedavg", "FedAvg", "Plain averaging, weighted only by how much data each one has"],
              ] as const
            ).map(([id, title, sub]) => (
              <button
                key={id}
                type="button"
                onClick={() => setRule(id)}
                className="rounded-lg border p-4 text-left transition"
                style={{
                  borderColor: rule === id ? C.accent : C.line,
                  background: rule === id ? C.accentSoft : C.panel,
                }}
              >
                <p className="text-[15px] font-semibold" style={{ color: rule === id ? C.accent : C.text }}>
                  {title}
                </p>
                <p className="mt-1 text-[14px] leading-[1.55]" style={{ color: C.muted }}>
                  {sub}
                </p>
              </button>
            ))}
          </div>

          <div className="mt-8 flex flex-wrap items-center gap-5 border-t pt-6" style={{ borderColor: C.line }}>
            {busy ? <Spinner label="training" /> : <Button onClick={run}>Start round</Button>}
            <p className="text-[14px]" style={{ color: C.faint }}>
              {mine ? `You have contributed ${mine.n_images} cases` : "You have not uploaded yet"}
            </p>
          </div>
          {error && (
            <p className="mt-4 text-[15px]" style={{ color: C.bad }}>
              {error}
            </p>
          )}
        </Panel>

        <Plate
          name="servers"
          alt="Racks of servers with status lights"
          caption="A round is only arithmetic on 1,024 numbers per hospital — small enough that the whole federation fits on one laptop, and on real hardware it would be nine machines agreeing on one layer."
        />
      </div>

      {round && <RoundResult round={round} highlight={user.hospital_id} />}
    </div>
  );
}

export function RoundResult({ round, highlight }: { round: Round; highlight?: number | null }) {
  const m = round.metrics;
  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="grid gap-7">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Round" value={`${round.round}`} sub={`${round.rule} · ${round.seconds ?? "-"}s`} />
        <Stat
          label="Balanced accuracy"
          value={m?.available === false ? "—" : pct(m.balanced_accuracy)}
          sub="averaged evenly over all eight diagnoses"
          delay={0.05}
        />
        <Stat
          label="Rare-class recall"
          value={m?.available === false ? "—" : pct(m.rare_recall)}
          accent={C.accent}
          sub="the measure that matters for rare disease"
          delay={0.1}
        />
        <Stat label="Hospitals" value={`${round.n_hospitals}`} delay={0.15} />
      </div>

      <Panel className="p-7">
        <Eyebrow>Who got a say on the rare diseases</Eyebrow>
        <div className="mt-6 grid gap-6">
          {round.contributions.map((c: Contribution, i) => {
            const mine = highlight != null && c.hospital_id === highlight;
            return (
              <motion.div
                key={c.hospital_id}
                initial={{ opacity: 0, x: -8 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: i * 0.06 }}
              >
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <p className="text-[15px] font-semibold">
                    {c.hospital}
                    {mine && (
                      <span
                        className="ml-2.5 rounded px-1.5 py-0.5 text-[11px] uppercase tracking-[0.1em]"
                        style={{ background: C.youSoft, color: C.youDeep, fontFamily: MONO }}
                      >
                        you
                      </span>
                    )}
                  </p>
                  <p className="text-[13px] tabular-nums" style={{ color: C.muted, fontFamily: MONO }}>
                    {c.images} cases · say {pct(c.rare_row_weight)} · equal share {pct(c.size_share)}
                  </p>
                </div>
                <div className="mt-2">
                  <Meter value={c.rare_row_weight} reference={c.size_share} colour={mine ? C.you : C.data} />
                </div>
              </motion.div>
            );
          })}
        </div>
        <p className="mt-7 max-w-2xl border-t pt-5 text-[14px] leading-[1.65]" style={{ borderColor: C.line, color: C.muted }}>
          The dark line marks the share plain averaging would give. A bar past it means the system
          judged that hospital to know more about these diseases than its size alone implies.
        </p>
      </Panel>
    </motion.div>
  );
}

/* ------------------------------------------------------------------ standing */

function Standing({ user, status }: Props) {
  const [rounds, setRounds] = useState<Round[] | null>(null);
  useEffect(() => {
    api.rounds().then(setRounds).catch(() => setRounds([]));
  }, []);

  if (!rounds) return <Spinner label="loading" />;
  if (!rounds.length)
    return (
      <Empty
        title="No rounds yet"
        body="Once a training round has run, your trust and your influence on each disease appear here."
        photo="culture"
      />
    );

  const mine = rounds
    .map((r) => ({ round: r.round, c: r.contributions.find((c) => c.hospital_id === user.hospital_id) }))
    .filter((x) => x.c);
  const latest = mine[0]?.c;
  const rare = status?.rare_classes ?? [];

  if (!latest)
    return (
      <Empty
        title="You have not joined a round"
        body="Upload a batch of labelled cases, then run a training round to take part."
        photo="culture"
      />
    );

  const above = latest.rare_row_weight >= latest.size_share;

  return (
    <div className="grid gap-9">
      <SectionHead
        eyebrow="Step three"
        title="What your data earned you"
        body="Trust is held per disease, not per hospital. It is earned slowly by agreeing with the other hospitals and with your own record, and lost quickly by contradicting either."
      />

      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Cases contributed" value={`${latest.images}`} />
        <Stat label="Your share of the data" value={pct(latest.size_share)} delay={0.05} />
        <Stat
          label="Your say on rare rows"
          value={pct(latest.rare_row_weight)}
          accent={above ? C.good : C.warn}
          sub={above ? "above your equal share" : "below your equal share"}
          delay={0.1}
        />
      </div>

      <Panel className="p-7">
        <Eyebrow>Trust, by disease</Eyebrow>
        <div className="mt-6 grid gap-5">
          {Object.entries(latest.trust).map(([name, t]) => (
            <div key={name}>
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-[15px]">
                  {name}
                  {rare.includes(name) && (
                    <span
                      className="ml-2.5 rounded px-1.5 py-0.5 text-[11px] uppercase tracking-[0.1em]"
                      style={{ background: C.accentSoft, color: C.accent, fontFamily: MONO }}
                    >
                      rare
                    </span>
                  )}
                </span>
                <span className="text-[13px] tabular-nums" style={{ color: C.muted, fontFamily: MONO }}>
                  {t.toFixed(2)} · declared {latest.declared[name] ?? 0}
                </span>
              </div>
              <div className="mt-2">
                <Meter value={t} height={8} />
              </div>
            </div>
          ))}
        </div>
        <p className="mt-7 max-w-2xl border-t pt-5 text-[14px] leading-[1.65]" style={{ borderColor: C.line, color: C.muted }}>
          Trust only applies to a disease once you hold at least{" "}
          <strong style={{ color: C.text }}>20 cases</strong> of it, the threshold the study fixed in
          advance. From there it rises 0.1 in a round where your update agrees — with the other
          hospitals that hold the disease, and with your own locked record — and halves in a round
          where it does not. Ten agreeing rounds reach full; two disagreeing ones undo most of it.
        </p>
        <p className="mt-3 max-w-2xl text-[14px] leading-[1.65]" style={{ color: C.faint }}>
          A row sitting at zero is not necessarily a fault. On a disease many hospitals hold, you are
          judged mostly against them, and real hospitals disagree enough that trust often never
          accumulates at all.
        </p>
      </Panel>
    </div>
  );
}

/* ------------------------------------------------------------------ history */

function History() {
  const [subs, setSubs] = useState<Awaited<ReturnType<typeof api.submissions>> | null>(null);
  useEffect(() => {
    api.submissions().then(setSubs).catch(() => setSubs([]));
  }, []);

  if (!subs) return <Spinner label="loading" />;
  if (!subs.length)
    return (
      <Empty
        title="Nothing submitted yet"
        body="Your uploaded batches will be listed here with the declaration each one made."
        photo="dermoscopy"
      />
    );

  return (
    <div className="grid gap-7">
      <SectionHead eyebrow="Record" title="Your batches" body="Every upload, and the claim it made about what you hold." />
      <div className="grid gap-4">
        {subs.map((s, i) => (
          <motion.div key={s.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.04 }}>
            <Panel className="p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <p className="text-[16px] font-semibold">
                  Batch #{s.id} · {s.n_images} cases
                </p>
                <p className="text-[13px]" style={{ color: C.faint, fontFamily: MONO }}>
                  {s.created_at.replace("T", " ").replace("+00:00", " UTC")}
                </p>
              </div>
              {s.note && (
                <p className="mt-2 text-[15px]" style={{ color: C.muted }}>
                  {s.note}
                </p>
              )}
              <div className="mt-4 flex flex-wrap gap-2">
                {Object.entries(s.counts).map(([name, n]) => (
                  <span
                    key={name}
                    className="rounded-md border px-3 py-1.5 text-[13px]"
                    style={{ borderColor: C.line, color: C.muted, background: C.bg }}
                  >
                    {name} · <span className="tabular-nums">{n}</span>
                  </span>
                ))}
              </div>
            </Panel>
          </motion.div>
        ))}
      </div>
    </div>
  );
}

export function HospitalTabs(props: Props): TabDef[] {
  return [
    { id: "me", label: "My hospital", render: () => <MyHospital hospitalId={props.user.hospital_id} /> },
    { id: "submit", label: "Submit cases", render: () => <Submit {...props} /> },
    { id: "train", label: "Train", render: () => <Train {...props} /> },
    { id: "standing", label: "Trust & influence", render: () => <Standing {...props} /> },
    { id: "history", label: "My batches", render: () => <History /> },
  ];
}
