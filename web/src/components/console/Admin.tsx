"use client";

import { motion } from "framer-motion";
import { useCallback, useEffect, useState } from "react";
import { api, ApiError, pct, type Round, type Status, type User } from "@/lib/console-api";
import {
  Button,
  C,
  DISPLAY,
  Empty,
  Eyebrow,
  Meter,
  MONO,
  Panel,
  Plate,
  RAMP,
  rampStep,
  SectionHead,
  Spinner,
  Stat,
} from "./Shell";
import type { TabDef } from "./Console";
import { RoundResult } from "./Hospital";
import { ClinicTabs } from "./Clinic";
import { Directory } from "./Directory";

interface Props {
  user: User;
  status: Status | null;
  refresh: () => void;
}

function Overview({ status, refresh }: Props) {
  const [data, setData] = useState<Awaited<ReturnType<typeof api.adminOverview>> | null>(null);
  const [resetting, setResetting] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  const load = useCallback(() => {
    api.adminOverview().then(setData).catch(() => setData(null));
  }, []);
  useEffect(load, [load]);

  async function reset() {
    setResetting(true);
    try {
      const out = await api.adminReset();
      setNote(out.note);
      setConfirming(false);
      load();
      refresh();
    } catch (err) {
      setNote(err instanceof ApiError ? err.message : "The reset failed.");
    } finally {
      setResetting(false);
    }
  }

  if (!data) return <Spinner label="loading" />;
  const withData = data.hospitals.filter((h) => h.n_images > 0);

  return (
    <div className="grid gap-9">
      <SectionHead
        eyebrow="Administrator"
        title="The federation, end to end"
        body="Who is contributing, what the two models are doing, and the one control that can throw the live one away."
      />

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Hospitals contributing" value={`${withData.length} of ${data.hospitals.length}`} accent={C.accent} />
        <Stat label="Batches submitted" value={`${data.totals.submissions}`} delay={0.05} />
        <Stat label="Rounds run" value={`${data.totals.rounds}`} delay={0.1} />
        <Stat label="Diagnoses made" value={`${data.totals.diagnoses}`} delay={0.15} />
      </div>

      <div className="grid gap-8 lg:grid-cols-[1.3fr_minmax(0,1fr)]">
        <Panel className="p-7">
          <Eyebrow>Data by hospital</Eyebrow>
          <div className="mt-6 grid gap-5">
            {data.hospitals.map((h, i) => {
              const total = Math.max(1, ...data.hospitals.map((x) => x.n_images));
              return (
                <motion.div key={h.id} initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.04 }}>
                  <div className="flex items-baseline justify-between gap-3">
                    <span className="text-[15px]" style={{ color: h.n_images ? C.text : C.faint }}>
                      {h.name}
                    </span>
                    <span className="text-[13px] tabular-nums" style={{ color: C.muted, fontFamily: MONO }}>
                      {h.n_images} cases · {h.n_submissions} batches
                    </span>
                  </div>
                  <div className="mt-2">
                    <Meter value={h.n_images / total} colour={h.n_images ? C.data : C.line} height={8} />
                  </div>
                </motion.div>
              );
            })}
          </div>
        </Panel>

        <div className="grid content-start gap-7">
          <Panel className="p-7">
            <Eyebrow>Both models</Eyebrow>
            <div className="mt-5 grid gap-5">
              <div>
                <p className="text-[16px] font-semibold" style={{ color: C.accent }}>
                  Live system · round {status?.sandbox.round ?? 0}
                </p>
                <p className="mt-1.5 text-[14px] tabular-nums" style={{ color: C.muted, fontFamily: MONO }}>
                  {status?.sandbox.metrics
                    ? `balanced ${pct(status.sandbox.metrics.balanced_accuracy)} · rare recall ${pct(status.sandbox.metrics.rare_recall)}`
                    : "no round yet"}
                </p>
              </div>
              <div className="border-t pt-5" style={{ borderColor: C.line }}>
                <p className="text-[16px] font-semibold">Published · read-only</p>
                <p className="mt-1.5 text-[14px] tabular-nums" style={{ color: C.muted, fontFamily: MONO }}>
                  {status
                    ? `balanced ${pct(status.research.metrics.balanced_accuracy)} · rare F1 ${status.research.metrics.rare_macro_f1.toFixed(3)}`
                    : "—"}
                </p>
              </div>
            </div>
          </Panel>

          <Panel className="p-7" glow>
            <Eyebrow colour={C.bad}>Danger zone</Eyebrow>
            <p className="mt-4 text-[15px] leading-[1.65]" style={{ color: C.muted }}>
              Clearing the sandbox throws away the live model and every round run here. Uploaded
              cases are kept, and the published study is untouched either way.
            </p>
            <div className="mt-6">
              {resetting ? (
                <Spinner label="clearing" />
              ) : confirming ? (
                <div className="flex flex-wrap gap-3">
                  <Button variant="danger" onClick={reset}>
                    Yes, clear the sandbox
                  </Button>
                  <Button variant="ghost" onClick={() => setConfirming(false)}>
                    Cancel
                  </Button>
                </div>
              ) : (
                <Button variant="danger" onClick={() => setConfirming(true)}>
                  Reset sandbox
                </Button>
              )}
            </div>
            {note && (
              <p className="mt-4 text-[14px]" style={{ color: C.muted }}>
                {note}
              </p>
            )}
          </Panel>

          <Plate
            name="servers"
            alt="Racks of servers with status lights"
            ratio="16 / 10"
            caption="In a real deployment each hospital would be its own machine and the only thing crossing the network would be one layer of weights. Here all nine run side by side on one laptop."
          />
        </div>
      </div>

      <Panel className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[32rem] text-left text-[15px]">
            <thead>
              <tr className="border-b text-[12px] uppercase tracking-[0.12em]" style={{ borderColor: C.line, color: C.faint }}>
                <th className="px-6 py-4 font-medium" style={{ fontFamily: MONO }}>User</th>
                <th className="px-6 py-4 font-medium" style={{ fontFamily: MONO }}>Role</th>
                <th className="px-6 py-4 font-medium" style={{ fontFamily: MONO }}>Belongs to</th>
              </tr>
            </thead>
            <tbody>
              {data.users.map((u) => (
                <tr key={u.id} className="border-b last:border-0" style={{ borderColor: C.line }}>
                  <td className="px-6 py-4">
                    {u.display_name}{" "}
                    <span className="text-[13px]" style={{ color: C.faint, fontFamily: MONO }}>
                      {u.username}
                    </span>
                  </td>
                  <td className="px-6 py-4" style={{ color: u.role === "admin" ? C.youDeep : C.muted }}>
                    {u.role}
                  </td>
                  <td className="px-6 py-4" style={{ color: C.muted }}>
                    {data.hospitals.find((h) => h.id === u.hospital_id)?.name ?? "—"}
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

function TrustMatrix() {
  const [data, setData] = useState<Awaited<ReturnType<typeof api.adminTrust>> | null>(null);
  useEffect(() => {
    api.adminTrust().then(setData).catch(() => setData(null));
  }, []);

  if (!data) return <Spinner label="loading" />;
  if (!data.rows.length)
    return (
      <Empty
        title="No trust yet"
        body="The matrix fills in once a training round has run. Trust starts at zero for everyone."
        photo="neurons"
      />
    );

  const rare = new Set(data.rare_classes);
  return (
    <div className="grid gap-9">
      <SectionHead
        eyebrow="Administrator"
        title="The trust matrix"
        body="One cell per hospital, per disease, at the current round. Darker means more earned say."
        aside={
          <div className="flex items-center gap-3">
            <span className="text-[12px] uppercase tracking-[0.12em]" style={{ color: C.faint, fontFamily: MONO }}>
              0.0
            </span>
            <div className="flex h-3 overflow-hidden rounded-[3px] border" style={{ borderColor: C.line }}>
              {RAMP.map((hex) => (
                <span key={hex} className="block h-full w-6" style={{ background: hex }} />
              ))}
            </div>
            <span className="text-[12px] uppercase tracking-[0.12em]" style={{ color: C.faint, fontFamily: MONO }}>
              1.0
            </span>
          </div>
        }
      />

      <Panel className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[48rem] border-separate border-spacing-0 text-left text-[15px]">
            <thead>
              <tr className="text-[12px] uppercase tracking-[0.1em]" style={{ color: C.faint }}>
                <th className="sticky left-0 border-b px-5 py-4 font-medium" style={{ background: C.panel, borderColor: C.line, fontFamily: MONO }}>
                  Hospital
                </th>
                {data.classes.map((c) => (
                  <th
                    key={c}
                    className="border-b px-3 py-4 font-medium"
                    style={{ color: rare.has(c) ? C.accent : C.faint, borderColor: C.line, fontFamily: MONO }}
                  >
                    {c.split(" ")[0]}
                    {rare.has(c) && <span className="ml-1">*</span>}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.rows.map((row) => (
                <tr key={row.hospital_id}>
                  <td
                    className="sticky left-0 border-b px-5 py-3"
                    style={{ background: C.panel, borderColor: C.line }}
                  >
                    {row.hospital}
                  </td>
                  {data.classes.map((c) => {
                    const t = row.trust[c] ?? 0;
                    const declared = row.declared[c] ?? 0;
                    const { fill, ink } = rampStep(t);
                    return (
                      <td key={c} className="border-b px-1.5 py-1.5" style={{ borderColor: C.line }}>
                        <div
                          className="rounded-[4px] px-2 py-2.5 text-center text-[13px] tabular-nums"
                          style={{
                            background: t > 0 ? fill : C.bg,
                            color: t > 0 ? ink : C.faint,
                            border: `1px solid ${t > 0 ? "transparent" : C.line}`,
                            fontFamily: MONO,
                          }}
                          title={`${row.hospital} · ${c}: trust ${t.toFixed(2)}, ${declared} cases declared`}
                        >
                          {t.toFixed(2)}
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr className="text-[12px] uppercase tracking-[0.1em]" style={{ color: C.faint }}>
                <td className="sticky left-0 px-5 py-4" style={{ background: C.panel, fontFamily: MONO }}>
                  Holders
                </td>
                {data.classes.map((c) => {
                  const n = data.rows.filter((r) => (r.declared[c] ?? 0) >= 20).length;
                  return (
                    <td
                      key={c}
                      className="px-3 py-4 text-center tabular-nums"
                      style={{ color: n >= 2 ? C.text : C.faint, fontFamily: MONO }}
                      title={`${n} hospital${n === 1 ? "" : "s"} holds 20+ cases of ${c}`}
                    >
                      {n}
                    </td>
                  );
                })}
              </tr>
            </tfoot>
          </table>
        </div>
      </Panel>

      <div className="grid gap-8 lg:grid-cols-[1.3fr_minmax(0,1fr)]">
        <Panel className="p-7">
          <p className="max-w-2xl text-[16px] leading-[1.7]" style={{ color: C.muted }}>
            Each cell is one hospital&apos;s trust on one disease, at round {data.round}. Hover a cell
            to see how many cases that hospital declared. Columns marked{" "}
            <span style={{ color: C.accent }}>*</span> are the rare diagnoses, and the bottom row
            counts the <strong style={{ color: C.text }}>holders</strong> of each — the hospitals
            with at least 20 cases of it, the threshold the study fixed in advance. Only holders can
            move at all.
          </p>
          <p className="mt-4 max-w-2xl text-[16px] leading-[1.7]" style={{ color: C.muted }}>
            A holder gains 0.1 when its update agrees, and loses half its trust when it does not.
            Agreement is a blend of two checks, and how many holders there are decides which one
            counts: with several holders the hospital is judged mostly against{" "}
            <em>the others</em>, and with one or two it is judged mostly against{" "}
            <em>its own locked history</em>.
          </p>
          <p className="mt-4 max-w-2xl text-[14px] leading-[1.65]" style={{ color: C.faint }}>
            That is why this matrix is mostly near zero with a few hot cells, and it is the
            project&apos;s own finding rather than a fault. Where a disease has many holders, real
            hospitals disagree enough that trust never accumulates. Where it has one or two, the
            peer check nearly vanishes and a hospital can climb by agreeing with itself — which is
            exactly the weakness the attestation proposal exists to address.
          </p>
        </Panel>

        <Plate
          name="neurons"
          alt="Fluorescence micrograph of a radiating cluster of neurons"
          caption="Trust is held per disease, not per hospital — a grid of small, local judgements rather than one score, which is why a hospital can be authoritative on one column and ignored on the next."
        />
      </div>
    </div>
  );
}

function Rounds({ user }: Props) {
  const [rounds, setRounds] = useState<Round[] | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  useEffect(() => {
    api.rounds().then(setRounds).catch(() => setRounds([]));
  }, []);

  if (!rounds) return <Spinner label="loading" />;
  if (!rounds.length)
    return <Empty title="No rounds yet" body="Every federated round run on this system will be listed here." photo="servers" />;

  return (
    <div className="grid gap-7">
      <SectionHead eyebrow="Administrator" title="Round history" body="Open a round to see how the say was divided that time." />
      <div className="grid gap-4">
        {rounds.map((r) => (
          <div key={r.round}>
            <button type="button" onClick={() => setOpen(open === r.round ? null : r.round)} className="w-full text-left">
              <Panel className="p-6 transition hover:border-[#cfc7b8]">
                <div className="flex flex-wrap items-baseline justify-between gap-3">
                  <p className="text-[17px]" style={{ fontFamily: DISPLAY, fontWeight: 600 }}>
                    Round {r.round}
                    <span
                      className="ml-3 rounded px-1.5 py-0.5 text-[11px] uppercase tracking-[0.1em]"
                      style={{ background: C.accentSoft, color: C.accent, fontFamily: MONO }}
                    >
                      {r.rule}
                    </span>
                  </p>
                  <p className="text-[13px] tabular-nums" style={{ color: C.muted, fontFamily: MONO }}>
                    {r.n_hospitals} hospitals · balanced {r.metrics?.available === false ? "—" : pct(r.metrics.balanced_accuracy)} ·
                    rare recall {r.metrics?.available === false ? "—" : pct(r.metrics.rare_recall)}
                  </p>
                </div>
              </Panel>
            </button>
            {open === r.round && (
              <div className="mt-4">
                <RoundResult round={r} highlight={user.hospital_id} />
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

export function AdminTabs(props: Props): TabDef[] {
  const clinic = ClinicTabs(props);
  return [
    { id: "overview", label: "Overview", render: () => <Overview {...props} /> },
    { id: "who", label: "Hospitals", render: () => <Directory /> },
    { id: "trust", label: "Trust matrix", render: () => <TrustMatrix /> },
    { id: "rounds", label: "Rounds", render: () => <Rounds {...props} /> },
    { id: "diagnose", label: "Diagnose", render: clinic[0].render },
    { id: "activity", label: "All activity", render: clinic[1].render },
  ];
}
