"use client";

import { motion } from "framer-motion";
import { useEffect, useState } from "react";
import { api, type Directory as Dir, type HospitalEntry } from "@/lib/console-api";
import { C, DISPLAY, Empty, Eyebrow, Meter, MONO, Panel, Plate, SectionHead, Spinner } from "./Shell";

/* Who the hospitals are. The point of this screen is the provenance column: a claim a
   source makes and a claim we worked out are different things, and an examiner will ask
   which is which. */

const PROV_COLOUR: Record<string, string> = {
  stated: C.good,
  counted: C.accent,
  "not stated": C.warn,
};

function Tag({ kind }: { kind: string }) {
  const colour = PROV_COLOUR[kind] ?? C.faint;
  return (
    <span
      className="whitespace-nowrap rounded px-1.5 py-0.5 text-[11px] uppercase tracking-[0.08em]"
      style={{ background: `${colour}18`, color: colour, fontFamily: MONO }}
    >
      {kind}
    </span>
  );
}

function Where({ h }: { h: HospitalEntry }) {
  const p = h.profile;
  const place = [p.city, p.country].filter(Boolean).join(", ");
  if (!p.institution) {
    return (
      <span style={{ color: C.warn }}>
        not stated <Tag kind="not stated" />
      </span>
    );
  }
  return (
    <>
      <span style={{ color: C.text }}>{p.institution}</span>
      {place && (
        <span style={{ color: C.muted }}>
          {" "}
          · {place}
        </span>
      )}
    </>
  );
}

export function HospitalCard({ h, threshold }: { h: HospitalEntry; threshold: number }) {
  const p = h.profile;
  const foreign = p.modality && p.modality !== "dermoscopy";
  return (
    <Panel className="p-7" glow={!!foreign}>
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <Eyebrow colour={C.accent}>{p.code ?? "unknown source"}</Eyebrow>
          <h3
            className="mt-3 text-[26px] leading-tight tracking-[-0.025em]"
            style={{ fontFamily: DISPLAY, fontWeight: 600 }}
          >
            {h.display}
          </h3>
          <p className="mt-2 text-[15px]" style={{ color: C.muted }}>
            {[p.department, p.city, p.country].filter(Boolean).join(" · ") || "location not stated"}
          </p>
        </div>
        <div className="text-right">
          <p className="text-[30px] leading-none tabular-nums" style={{ fontFamily: DISPLAY, fontWeight: 600 }}>
            {h.n_images.toLocaleString()}
          </p>
          <p className="mt-1 text-[13px]" style={{ color: C.faint, fontFamily: MONO }}>
            cases held
          </p>
        </div>
      </div>

      {foreign && (
        <p
          className="mt-5 rounded-lg px-4 py-3 text-[14px] leading-[1.6]"
          style={{ background: C.panel, color: C.youDeep, border: `1px solid ${C.you}44` }}
        >
          <strong>Different imaging modality — {p.modality}.</strong> Every other hospital here
          sends dermoscopy. This one sends ordinary clinical photographs, so it is a genuine
          domain shift and is marked as one wherever it appears.
        </p>
      )}

      {p.note && (
        <p className="mt-5 max-w-2xl text-[15px] leading-[1.65]" style={{ color: C.muted }}>
          {p.note}
        </p>
      )}

      <div className="mt-6 grid gap-4 border-t pt-5 sm:grid-cols-2" style={{ borderColor: C.line }}>
        <div>
          <Eyebrow>Source</Eyebrow>
          <p className="mt-2 text-[14px]" style={{ color: C.muted }}>
            {p.source_dataset}
            {p.images_in_source ? ` · ${p.images_in_source.toLocaleString()} images in the source dataset` : ""}
            {p.centre !== null && p.centre !== undefined ? ` · Fed-ISIC2019 centre ${p.centre}` : ""}
          </p>
        </div>
        <div>
          <Eyebrow>Holder of (≥ {threshold} cases)</Eyebrow>
          <p className="mt-2 text-[14px]" style={{ color: h.holder_of.length ? C.text : C.warn }}>
            {h.holder_of.length ? h.holder_of.join(", ") : "nothing — it cannot earn trust on any disease"}
          </p>
        </div>
      </div>

      <div className="mt-5 flex flex-wrap gap-x-5 gap-y-2 border-t pt-5" style={{ borderColor: C.line }}>
        {Object.entries(h.provenance).map(([field, kind]) => (
          <span key={field} className="flex items-center gap-2 text-[13px]" style={{ color: C.muted }}>
            {field.replace(/_/g, " ")} <Tag kind={kind} />
          </span>
        ))}
      </div>
    </Panel>
  );
}

export function Directory() {
  const [data, setData] = useState<Dir | null>(null);
  useEffect(() => {
    api.hospitals().then(setData).catch(() => setData(null));
  }, []);

  if (!data) return <Spinner label="loading" />;
  if (!data.hospitals.length)
    return <Empty title="No hospitals yet" body="Seed or upload some data first." photo="servers" />;

  const rare = new Set(data.rare_classes);
  const india = data.hospitals.find((h) => h.profile.country === "India");

  return (
    <div className="grid gap-9">
      <SectionHead
        eyebrow="Administrator"
        title="Who these hospitals are"
        body="Six of them are the real centres of Fed-ISIC2019. Each claim below is tagged with where it comes from: stated by a source, counted by us, or not stated by anyone."
      />

      <Panel className="overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[54rem] text-left text-[15px]">
            <thead>
              <tr
                className="border-b text-[12px] uppercase tracking-[0.12em]"
                style={{ borderColor: C.line, color: C.faint }}
              >
                {["Hospital", "Source", "Where", "Modality", "Cases", "Holder of"].map((h) => (
                  <th key={h} className="px-5 py-4 font-medium" style={{ fontFamily: MONO }}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.hospitals.map((h, i) => (
                <motion.tr
                  key={h.id}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={{ delay: i * 0.04 }}
                  className="border-b last:border-0"
                  style={{ borderColor: C.line }}
                >
                  <td className="px-5 py-4">
                    <span style={{ color: C.text }}>{h.name}</span>
                    <span className="block text-[13px]" style={{ color: C.faint, fontFamily: MONO }}>
                      {h.profile.code}
                    </span>
                  </td>
                  <td className="px-5 py-4 text-[14px]" style={{ color: C.muted }}>
                    {h.profile.source_dataset}
                  </td>
                  <td className="px-5 py-4 text-[14px]">
                    <Where h={h} />
                  </td>
                  <td
                    className="px-5 py-4 text-[14px]"
                    style={{ color: h.profile.modality === "dermoscopy" ? C.muted : C.youDeep }}
                  >
                    {h.profile.modality}
                  </td>
                  <td className="px-5 py-4 tabular-nums" style={{ fontFamily: MONO }}>
                    {h.n_images.toLocaleString()}
                  </td>
                  <td className="px-5 py-4 text-[14px]">
                    {h.holder_of.length ? (
                      <span style={{ color: C.muted }}>
                        {h.holder_of.filter((c) => rare.has(c)).length > 0 && (
                          <strong style={{ color: C.accent }}>
                            {h.holder_of.filter((c) => rare.has(c)).join(", ")}
                            {h.holder_of.length > h.holder_of.filter((c) => rare.has(c)).length ? " · " : ""}
                          </strong>
                        )}
                        {h.holder_of.filter((c) => !rare.has(c)).join(", ")}
                      </span>
                    ) : (
                      <span style={{ color: C.warn }}>nothing</span>
                    )}
                  </td>
                </motion.tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <div className="grid gap-7">
        {data.hospitals.map((h) => (
          <HospitalCard key={h.id} h={h} threshold={data.holder_threshold} />
        ))}
      </div>

      {india && (
        <div className="grid gap-8 lg:grid-cols-[1.35fr_minmax(0,1fr)]">
          <Panel className="p-7">
            <Eyebrow colour={C.you}>What India costs in translation</Eyebrow>
            <p className="mt-4 max-w-2xl text-[16px] leading-[1.7]" style={{ color: C.muted }}>
              DermaCon-IN has <strong style={{ color: C.text }}>5,450</strong> photographs.{" "}
              <strong style={{ color: C.text }}>{india.n_images}</strong> of them could be placed
              in the eight ISIC classes without a clinical judgement call — about one in ninety.
              Everything else is a disease the ISIC taxonomy has no box for, which is the finding,
              not an accident of our filtering.
            </p>
            <p className="mt-4 text-[14px] leading-[1.65]" style={{ color: C.faint }}>
              These are the diagnoses we deliberately left out, and why. Several are traps — a name
              that reads like an ISIC class and is a different disease.
            </p>
            <ul className="mt-4 grid gap-2.5">
              {Object.entries(data.excluded_from_india).map(([name, why]) => (
                <li key={name} className="text-[14px] leading-[1.55]">
                  <span style={{ color: C.text }}>{name}</span>
                  <span style={{ color: C.muted }}> — {why}</span>
                </li>
              ))}
            </ul>
          </Panel>
          <Plate
            name="dermoscopy"
            alt="A dermoscopic photograph of a pigmented skin lesion"
            ratio="4 / 3"
            caption="Every other hospital sends an image like this one, taken through a dermatoscope. The Indian centre sends ordinary clinical photographs of whole body sites. The model was never shown one during training."
          />
        </div>
      )}

      <Panel className="p-7">
        <Eyebrow>Class mix, hospital by hospital</Eyebrow>
        <div className="mt-6 grid gap-7">
          {data.classes.map((cls) => {
            const total = Math.max(1, ...data.hospitals.map((h) => h.counts[cls] ?? 0));
            return (
              <div key={cls}>
                <p className="text-[15px]">
                  {cls}
                  {rare.has(cls) && (
                    <span
                      className="ml-2.5 rounded px-1.5 py-0.5 text-[11px] uppercase tracking-[0.1em]"
                      style={{ background: C.accentSoft, color: C.accent, fontFamily: MONO }}
                    >
                      rare
                    </span>
                  )}
                </p>
                <div className="mt-2.5 grid gap-2">
                  {data.hospitals.map((h) => {
                    const n = h.counts[cls] ?? 0;
                    return (
                      <div key={h.id} className="flex items-center gap-3">
                        <span
                          className="w-28 shrink-0 truncate text-[13px]"
                          style={{ color: C.faint, fontFamily: MONO }}
                        >
                          {h.profile.code}
                        </span>
                        <div className="flex-1">
                          <Meter
                            value={n / total}
                            height={7}
                            colour={n > data.holder_threshold ? C.data : C.dataSoft}
                          />
                        </div>
                        <span
                          className="w-14 shrink-0 text-right text-[13px] tabular-nums"
                          style={{ color: n ? C.muted : C.faint, fontFamily: MONO }}
                        >
                          {n.toLocaleString()}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
        <p className="mt-7 border-t pt-5 text-[14px] leading-[1.65]" style={{ color: C.muted }}>
          A solid bar means that hospital clears the {data.holder_threshold}-case holder threshold
          for that disease and can earn trust on it. A pale one means it holds cases but not
          enough to count.
        </p>
      </Panel>
    </div>
  );
}

/** The signed-in hospital's own profile, for the hospital role. */
export function MyHospital({ hospitalId }: { hospitalId: number | null }) {
  const [data, setData] = useState<Dir | null>(null);
  useEffect(() => {
    api.hospitals().then(setData).catch(() => setData(null));
  }, []);

  if (!data) return <Spinner label="loading" />;
  const mine = data.hospitals.find((h) => h.id === hospitalId);
  if (!mine)
    return (
      <Empty
        title="Nothing recorded for this hospital yet"
        body="Upload a batch of labelled cases and your profile will fill in."
        photo="dermatoscope"
      />
    );

  const rare = new Set(data.rare_classes);
  return (
    <div className="grid gap-9">
      <SectionHead
        eyebrow="Your hospital"
        title={mine.display}
        body="What this centre is, what it holds, and which diseases it can earn a say on."
      />
      <HospitalCard h={mine} threshold={data.holder_threshold} />

      <Panel className="p-7">
        <Eyebrow>Everything you hold</Eyebrow>
        <div className="mt-6 grid gap-4">
          {data.classes.map((cls) => {
            const n = mine.counts[cls] ?? 0;
            const holder = n > data.holder_threshold - 1;
            return (
              <div key={cls}>
                <div className="flex items-baseline justify-between gap-3">
                  <span className="text-[15px]" style={{ color: n ? C.text : C.faint }}>
                    {cls}
                    {rare.has(cls) && (
                      <span
                        className="ml-2.5 rounded px-1.5 py-0.5 text-[11px] uppercase tracking-[0.1em]"
                        style={{ background: C.accentSoft, color: C.accent, fontFamily: MONO }}
                      >
                        rare
                      </span>
                    )}
                  </span>
                  <span className="text-[13px] tabular-nums" style={{ color: C.muted, fontFamily: MONO }}>
                    {n.toLocaleString()} {holder ? "· holder" : "· below the threshold"}
                  </span>
                </div>
                <div className="mt-2">
                  <Meter
                    value={Math.min(1, n / (data.holder_threshold * 3))}
                    reference={1 / 3}
                    height={8}
                    colour={holder ? C.data : C.dataSoft}
                  />
                </div>
              </div>
            );
          })}
        </div>
        <p className="mt-7 border-t pt-5 text-[14px] leading-[1.65]" style={{ color: C.muted }}>
          The dark line sits at {data.holder_threshold} cases — the holder threshold. Left of it,
          a disease earns you nothing however honest you are.
        </p>
      </Panel>
    </div>
  );
}
