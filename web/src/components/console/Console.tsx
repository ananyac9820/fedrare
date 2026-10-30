"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { api, getToken, setToken, type Role, type Status, type User } from "@/lib/console-api";
import { Button, C, DISPLAY, MONO, Paper, Spinner } from "./Shell";
import { Login } from "./Login";
import { HospitalTabs } from "./Hospital";
import { ClinicTabs } from "./Clinic";
import { AdminTabs } from "./Admin";

export interface TabDef {
  id: string;
  label: string;
  render: () => React.ReactNode;
}

const ROLE_COLOUR: Record<Role, string> = {
  hospital: C.data,
  clinic: C.cyan,
  admin: C.you,
};

export function Console() {
  const [user, setUser] = useState<User | null>(null);
  const [checking, setChecking] = useState(true);
  const [status, setStatus] = useState<Status | null>(null);
  const [tab, setTab] = useState(0);
  const [offline, setOffline] = useState(false);

  // Resume a session if one is in this browser; otherwise show the sign-in screen.
  useEffect(() => {
    let alive = true;
    // State is only ever set from a settled promise here: the React Compiler rule (rightly)
    // rejects a setState that runs synchronously on an effect's own path.
    if (!getToken()) {
      Promise.resolve().then(() => {
        if (alive) setChecking(false);
      });
      return () => {
        alive = false;
      };
    }
    api
      .me()
      .then((u) => {
        if (alive) setUser(u);
      })
      .catch(() => {
        setToken(null);
      })
      .finally(() => {
        if (alive) setChecking(false);
      });
    return () => {
      alive = false;
    };
  }, []);

  const refresh = useCallback(() => {
    api
      .status()
      .then((s) => {
        setStatus(s);
        setOffline(false);
      })
      .catch(() => setOffline(true));
  }, []);

  useEffect(() => {
    if (user) refresh();
  }, [user, refresh]);

  if (checking) {
    return (
      <div className="flex min-h-dvh items-center justify-center" style={{ background: C.bg }}>
        <Spinner label="restoring session" />
      </div>
    );
  }

  if (!user) return <Login onSignedIn={setUser} />;

  const tabs: TabDef[] =
    user.role === "hospital"
      ? HospitalTabs({ user, status, refresh })
      : user.role === "clinic"
        ? ClinicTabs({ user, status, refresh })
        : AdminTabs({ user, status, refresh });

  const safeTab = Math.min(tab, tabs.length - 1);
  const accent = ROLE_COLOUR[user.role];

  return (
    <div className="relative min-h-dvh overflow-x-hidden" style={{ background: C.bg, color: C.text }}>
      <Paper />

      <header className="sticky top-0 z-30" style={{ background: C.panel, borderBottom: `1px solid ${C.line}` }}>
        <div aria-hidden style={{ height: 3, background: accent }} />

        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-5 gap-y-3 px-5 py-4 sm:px-8">
          <Link href="/" className="text-[20px] tracking-[-0.03em]" style={{ fontFamily: DISPLAY, fontWeight: 700, color: C.text }}>
            earn
            <span style={{ color: accent }}>.</span>
            <span className="ml-3 hidden text-[11px] uppercase tracking-[0.2em] sm:inline" style={{ color: C.faint, fontFamily: MONO }}>
              console
            </span>
          </Link>

          <div className="ml-auto flex items-center gap-4">
            {offline && (
              <span className="text-[12px] uppercase tracking-[0.14em]" style={{ color: C.bad, fontFamily: MONO }}>
                server unreachable
              </span>
            )}
            <div className="text-right">
              <p className="hidden text-[14px] font-semibold leading-tight sm:block" style={{ color: C.text }}>
                {user.display_name}
              </p>
              <p
                className="flex items-center justify-end gap-1.5 text-[12px] uppercase tracking-[0.14em] sm:mt-0.5"
                style={{ color: C.muted, fontFamily: MONO }}
              >
                <span aria-hidden className="h-2 w-2 rounded-full" style={{ background: accent }} />
                {user.role}
              </p>
            </div>
            <Button
              variant="ghost"
              onClick={async () => {
                await api.logout();
                setUser(null);
                setTab(0);
              }}
            >
              Sign out
            </Button>
          </div>
        </div>

        <nav className="mx-auto max-w-7xl px-5 sm:px-8" aria-label="Console sections">
          <div className="no-scrollbar -mb-px flex gap-7 overflow-x-auto">
            {tabs.map((t, i) => {
              const active = i === safeTab;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setTab(i)}
                  aria-current={active ? "page" : undefined}
                  className="relative shrink-0 pb-3.5 pt-1 text-[15px] transition"
                  style={{ color: active ? C.text : C.muted, fontWeight: active ? 600 : 500 }}
                >
                  {t.label}
                  {active && (
                    <motion.span
                      layoutId="console-tab"
                      className="absolute inset-x-0 bottom-0 h-[2px]"
                      style={{ background: accent }}
                      transition={{ type: "spring", stiffness: 380, damping: 30 }}
                    />
                  )}
                </button>
              );
            })}
          </div>
        </nav>
      </header>

      <main className="relative z-10 mx-auto max-w-7xl px-5 py-10 sm:px-8 sm:py-12">
        <AnimatePresence mode="popLayout" initial={false}>
          <motion.div
            key={tabs[safeTab]?.id ?? "empty"}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
          >
            {tabs[safeTab]?.render()}
          </motion.div>
        </AnimatePresence>
      </main>

      <footer className="relative z-10 mt-6 border-t" style={{ borderColor: C.line }}>
        <div className="mx-auto max-w-7xl px-5 py-8 sm:px-8">
          <p className="text-[13px] leading-relaxed" style={{ color: C.faint }}>
            Sandbox system. Anything trained here is kept apart from the published study, which stays
            read-only.{" "}
            <Link href="/" className="underline underline-offset-4" style={{ color: C.muted }}>
              Back to the research site
            </Link>
          </p>
          <p className="mt-2 text-[12px]" style={{ color: C.faint, fontFamily: MONO }}>
            Photographs from Wikimedia Commons under CC0, CC BY and CC BY-SA — credited beneath each plate.
          </p>
        </div>
      </footer>
    </div>
  );
}
