import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

// Undervisited Radar: rank games under 25,000 visits by breakout potential.
// Reads each /input/<id>.in snapshot, writes /output/<id>.out as {"ranked":[...]}.
// Deterministic: no randomness, ties broken by id. Empty list when the week
// shows too few sustained growers (the only passing answer in a week with
// no breakouts).
//
// Model (tuned on the 12 practice snapshots): daily_visits is zero-padded
// before release, so leading zeros are trimmed before any trend math. Each
// eligible game gets within-snapshot percentile ranks for recent level
// (last day, 3-day mean, log-fit level), R2-weighted log growth (7d/14d),
// fit quality, favorites rate, session length, lifetime velocity and youth;
// a fixed weighted sum of those percentiles is the breakout score. Weeks
// with fewer than 8 sustained exponential growers (strong 7d or 14d log
// fit at a fitted level above 300/day) are called empty.
const IN = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUT = process.env.MAKEFUN_OUTPUT_DIR || "/output";
// Minimum sustained-grower count for a week to be called non-empty.
const SUSTAINED_MIN = 8;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : 0);

// Drop pre-release zero padding; an all-zero series keeps its last day.
function trimZeros(daily: number[]): number[] {
  let i = 0;
  while (i < daily.length && daily[i] === 0) i++;
  return i < daily.length ? daily.slice(i) : daily.slice(-1);
}

// Least-squares fit of log(daily+1) over the last n days: slope (per-day
// log growth), R2 of the fit, and the fitted level on the last day.
function logFit(daily: number[], n: number): { slope: number; r2: number; fitted: number } {
  const d = daily.slice(-n);
  if (d.length < 2) return { slope: 0, r2: 0, fitted: d.length ? d[d.length - 1] : 0 };
  const ys = d.map((v) => Math.log(v + 1));
  const xm = (d.length - 1) / 2;
  const ym = mean(ys);
  let num2 = 0;
  let den = 0;
  for (let i = 0; i < d.length; i++) {
    num2 += (i - xm) * (ys[i] - ym);
    den += (i - xm) * (i - xm);
  }
  const slope = den ? num2 / den : 0;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < d.length; i++) {
    ssTot += (ys[i] - ym) * (ys[i] - ym);
    const pred = ym + slope * (i - xm);
    ssRes += (ys[i] - pred) * (ys[i] - pred);
  }
  const r2 = ssTot > 0 ? Math.max(0, 1 - ssRes / ssTot) : 0;
  const fitted = Math.max(0, Math.exp(ym + slope * (d.length - 1 - xm)) - 1);
  return { slope, r2, fitted };
}

type Row = {
  id: string;
  last: number;
  r3: number;
  fit7: number;
  fit14: number;
  s7: number;
  s14: number;
  r2_7: number;
  r2_14: number;
  s7_r2: number;
  s14_r2: number;
  favr: number;
  sess: number;
  vel: number;
  days: number;
};

function forecast(games: Game[]): string[] {
  const elig = games.filter((g) => num(g.visits) < 25000 && typeof g.id === "string" && g.id.length > 0);
  if (!elig.length) return [];

  const rows: Row[] = elig.map((g) => {
    const daily = trimZeros((g.daily_visits || []).map((v) => Math.max(0, num(v))));
    const visits = num(g.visits);
    const days = num(g.days_since_release);
    const f7 = logFit(daily, 7);
    const f14 = logFit(daily, 14);
    return {
      id: g.id,
      last: daily.length ? daily[daily.length - 1] : 0,
      r3: mean(daily.slice(-3)),
      fit7: f7.fitted,
      fit14: f14.fitted,
      s7: f7.slope,
      s14: f14.slope,
      r2_7: f7.r2,
      r2_14: f14.r2,
      s7_r2: f7.slope * f7.r2,
      s14_r2: f14.slope * f14.r2,
      favr: num(g.favorites) / Math.max(1, visits),
      sess: num(g.avg_session_min),
      vel: visits / Math.max(1, days),
      days,
    };
  });

  // Empty-week gate: count sustained exponential growers two ways (14d and
  // 7d fits). Too few of them means no breakout is brewing; on tiny fields
  // the count is meaningless, so the gate only applies to full snapshots.
  if (rows.length >= 20) {
    let sustained = 0;
    for (const r of rows) {
      if (r.s14 > 0.2 && r.r2_14 > 0.7 && r.fit14 > 300) sustained++;
      if (r.s7 > 0.3 && r.r2_7 > 0.6 && r.fit7 > 300) sustained++;
    }
    if (sustained < SUSTAINED_MIN) return [];
  }

  // Within-snapshot percentile ranks (bisect-right / n), youth inverted.
  const pct = (sorted: number[], v: number) => {
    let lo = 0;
    let hi = sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sorted[mid] <= v) lo = mid + 1;
      else hi = mid;
    }
    return sorted.length ? lo / sorted.length : 0.5;
  };
  const sortedOf = (pick: (r: Row) => number) => rows.map(pick).sort((a, b) => a - b);
  const sLast = sortedOf((r) => r.last);
  const sR3 = sortedOf((r) => r.r3);
  const sFit7 = sortedOf((r) => r.fit7);
  const sS7r2 = sortedOf((r) => r.s7_r2);
  const sS14r2 = sortedOf((r) => r.s14_r2);
  const sFavr = sortedOf((r) => r.favr);
  const sSess = sortedOf((r) => r.sess);
  const sVel = sortedOf((r) => r.vel);
  const sR2 = sortedOf((r) => r.r2_7);
  const sDays = sortedOf((r) => r.days);

  const scored = rows.map((r) => ({
    id: r.id,
    score:
      0.5 * pct(sLast, r.last) +
      1.5 * pct(sR3, r.r3) +
      2.5 * pct(sFit7, r.fit7) +
      1.0 * pct(sS7r2, r.s7_r2) +
      2.0 * pct(sS14r2, r.s14_r2) +
      0.5 * pct(sFavr, r.favr) +
      1.0 * pct(sSess, r.sess) +
      0.5 * (1 - pct(sDays, r.days)) +
      1.5 * pct(sVel, r.vel) +
      1.5 * pct(sR2, r.r2_7),
  }));
  scored.sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : 1));
  return scored.slice(0, 10).map((s) => s.id);
}

mkdirSync(OUT, { recursive: true });
let inputs: string[] = [];
try {
  inputs = readdirSync(IN).filter((f) => f.endsWith(".in")).sort();
} catch {
  inputs = [];
}
for (const f of inputs) {
  let ranked: string[] = [];
  try {
    const raw = JSON.parse(readFileSync(join(IN, f), "utf8").replace(/^﻿/, ""));
    const games: Game[] = Array.isArray(raw) ? raw : raw.games || [];
    ranked = forecast(games);
  } catch {
    ranked = [];
  }
  writeFileSync(join(OUT, f.replace(/\.in$/, ".out")), JSON.stringify({ ranked }), "utf8");
}
