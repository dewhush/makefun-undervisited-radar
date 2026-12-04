import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

// Undervisited Radar: rank games under 25,000 visits by whether a 30-day
// projection of their daily visits carries them to 100,000. Reads each
// /input/<id>.in snapshot, writes /output/<id>.out as {"ranked":[...]}.
// Deterministic: no randomness, ties broken by id. Empty list when nothing
// projects to 100k (the only passing answer in a week with no breakouts).
const IN = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUT = process.env.MAKEFUN_OUTPUT_DIR || "/output";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

const mean = (a: number[]) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);
const clip = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : 0);

// Least-squares slope of log(daily+1) over the last n days: per-day growth.
function logSlope(daily: number[], n: number): number {
  const d = daily.slice(-n);
  if (d.length < 2) return 0;
  const ys = d.map((v) => Math.log(v + 1));
  const xm = (d.length - 1) / 2;
  const ym = mean(ys);
  let num2 = 0;
  let den = 0;
  for (let i = 0; i < d.length; i++) {
    num2 += (i - xm) * (ys[i] - ym);
    den += (i - xm) * (i - xm);
  }
  return den ? num2 / den : 0;
}

function forecast(games: Game[]): string[] {
  if (!games.length) return [];
  // Platform drift from every game (established included): last 7 vs first 7.
  let first = 0;
  let last = 0;
  for (const g of games) {
    const d = g.daily_visits || [];
    first += mean(d.slice(0, 7));
    last += mean(d.slice(-7));
  }
  const drift = first > 0 ? clip(last / first - 1, -0.5, 0.5) : 0;
  const driftDaily = clip(Math.pow(1 + drift, 1 / 7) - 1, -0.05, 0.05);

  const elig = games.filter((g) => num(g.visits) < 25000 && typeof g.id === "string" && g.id.length > 0);
  // Staying-power scales from this snapshot's eligible field.
  const favRates = elig.map((g) => num(g.favorites) / Math.max(1, num(g.visits))).sort((a, b) => a - b);
  const sessions = elig.map((g) => num(g.avg_session_min)).sort((a, b) => a - b);
  const pct = (sorted: number[], v: number) => {
    if (!sorted.length) return 0.5;
    let lo = 0;
    let hi = sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sorted[mid] <= v) lo = mid + 1;
      else hi = mid;
    }
    return lo / sorted.length;
  };

  const scored: { id: string; proj: number; score: number }[] = [];
  for (const g of elig) {
    const daily = (g.daily_visits || []).map((v) => Math.max(0, num(v)));
    if (!daily.length) continue;
    const recent = mean(daily.slice(-3));
    const total14 = daily.reduce((s, v) => s + v, 0);
    const peak = Math.max(...daily);
    // One-day spike that already faded: peak dominates and today is far below it.
    const spikeFade = total14 > 0 && peak / total14 > 0.45 && daily[daily.length - 1] < 0.5 * peak;
    let gRate = clip(Math.exp(logSlope(daily, 7)) - 1, -0.25, 0.6);
    if (spikeFade) gRate = Math.min(gRate, 0);
    // Staying power nudges growth: strong favorites/session sustain, weak fade.
    const stay = 0.5 * pct(favRates, num(g.favorites) / Math.max(1, num(g.visits))) + 0.5 * pct(sessions, num(g.avg_session_min));
    gRate = clip(gRate + (stay - 0.5) * 0.06, -0.25, 0.6);
    // Project 30 days: growth decays halfway to platform drift, level mean-reverts after a spike.
    let level = recent;
    let added = 0;
    for (let t = 0; t < 30; t++) {
      const gt = driftDaily + (gRate - driftDaily) * Math.pow(0.92, t);
      level = Math.max(0, level * (1 + gt));
      added += level;
    }
    const proj = num(g.visits) + added;
    scored.push({ id: g.id, proj, score: proj * (0.9 + 0.2 * stay) });
  }
  scored.sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : 1));
  // Only games projected to clear 100k; nothing projected means empty list.
  return scored.filter((s) => s.proj >= 100000).slice(0, 10).map((s) => s.id);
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
