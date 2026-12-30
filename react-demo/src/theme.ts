// Shared palette — light / white theme.
export const C = {
  bg: '#ffffff',
  text: '#1f2329',
  muted: '#656b76',
  grid: '#eceef1',
  axis: '#cdd1d8',
  accent: '#6741d9', // deep lilac (readable on white)
  blue: '#3b82f6',
  green: '#2f9e44', // P&L profit / savings
  red: '#e03131', //   P&L loss / extra cost
  yellow: '#e0a92e',
  grey: '#9aa1ab', // optimised grid area
  naive: '#5c636e', // naïve dashed line
}

export const eur = (n: number) => '€' + Math.round(n).toLocaleString('en-US')

export const mono = "'JetBrains Mono', ui-monospace, monospace"

// Tooltip box of all charts.
export const TIP = {
  background: '#ffffff', border: `1px solid ${C.axis}`, borderRadius: 4,
  fontFamily: mono, fontSize: 12, boxShadow: '0 1px 6px rgba(20,23,28,0.10)',
}

// Runs of slots in which the process is on: first and last slot of each run.
export function segments(on: number[]) {
  const segs: { s: number; e: number }[] = []
  on.forEach((v, i) => {
    if (!v) return
    if (i > 0 && on[i - 1]) segs[segs.length - 1].e = i
    else segs.push({ s: i, e: i })
  })
  return segs
}
