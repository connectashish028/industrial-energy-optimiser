import { useState } from 'react'
import {
  Area, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, LineChart, ReferenceArea,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import flex from '../data/flex.json'
import { C, TIP, eur, mono, segments } from '../theme'

type DayId = keyof typeof flex.chart_days
const DAYS: { id: DayId; label: string }[] = [
  { id: 'median', label: 'Median day' }, { id: 'best', label: 'Best day' }, { id: 'worst', label: 'Worst day' },
]
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const byMonth = MONTHS.map((month, i) => ({
  month,
  saving: flex.daily.filter((d) => Number(d.date.slice(5, 7)) === i + 1)
    .reduce((sum, d) => sum + d.with_battery, 0),
}))
const tick = { fill: C.muted, fontSize: 11, fontFamily: mono }

export default function StoredResult() {
  const [id, setId] = useState<DayId>('median')
  const day = flex.chart_days[id]
  const rows = day.time.map((time, i) => ({
    time, plan: day.grid_plan[i], reference: day.grid_reference[i],
    price: day.price[i], forecast: day.forecast[i],
  }))

  return (
    <>
      <div className="cards">
        <div className="card hl">
          <div className="k">Process and battery</div>
          <div className="v">{flex.with_battery.saving_pct}% saved</div>
          <div className="d">{eur(flex.with_battery.saving_eur_year)} per year, after battery wear</div>
        </div>
        <div className="card">
          <div className="k">Process only</div>
          <div className="v">{flex.process_only.saving_pct}% saved</div>
          <div className="d">{eur(flex.process_only.saving_eur_year)} per year, no battery</div>
        </div>
        <div className="card">
          <div className="k">Highest grid power</div>
          <div className="v">{flex.with_battery.grid_peak_mw} MW</div>
          <div className="d">the fixed day shift also needs {flex.reference.grid_peak_mw} MW</div>
        </div>
      </div>
      <p className="caption">
        {flex.days} days of 2026. Each day the plan uses the price forecast, and the site then pays the real
        price. The savings compare with a fixed day shift from 08:00 and an idle battery.
      </p>

      <h2>Saving per month</h2>
      <div className="chart-wrap">
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={byMonth} margin={{ top: 10, right: 16, bottom: 4, left: 4 }}>
            <CartesianGrid stroke={C.grid} vertical={false} />
            <XAxis dataKey="month" tick={tick} stroke={C.axis} />
            <YAxis tick={tick} stroke={C.axis} tickFormatter={(v: number) => `€${v / 1000}k`} />
            <Tooltip contentStyle={TIP} formatter={(v) => eur(Number(v))} />
            <Bar dataKey="saving" name="Saved" fill={C.accent} maxBarSize={24} radius={[4, 4, 0, 0]}
              isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p className="caption">
        Process and battery. No result for {flex.skipped_days.join(', ')}, because prices or forecasts are missing.
      </p>

      <h2>One day in detail: {day.date}, {eur(Math.abs(day.saving))} {day.saving < 0 ? 'lost' : 'saved'}</h2>
      <div className="chips">
        {DAYS.map((d) => (
          <button key={d.id} className={`chip${id === d.id ? ' active' : ''}`} aria-pressed={id === d.id}
            onClick={() => setId(d.id)}>{d.label}</button>
        ))}
      </div>
      <div className="chart-wrap">
        <ResponsiveContainer width="100%" height={250}>
          <ComposedChart data={rows} margin={{ top: 10, right: 16, bottom: 4, left: 4 }}>
            <CartesianGrid stroke={C.grid} vertical={false} />
            <XAxis dataKey="time" tick={tick} stroke={C.axis} interval={15} />
            <YAxis tick={tick} stroke={C.axis} domain={[0, 16]} ticks={[0, 4, 8, 12, 16]}
              label={{ value: 'MW', angle: -90, position: 'insideLeft', fill: C.muted, fontSize: 11 }} />
            {segments(day.process_on).map((s) => (
              <ReferenceArea key={s.s} x1={day.time[s.s]} x2={day.time[Math.min(s.e + 1, day.time.length - 1)]} fill={C.green} fillOpacity={0.14} />
            ))}
            <Area dataKey="plan" name="Grid power, plan" type="stepAfter" stroke={C.accent} strokeWidth={2}
              fill={C.accent} fillOpacity={0.1} isAnimationActive={false} />
            <Line dataKey="reference" name="Grid power, fixed day shift" type="stepAfter" stroke={C.naive}
              strokeWidth={2} strokeDasharray="4 3" dot={false} isAnimationActive={false} />
            <Tooltip contentStyle={TIP} formatter={(v) => `${v} MW`} />
            <Legend wrapperStyle={{ fontSize: 12, fontFamily: mono }} />
          </ComposedChart>
        </ResponsiveContainer>
        <ResponsiveContainer width="100%" height={210}>
          <LineChart data={rows} margin={{ top: 16, right: 16, bottom: 4, left: 4 }}>
            <CartesianGrid stroke={C.grid} vertical={false} />
            <XAxis dataKey="time" tick={tick} stroke={C.axis} interval={15} />
            <YAxis tick={tick} stroke={C.axis}
              label={{ value: '€/MWh', angle: -90, position: 'insideLeft', fill: C.muted, fontSize: 11 }} />
            <Line dataKey="forecast" name="Price forecast" type="stepAfter" stroke={C.accent} strokeWidth={2}
              dot={false} isAnimationActive={false} />
            <Line dataKey="price" name="Real price" type="stepAfter" stroke={C.naive} strokeWidth={2}
              dot={false} isAnimationActive={false} />
            <Tooltip contentStyle={TIP} formatter={(v) => `€${v}/MWh`} />
            <Legend wrapperStyle={{ fontSize: 12, fontFamily: mono }} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="caption">
        Green areas: the flexible process runs. The three days are the ones with the median, the highest and the
        lowest saving of the year.
      </p>
    </>
  )
}
