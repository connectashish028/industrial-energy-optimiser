import flex from '../data/flex.json'
import LiveSolve from './LiveSolve'
import StoredResult from './StoredResult'
import InfoTip from '../components/InfoTip'

const { site } = flex

export default function Flexibility() {
  return (
    <div>
      <h2>How much can a flexible industrial site save?</h2>
      <p>
        An example site with {site.baseline_mw} MW of constant load, a {site.process_mw} MW process that must run
        {' '}{site.process_hours} hours a day, {site.pv_mwp} MWp of solar and
        a {site.battery_mw} MW / {site.battery_mwh} MWh battery. A <span className="accent">mixed-integer model</span> picks the cheapest hours.
        <InfoTip>
          <b>Assumptions.</b> The site is an example, not a real customer. The process can stop and start at any
          quarter hour at no cost. Solar uses one average weather value for Germany. Grid fees and taxes are
          not included. Battery wear costs {site.wear_eur_per_mwh} EUR per MWh charged or discharged.
        </InfoTip>
      </p>
      <StoredResult />
      {import.meta.env.DEV ? <LiveSolve /> : (
        <p className="caption">
          To change the site and solve it again, run the app on your computer. The steps are
          in the <a href="https://github.com/connectashish028/industrial-energy-optimiser#run-it">README</a>.
        </p>
      )}
    </div>
  )
}
