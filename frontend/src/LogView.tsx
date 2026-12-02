import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { COLUMNS, type Sort } from './columns'
import { EventLog } from './EventLog'
import type { EventMessage, SessionSummary } from './protocol'

const when = (iso: string | null) => (iso === null ? '—' : new Date(iso).toLocaleString())
const num = (v: number | undefined) => (v === undefined ? '—' : String(v))

// Log tab (FR-10): stored sessions, the events of one of them with filters and sorting,
// CSV (FR-11) and PDF (FR-13) export. Data comes from REST; it is reloaded when the tab opens.
export function LogView({ active }: { active: boolean }) {
  const selectedRef = useRef<string | null>(null)
  const [sessions, setSessions] = useState<SessionSummary[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [events, setEvents] = useState<EventMessage[]>([])
  const [message, setMessage] = useState('')
  const [cls, setCls] = useState('')
  const [status, setStatus] = useState('')
  const [snrMin, setSnrMin] = useState('')
  const [snrMax, setSnrMax] = useState('')
  const [sort, setSort] = useState<Sort>({ column: 0, desc: false })

  const loadEvents = useCallback((id: string) => {
    fetch(`/api/sessions/${id}/events`)
      .then((r) => r.json())
      .then((list: EventMessage[]) => {
        if (selectedRef.current === id) setEvents(list)
      })
      .catch(() => setMessage('Cannot load events'))
  }, [])

  const select = useCallback(
    (id: string) => {
      selectedRef.current = id
      setSelected(id)
      setEvents([])
      loadEvents(id)
    },
    [loadEvents],
  )

  const refresh = useCallback(() => {
    fetch('/api/sessions')
      .then((r) => r.json())
      .then((list: SessionSummary[]) => {
        setMessage('')
        setSessions(list)
        const id = selectedRef.current
        if (id !== null && list.some((s) => s.id === id)) loadEvents(id)
        else if (list.length) select(list[0].id)
      })
      .catch(() => setMessage('Cannot load sessions'))
  }, [loadEvents, select])

  useEffect(() => {
    if (active) refresh()
  }, [active, refresh])

  const session = sessions.find((s) => s.id === selected)
  const classes = [...(session?.model?.classes ?? []), 'unknown']

  const shown = useMemo(() => {
    const lo = snrMin === '' ? null : Number(snrMin)
    const hi = snrMax === '' ? null : Number(snrMax)
    const key = COLUMNS[sort.column].value
    return events
      .filter((e) => {
        const c = e.status === 'identified' ? e.label : 'unknown'
        if (cls && c !== cls) return false
        if (status && e.status !== status) return false
        if (lo !== null && (e.snr_db === null || e.snr_db < lo)) return false
        if (hi !== null && (e.snr_db === null || e.snr_db > hi)) return false
        return true
      })
      .sort((a, b) => {
        const x = key(a)
        const y = key(b)
        const d = x === y ? 0 : x === null ? -1 : y === null ? 1 : x < y ? -1 : 1
        return sort.desc ? -d : d
      })
  }, [events, cls, status, snrMin, snrMax, sort])

  const onSort = (column: number) =>
    setSort((s) => ({ column, desc: s.column === column ? !s.desc : false }))

  return (
    <div className="log-view">
      <div className="panel">
        <strong>Sessions</strong>
        <button onClick={refresh}>Refresh</button>
        {message && <span className="status">{message}</span>}
      </div>
      <div className="session-list">
        <table>
          <thead>
            <tr>
              <th>Scene</th>
              <th>Started</th>
              <th>Ended</th>
              <th>End reason</th>
              <th>Detection, dB</th>
              <th>Confidence τ</th>
              <th>Max frames</th>
              <th>Events</th>
            </tr>
          </thead>
          <tbody>
            {sessions.map((s) => (
              <tr
                key={s.id}
                className={s.id === selected ? 'selected' : undefined}
                onClick={() => select(s.id)}
              >
                <td>{s.scene}</td>
                <td>{when(s.started_at)}</td>
                <td>{when(s.ended_at)}</td>
                <td>{s.end_reason ?? 'running'}</td>
                <td>{num(s.params.gamma_db)}</td>
                <td>{num(s.params.tau)}</td>
                <td>{num(s.params.k_max)}</td>
                <td>{s.n_events}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {sessions.length === 0 && <div className="empty">No sessions yet</div>}
      </div>
      {selected && (
        <div className="panel">
          <label>
            Class{' '}
            <select value={cls} onChange={(e) => setCls(e.target.value)}>
              <option value="">all</option>
              {classes.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
          <label>
            Status{' '}
            <select value={status} onChange={(e) => setStatus(e.target.value)}>
              <option value="">all</option>
              <option value="identified">identified</option>
              <option value="unknown">unknown</option>
            </select>
          </label>
          <label>
            SNR, dB from{' '}
            <input
              type="number"
              step={1}
              value={snrMin}
              onChange={(e) => setSnrMin(e.target.value)}
            />
          </label>
          <label>
            to{' '}
            <input
              type="number"
              step={1}
              value={snrMax}
              onChange={(e) => setSnrMax(e.target.value)}
            />
          </label>
          <span className="status">
            {shown.length} of {events.length} events
          </span>
          <a className="button" href={`/api/sessions/${selected}/events.csv`} download>
            Export CSV
          </a>
          <a className="button" href={`/api/sessions/${selected}/report.pdf`} download>
            Export PDF
          </a>
        </div>
      )}
      {selected && (
        <EventLog
          events={shown}
          sort={sort}
          onSort={onSort}
          empty={events.length ? 'No events match the filters' : 'No events'}
        />
      )}
    </div>
  )
}
