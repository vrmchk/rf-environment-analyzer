import { COLUMNS, type Sort } from './columns'
import type { EventMessage } from './protocol'

// Event log of a session (FR-10, FR-11). With onSort the headers sort the table.
export function EventLog({
  events,
  sort,
  onSort,
  empty = 'No events yet',
}: {
  events: EventMessage[]
  sort?: Sort
  onSort?: (column: number) => void
  empty?: string
}) {
  return (
    <div className="event-log">
      <table>
        <thead>
          <tr>
            {COLUMNS.map((c, i) => (
              <th
                key={c.title}
                className={onSort ? 'sortable' : undefined}
                onClick={onSort && (() => onSort(i))}
              >
                {c.title}
                {sort?.column === i ? (sort.desc ? ' ▼' : ' ▲') : ''}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {events.map((e) => (
            <tr key={`${e.session_id}-${e.track_id}`} className={e.status}>
              {COLUMNS.map((c) => (
                <td key={c.title}>{c.cell(e)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {events.length === 0 && <div className="empty">{empty}</div>}
    </div>
  )
}
