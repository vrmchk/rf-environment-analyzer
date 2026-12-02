import type { EventMessage } from './protocol'

// Columns of the event log tables (Monitor and Log tabs).

const fmt = (v: number | null, digits: number) => (v === null ? '—' : v.toFixed(digits))

export interface Column {
  title: string
  // Sort key; null sorts first.
  value: (e: EventMessage) => number | string | null
  cell: (e: EventMessage) => string
}

export const COLUMNS: Column[] = [
  {
    title: 'Detected, s',
    value: (e) => e.detected_at_s,
    cell: (e) => e.detected_at_s.toFixed(2),
  },
  { title: 'Decided, s', value: (e) => e.decided_at_s, cell: (e) => e.decided_at_s.toFixed(2) },
  {
    title: 'Frequency, MHz',
    value: (e) => e.center_freq_hz,
    cell: (e) => (e.center_freq_hz / 1e6).toFixed(4),
  },
  {
    title: 'Bandwidth, kHz',
    value: (e) => e.bandwidth_hz,
    cell: (e) => `${(e.bandwidth_hz / 1e3).toFixed(1)}${e.bandwidth_out_of_range ? ' *' : ''}`,
  },
  {
    title: 'Class',
    value: (e) => (e.status === 'identified' ? e.label : 'unknown'),
    cell: (e) => (e.status === 'identified' ? (e.label ?? '') : 'unknown'),
  },
  {
    title: 'Confidence',
    value: (e) => e.confidence,
    cell: (e) => (e.confidence === null ? '—' : `${(e.confidence * 100).toFixed(0)}%`),
  },
  { title: 'Frames', value: (e) => e.n_frames, cell: (e) => String(e.n_frames) },
  { title: 'SNR, dB', value: (e) => e.snr_db, cell: (e) => fmt(e.snr_db, 1) },
]

export interface Sort {
  column: number
  desc: boolean
}
