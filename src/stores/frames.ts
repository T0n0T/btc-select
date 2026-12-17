import type { SnapshotResponse, StateEvent } from '../types/ipc';

function mergeEntries<T>(previous: Record<string, T> | undefined, delta: Record<string, T | null>) {
  const next = { ...previous };
  for (const [key, value] of Object.entries(delta)) {
    if (value === null) delete next[key];
    else next[key] = value;
  }
  return next;
}

// A late invoke response or a delayed event from the previous Python process
// must never replace newer prices. Each window has its own revision sequence.
export class StateFrames {
  generation = 0;
  revision = 0;
  disconnected = false;
  data: Partial<SnapshotResponse> | null = null;

  apply(frame: StateEvent): 'ignored' | 'error' | 'gap' | 'updated' {
    if (frame.generation < this.generation) return 'ignored';
    if ('error' in frame) {
      this.generation = frame.generation;
      this.disconnected = true;
      return 'error';
    }
    const same = frame.generation === this.generation;
    if (same && (this.disconnected || frame.revision <= this.revision)) return 'ignored';
    if (!frame.initial && (!same || frame.revision !== this.revision + 1)) return 'gap';

    const { data, jobs, ...patch } = frame.data;
    const previous = frame.initial ? null : this.data;
    const next: Partial<SnapshotResponse> = { ...previous, ...patch };
    if (data) next.data = mergeEntries(previous?.data, data);
    if (jobs) next.jobs = mergeEntries(previous?.jobs, jobs);
    if (patch.quotes && !patch.watchlist && !frame.initial) {
      next.quotes = { ...this.data?.quotes, ...patch.quotes };
    } else if (patch.watchlist && this.data?.quotes) {
      // A newly started worker may only know the last quote persisted to disk.
      // Preserve newer values for surviving symbols until a fresh tick arrives.
      const quotes = { ...patch.quotes };
      for (const symbol of patch.watchlist) {
        const saved = this.data.quotes[symbol];
        const current = quotes[symbol];
        if (saved && (!current || (!current.online && saved.at > current.at))) {
          quotes[symbol] = { ...saved, online: false };
        }
      }
      next.quotes = quotes;
    }
    this.data = next;
    this.generation = frame.generation;
    this.revision = frame.revision;
    this.disconnected = false;
    return 'updated';
  }
}
