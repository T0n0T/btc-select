import assert from 'node:assert/strict';
import { test } from 'node:test';
import { StateFrames } from '../src/stores/frames.ts';

function frame(revision, data, initial = false, generation = 1) {
  return { generation, revision, data, initial };
}

const initial = frame(1, {
  watchlist: ['BTC', 'ETH'],
  quotes: { BTC: { price: 1, at: 1, online: true }, ETH: { price: 2, at: 1, online: true } },
  data: { BTC: { count: 100 }, ETH: { count: 200 } },
  jobs: { 'train:BTC': { progress: 30 }, 'train:ETH': { progress: 2 } },
}, true);

test('late bootstrap and duplicate events cannot roll back a price', () => {
  const state = new StateFrames();
  assert.equal(state.apply(initial), 'updated');
  assert.equal(state.apply(frame(2, { quotes: { BTC: { price: 3, at: 2, online: true } } })), 'updated');
  assert.equal(state.apply(initial), 'ignored');
  assert.equal(state.apply(frame(2, { quotes: {} })), 'ignored');
  assert.equal(state.data.quotes.BTC.price, 3);
  assert.equal(state.data.quotes.ETH.price, 2);
  assert.equal(initial.data.quotes.BTC.price, 1);
});

test('a missing revision requires a new snapshot and leaves existing data intact', () => {
  const state = new StateFrames();
  assert.equal(state.apply(frame(2, {})), 'gap');
  state.apply(initial);
  assert.equal(state.apply(frame(3, { watchlist: [] })), 'gap');
  assert.equal(state.revision, 1);
  assert.equal(state.apply(frame(3, { watchlist: ['ETH'], quotes: { ETH: initial.data.quotes.ETH } }, true)), 'updated');
  assert.deepEqual(Object.keys(state.data.quotes), ['ETH']);
  assert.equal(state.apply(frame(4, { watchlist: [], quotes: {} })), 'updated');
  assert.deepEqual(state.data.quotes, {});
});

test('reconnect ignores old workers, retains the newest offline quote, and drops stale jobs', () => {
  const state = new StateFrames();
  state.apply(initial);
  assert.equal(state.apply({ generation: 1, error: 'offline' }), 'error');
  assert.equal(state.apply(frame(2, { watchlist: [] }, true)), 'ignored');
  assert.equal(state.apply(frame(3, { quotes: {} }, false, 2)), 'gap');
  assert.equal(state.apply(frame(1, {
    watchlist: ['BTC'], quotes: { BTC: { price: 0, at: 0, online: false } }, jobs: {},
  }, true, 2)), 'updated');
  assert.deepEqual(state.data.quotes, { BTC: { price: 1, at: 1, online: false } });
  assert.deepEqual(state.data.jobs, {});
  assert.equal(state.apply({ generation: 1, error: 'offline' }), 'ignored');
  assert.equal(state.apply(frame(25, { watchlist: [] })), 'ignored');
  assert.equal(state.disconnected, false);
  assert.equal(state.apply(frame(2, { quotes: { BTC: { price: 5, at: 10, online: true } } }, false, 2)), 'updated');
  assert.equal(state.data.quotes.BTC.online, true);
  assert.equal(state.data.quotes.BTC.price, 5);
});

test('per-symbol deltas keep other job and history data and honor deletions', () => {
  const state = new StateFrames();
  state.apply(initial);
  state.apply(frame(2, { data: { BTC: null }, jobs: { 'train:ETH': { progress: 9 } } }));
  assert.deepEqual(state.data.data, { ETH: { count: 200 } });
  assert.deepEqual(state.data.jobs, { 'train:BTC': { progress: 30 }, 'train:ETH': { progress: 9 } });
  assert.equal(initial.data.data.BTC.count, 100);
});

test('ticker membership patches update independently of watchlist and quotes', () => {
  const state = new StateFrames();
  state.apply(frame(1, {
    watchlist: ['BTC', 'ETH'],
    tickerSymbols: ['BTC', 'ETH'],
    quotes: initial.data.quotes,
  }, true));
  state.apply(frame(2, { tickerSymbols: ['ETH'] }));
  assert.deepEqual(state.data.tickerSymbols, ['ETH']);
  assert.deepEqual(state.data.watchlist, ['BTC', 'ETH']);
  assert.equal(state.data.quotes.BTC.price, 1);
  state.apply(frame(3, {
    watchlist: ['ETH', 'SOL'],
    tickerSymbols: ['ETH', 'SOL'],
    quotes: { ETH: initial.data.quotes.ETH },
  }));
  assert.deepEqual(state.data.tickerSymbols, ['ETH', 'SOL']);
  assert.deepEqual(Object.keys(state.data.quotes), ['ETH']);
});
