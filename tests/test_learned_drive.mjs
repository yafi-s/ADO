import assert from 'node:assert/strict';
import test from 'node:test';

import {ReplayMemory, advance, contextOf, createState} from '../web/object-memory.mjs';
import {candidatePaths, learnedObjects, learnedSummary} from '../web/learned-drive.mjs';

// A frame as ado/show/screen.py writes it: the car at the origin heading along +x.
const track = (id, label, x, y, heading, more = {}) => ({id, label, x, y, world: [x, y, heading],
  speed_mps: 0, length: 4.5, width: 1.9, height: 1.55, sources: ['eyes'], cameras: [], coasting: false, ...more});
const frame = (index, tracks, more = {}) => ({frame: 100 + index, sim_time: index / 10, run_id: 'a-drive', scenario: 'journey', seed: 1,
  perception_version: 'learned-v1', observer_map: {ego: [0, 0, 0], path: [[0, 0], [50, 0]]}, tracks, ...more});

test('every listed road user is drawn on its first frame, where and how it was listed', () => {
  const state = createState();
  // A car listed back to front, 12 m off any lane: v0.7's memory would wait, turn it along a lane or leave it out.
  const first = frame(0, [track(3, 'car', 20, 12, 180), track(4, 'person', 8, -3, 90, {length: .8, width: .8, height: 1.75})]);
  const drawn = advance(state, contextOf(first), {laneDistance: () => 12});
  assert.deepEqual(drawn.map(o => [o.key, o.label, o.x, o.z, o.heading, o.opacity, o.held]),
    [['eyes-3', 'car', 20, 12, 180, 1, false], ['eyes-4', 'person', 8, -3, 90, 1, false]]);
});

test('a road user the eyes stop listing is gone on that frame, and nothing is remembered', () => {
  const frames = [frame(0, [track(3, 'car', 20, 0, 0)]), frame(1, [track(3, 'car', 20, 0, 0)]), frame(2, [])];
  const memory = new ReplayMemory({});
  assert.equal(memory.at(frames, 1, () => 0).objects.length, 1);
  assert.equal(memory.at(frames, 2, () => 0).objects.length, 0);
  assert.equal(memory.at(frames, 0, () => 0).objects.length, 1);      // seeking back shows the same thing again
});

test('kinds without a symbol are drawn as a plain object and broken rows are skipped', () => {
  const rows = [track(1, 'unknown', 5, 0, 0), track(2, 'truck', 9, 0, 0), {id: 9, label: 'car'}, track(2, 'car', 9, 0, 0)];
  const drawn = learnedObjects(contextOf(frame(0, rows)));
  assert.deepEqual(drawn.map(o => [o.sourceId, o.label, o.family]), [[1, 'unknown', 'unknown'], [2, 'truck', 'wheeled']]);
});

test('a moving road user is marked as moving from its listed speed', () => {
  const drawn = learnedObjects(contextOf(frame(0, [track(1, 'car', 5, 0, 0, {speed_mps: 4}), track(2, 'person', 5, 3, 0, {speed_mps: .1})])));
  assert.deepEqual(drawn.map(o => o.moving), [true, false]);
});

test('the other candidate paths come most confident first, and only for a learned-driver frame', () => {
  const planner = {confidence: .6, planned_travel_m: 20, candidates: [
    {path: [[0, 0], [5, 1]], confidence: .1}, {path: [[0, 0], [5, -1]], confidence: .3}, {path: [[0, 0]], confidence: .5}]};
  const learned = frame(0, [], {learned: {planner}, signals: [
    {id: 'a', light: 7, x: 1, y: 2, z: 5, state: 'red', source: 'camera'}, {id: 'c', light: 7, x: 4, y: 2, z: 5, state: 'red', source: 'camera'},
    {id: 'b', light: 8, x: 1, y: 3, z: 5, state: 'unknown', source: 'map'}]});
  assert.deepEqual(candidatePaths(learned).map(row => row.confidence), [.3, .1]);
  assert.deepEqual(candidatePaths({...learned, perception_version: 'surround-v1'}), []);
  const summary = learnedSummary(learned);
  assert.equal(summary.lights, 1);                 // two heads of one light
  assert.deepEqual(summary.colours, {red: 1});
  assert.equal(summary.confidence, .6);
  assert.equal(learnedSummary({perception_version: 'surround-v1'}), null);
});
