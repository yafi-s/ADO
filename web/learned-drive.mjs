// Drives by the learned two-network driver (frames marked perception_version "learned-v1",
// written by ado/show/screen.py).
//
// The eyes network already hands the planner one finished list of road users per tick. The
// display draws that list as it stands: every listed road user at its listed place, heading
// and size, and nothing that is not listed. The memory kept for v0.7's tracker (confirm,
// stitch, hold, lane-aligned headings, off-road filter) is bypassed, because it would hide
// exactly what the eyes miss or get wrong.
export const LEARNED = 'learned-v1';

const finite = Number.isFinite;
const WHEELED = new Set(['car', 'truck', 'bus', 'motorcycle', 'bicycle']);
const OBJECTS = new Set(['traffic_cone', 'barrier', 'chain_barrier']);

export const isLearned = frame => frame?.perception_version === LEARNED;

function listed(track) {
  return track && track.id != null && Array.isArray(track.world) && track.world.length >= 3 &&
    track.world.every(finite) && [track.length, track.width, track.height].every(value => finite(value) && value > 0);
}

// One drawn object per listed road user, in the shape object-memory.mjs hands the scene.
export function learnedObjects(ctx, deps = {}) {
  const {frame, located, h} = ctx;
  if (!located || !Array.isArray(frame.tracks)) return [];
  const seen = new Set();
  const drawn = [];
  for (const track of frame.tracks) {
    if (!listed(track) || seen.has(track.id)) continue;
    seen.add(track.id);
    const [x, z, heading] = track.world;
    const ground = deps.groundAt?.(x, z, h);
    const label = track.label === 'person' || WHEELED.has(track.label) || OBJECTS.has(track.label) ? track.label : 'unknown';
    const speed = finite(track.speed_mps) ? track.speed_mps : 0;
    drawn.push({key: 'eyes-' + track.id, sourceId: track.id, label,
      family: label === 'person' ? 'person' : WHEELED.has(label) ? 'wheeled' : OBJECTS.has(label) ? 'object' : 'unknown',
      x, y: finite(ground) ? ground : h, z, heading, length: track.length, width: track.width, height: track.height,
      opacity: 1, held: false, leaving: false, why: null, turned: false,
      moving: OBJECTS.has(label) ? false : speed > (label === 'person' ? .30 : .55), speed});
  }
  return drawn;
}

// The planner's other candidate paths of this frame, most confident first.
export function candidatePaths(frame) {
  if (!isLearned(frame)) return [];
  const rows = frame.learned?.planner?.candidates;
  if (!Array.isArray(rows)) return [];
  return rows.filter(row => Array.isArray(row?.path) && row.path.length > 1 && finite(row.confidence) &&
    row.path.every(point => Array.isArray(point) && finite(point[0]) && finite(point[1])))
    .sort((a, b) => b.confidence - a.confidence);
}

// What the sidebar says about the frame: plain counts and the planner's own confidence.
export function learnedSummary(frame) {
  if (!isLearned(frame)) return null;
  const planner = frame.learned?.planner ?? {};
  // The lamp reader answers per light, and every head of that light is lit: count lights, not heads.
  const lights = new Map((frame.signals ?? []).filter(head => head?.source === 'camera').map(head => [head.light ?? head.id, head]));
  const colours = {};
  for (const head of lights.values()) colours[head.state] = (colours[head.state] ?? 0) + 1;
  return {
    roadUsers: Array.isArray(frame.tracks) ? frame.tracks.length : 0,
    lights: lights.size, colours,
    confidence: finite(planner.confidence) ? planner.confidence : null,
    reach: finite(planner.planned_travel_m) ? planner.planned_travel_m : null,
    candidates: candidatePaths(frame).map(row => row.confidence),
    hasReturns: Array.isArray(frame.lidar_xyz) || Array.isArray(frame.lidar)
  };
}
