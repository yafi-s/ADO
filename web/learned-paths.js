// Thin ribbons for the planner's candidate paths that were not followed. The followed
// path is the wide preview ribbon the scene already draws from plan_xy. Candidates mostly
// share its line and differ in how far they get, so each ends in a dot: where that
// candidate would have the car at the end of the plan.
import * as T from './vendor/city-view/three-view.js';

const SLOTS = 6, POINTS = 24, HALF_WIDTH = .16;

export class CandidatePaths {
  constructor(scene) {
    this.group = new T.Group();
    this.group.renderOrder = 1;
    this.ribbons = [];
    const index = [];
    for (let i = 0; i < POINTS - 1; i++) index.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2);
    // A flat disc lying on the road, as a fan of triangles.
    const rim = [0, 0, 0], fan = [];
    for (let i = 0; i < 20; i++) rim.push(.42 * Math.cos(i * Math.PI / 10), 0, .42 * Math.sin(i * Math.PI / 10));
    for (let i = 0; i < 20; i++) fan.push(0, 1 + i, 1 + (i + 1) % 20);
    const disc = new T.BufferGeometry();
    disc.setAttribute('position', new T.BufferAttribute(new Float32Array(rim), 3));
    disc.setIndex(fan);
    for (let slot = 0; slot < SLOTS; slot++) {
      const geometry = new T.BufferGeometry();
      const position = new T.BufferAttribute(new Float32Array(POINTS * 2 * 3), 3);
      position.setUsage(T.DynamicDrawUsage);
      geometry.setAttribute('position', position);
      geometry.setIndex(index);
      const material = new T.MeshBasicMaterial({transparent: true, depthWrite: false, side: T.DoubleSide, opacity: 0});
      const mesh = new T.Mesh(geometry, material);
      mesh.frustumCulled = false; mesh.visible = false; mesh.renderOrder = 2;
      mesh.userData.end = new T.Mesh(disc, material);
      mesh.userData.end.renderOrder = 2; mesh.userData.end.visible = false;
      this.group.add(mesh, mesh.userData.end); this.ribbons.push(mesh);
    }
    scene.add(this.group);
  }
  setColor(color) {
    for (const mesh of this.ribbons) mesh.material.color.copy(color);
  }
  // rows: [{path: [[x, y], ...] in world metres, confidence}], heightAt(x, y) -> ground height.
  update(rows, heightAt) {
    this.ribbons.forEach((mesh, slot) => {
      const row = rows[slot], end = mesh.userData.end;
      mesh.visible = end.visible = Boolean(row);
      if (!row) return;
      const waypoints = [];
      for (const [x, y] of row.path) {
        const p = new T.Vector3(x, heightAt(x, y) + .09, y);
        if (!waypoints.length || p.distanceToSquared(waypoints.at(-1)) > .0001) waypoints.push(p);
      }
      end.position.copy(waypoints.at(-1)).y += .01;
      if (waypoints.length < 2) { mesh.visible = false; return; }
      const samples = new T.CatmullRomCurve3(waypoints).getPoints(POINTS - 1);
      const position = mesh.geometry.attributes.position;
      for (let i = 0; i < samples.length; i++) {
        const p = samples[i], a = samples[Math.max(0, i - 1)], b = samples[Math.min(samples.length - 1, i + 1)];
        const dx = b.x - a.x, dz = b.z - a.z, length = Math.hypot(dx, dz) || 1;
        position.setXYZ(i * 2, p.x + HALF_WIDTH * dz / length, p.y, p.z - HALF_WIDTH * dx / length);
        position.setXYZ(i * 2 + 1, p.x - HALF_WIDTH * dz / length, p.y, p.z + HALF_WIDTH * dx / length);
      }
      position.needsUpdate = true;
      // A candidate the planner gives more weight is drawn more firmly.
      mesh.material.opacity = Math.min(.9, .25 + 1.6 * row.confidence);
    });
  }
  dispose() {
    for (const mesh of this.ribbons) { mesh.geometry.dispose(); mesh.material.dispose(); }
    this.group.removeFromParent();
  }
}
