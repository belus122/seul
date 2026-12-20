// SEOUL ROAD GENESIS - web integration module (three.js).
//
// Streams the road tiles written by the pipeline (output/roads/glb) next to the terrain:
//   - one GLB per tile and LOD; each holds up to four meshes: opaque structures (vertex colours),
//     lane markings, light sources, glass
//   - LOD 0 (close): everything - dashes, kerbs, barrier profiles, tunnel equipment
//     LOD 1 (mid):   simplified geometry, solid lines only
//     LOD 2 (far):   carriageways, deck sides, piers and portals only
//   - a tile keeps its current LOD on screen until the wanted one has arrived
//   - street lights are instanced: one InstancedMesh per tile, built from a small JSON list,
//     shown only close to the camera
//   - frustum culling is three.js' own per-mesh test
//
// World frame = the terrain's: x east, y up, z south, metres, same origin. Tile ids match the terrain's.
//
// Usage:
//   const roads = await SeoulRoads.load({ scene, loader: new GLTFLoader(), baseUrl: '/output/roads/glb/' });
//   function frame() { roads.update(camera); renderer.render(scene, camera); }

import { BoxGeometry, DoubleSide, Group, InstancedMesh, Matrix4, MeshBasicMaterial, MeshStandardMaterial, Quaternion,
         Vector3 } from 'three';

export class SeoulRoads {
  static async load(options) {
    const response = await fetch(options.baseUrl + 'manifest.json');
    if (!response.ok) throw new Error('road manifest not found at ' + options.baseUrl);
    return new SeoulRoads({ ...options, manifest: await response.json() });
  }

  constructor({ scene, loader, baseUrl, manifest,
                lodDistances = [700, 2200],   // metres: beyond [i] a tile drops to LOD i+1
                maxDistance = 45000,          // beyond this a tile is not drawn at all (LOD 2 is light enough for the whole city)
                lightDistance = 900,          // street lights are only drawn closer than this
                hysteresis = 0.12, maxConcurrentLoads = 6, cacheSize = 24 }) {
    Object.assign(this, { scene, loader, baseUrl, manifest, lodDistances, maxDistance, lightDistance, hysteresis,
                          maxConcurrentLoads, cacheSize });
    this.size = manifest.tile_size_m;
    this.group = new Group();
    this.group.name = 'SeoulRoads';
    scene.add(this.group);
    this.tiles = manifest.tiles.map((t) => ({ ...t, cx: t.x + this.size / 2, cz: t.z + this.size / 2,
      shown: null, shownLod: -1, wantedLod: -2, loading: new Set(), lights: null, lightState: 0, distance: Infinity }));
    this.cache = new Map();
    this.queue = [];
    this.active = 0;
    this.stats = { loaded: 0, failed: 0 };
    // Shared materials. Roads lie a few centimetres above the terrain and lane markings 2 cm above the
    // asphalt; polygonOffset keeps them from flickering against what is underneath at a distance.
    this.materials = {
      ROAD_OPAQUE: new MeshStandardMaterial({ vertexColors: true, roughness: 0.9, metalness: 0.0,
                                               polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 }),
      ROAD_MARKINGS: new MeshStandardMaterial({ vertexColors: true, roughness: 0.6, metalness: 0.0,
                                                 polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -8 }),
      ROAD_LIGHT: new MeshBasicMaterial({ vertexColors: true }),
      ROAD_GLASS: new MeshStandardMaterial({ color: 0xa9cfdc, transparent: true, opacity: 0.32, roughness: 0.08,
                                              side: DoubleSide, depthWrite: false }),
    };
    this.poleGeometry = new BoxGeometry(0.18, manifest.light_height_m, 0.18).translate(0, manifest.light_height_m / 2, 0);
    this.lampGeometry = new BoxGeometry(2.6, 0.14, 0.3).translate(1.2, manifest.light_height_m - 0.07, 0);
    this.poleMaterial = new MeshStandardMaterial({ color: 0x9aa3a8, roughness: 0.45, metalness: 0.8 });
    this.lampMaterial = new MeshBasicMaterial({ color: 0xfff0c8 });
  }

  _available(tile, lod) {
    for (const l of tile.lods) if (l >= lod) return l;
    return tile.lods.length ? tile.lods[tile.lods.length - 1] : -1;
  }

  _wanted(tile, cam) {
    const dx = Math.max(Math.abs(cam.x - tile.cx) - this.size / 2, 0);
    const dz = Math.max(Math.abs(cam.z - tile.cz) - this.size / 2, 0);
    const d = Math.hypot(dx, dz, Math.max(cam.y - 300, 0));
    tile.distance = d;
    if (d > this.maxDistance * (tile.wantedLod === -1 ? 1 - this.hysteresis : 1 + this.hysteresis)) return -1;
    let lod = this.lodDistances.length;
    for (let i = 0; i < this.lodDistances.length; i++) {
      const edge = this.lodDistances[i] * (tile.wantedLod > i || tile.wantedLod < 0 ? 1 - this.hysteresis : 1 + this.hysteresis);
      if (d < edge) { lod = i; break; }
    }
    return this._available(tile, lod);
  }

  update(camera) {
    const cam = camera.position;
    for (const tile of this.tiles) {
      const lod = this._wanted(tile, cam);
      if (lod !== tile.wantedLod) {
        tile.wantedLod = lod;
        if (lod < 0) this._hide(tile); else this._request(tile, lod);
      }
      if (tile.instances) {
        const near = tile.distance < this.lightDistance;
        if (near && tile.lightState === 0) { tile.lightState = 1; this._loadLights(tile); }
        if (tile.lights) tile.lights.visible = near;
      }
    }
    this.queue.sort((a, b) => a.tile.distance - b.tile.distance);
    this._pump();
  }

  _pump() {
    while (this.active < this.maxConcurrentLoads && this.queue.length) this._start(this.queue.shift());
  }

  _request(tile, lod) {
    const key = tile.id + '/' + lod;
    const cached = this.cache.get(key);
    if (cached) { this.cache.delete(key); this._show(tile, lod, cached); return; }
    if (tile.shownLod === lod || tile.loading.has(lod)) return;
    tile.loading.add(lod);
    this.queue.push({ tile, lod });
  }

  _start({ tile, lod }) {
    if (tile.wantedLod !== lod) { tile.loading.delete(lod); return; }
    this.active++;
    this.loader.load(this.baseUrl + 'lod' + lod + '/' + tile.id + '.glb', (gltf) => {
      this.active--;
      tile.loading.delete(lod);
      const root = gltf.scene;
      root.traverse((o) => {
        if (!o.isMesh) return;
        const shared = this.materials[o.material.name];
        if (shared) { o.material.dispose(); o.material = shared; }
        if (o.material === this.materials.ROAD_GLASS) o.renderOrder = 3;
      });
      root.updateMatrixWorld(true);
      root.matrixAutoUpdate = false;
      if (tile.wantedLod === lod) this._show(tile, lod, root); else this._store(tile.id + '/' + lod, root);
      this.stats.loaded++;
      this._pump();
    }, undefined, () => {
      // a failed download is asked for again on the next update (the test server drops requests under load)
      this.active--; this.stats.failed++; tile.loading.delete(lod);
      if (tile.wantedLod === lod) tile.wantedLod = -2;
      this._pump();
    });
  }

  _show(tile, lod, object) {
    this._hide(tile);
    tile.shown = object; tile.shownLod = lod;
    this.group.add(object);
  }

  _hide(tile) {
    if (!tile.shown) return;
    this.group.remove(tile.shown);
    this._store(tile.id + '/' + tile.shownLod, tile.shown);
    tile.shown = null; tile.shownLod = -1;
  }

  _store(key, object) {
    this.cache.set(key, object);
    while (this.cache.size > this.cacheSize) {
      const [oldKey, old] = this.cache.entries().next().value;
      this.cache.delete(oldKey);
      old.traverse((o) => { if (o.isMesh) o.geometry.dispose(); });
    }
  }

  async _loadLights(tile) {
    try {
      const items = await (await fetch(this.baseUrl + this.manifest.instances + tile.id + '.json')).json();
      const lights = items.filter((i) => i[0] === 'light');
      const group = new Group();
      const poles = new InstancedMesh(this.poleGeometry, this.poleMaterial, lights.length);
      const lamps = new InstancedMesh(this.lampGeometry, this.lampMaterial, lights.length);
      const m = new Matrix4(), q = new Quaternion(), up = new Vector3(0, 1, 0), one = new Vector3(1, 1, 1);
      lights.forEach(([, x, y, z, yaw], k) => {
        q.setFromAxisAngle(up, yaw);                 // yaw is measured from east towards north; -z is north
        m.compose(new Vector3(x, y, z), q, one);
        poles.setMatrixAt(k, m); lamps.setMatrixAt(k, m);
      });
      group.add(poles, lamps);
      tile.lights = group; tile.lightState = 2;
      this.group.add(group);
    } catch (e) { tile.lightState = 0; }
  }

  count() {
    let triangles = 0, meshes = 0;
    this.group.traverse((o) => { if (o.isMesh && o.geometry.index) { triangles += o.geometry.index.count / 3 * (o.count || 1); meshes++; } });
    const lods = {};
    for (const t of this.tiles) lods[t.shownLod] = (lods[t.shownLod] || 0) + 1;
    return { triangles, meshes, lods, cached: this.cache.size, queued: this.queue.length, ...this.stats };
  }

  dispose() {
    this.group.traverse((o) => { if (o.isMesh) o.geometry.dispose(); });
    this.scene.remove(this.group);
    this.cache.clear();
  }
}
