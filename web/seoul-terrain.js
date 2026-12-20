// SEOUL TERRAIN GENESIS - web integration module (three.js).
//
// Streams the terrain tiles written by the pipeline (output/glb) into a scene:
//   - one GLB per tile and LOD, picked by distance from the camera (with hysteresis)
//   - a tile keeps showing its current LOD until the wanted one has arrived (no holes)
//   - downloads are queued nearest-first with a concurrency limit
//   - LODs that are no longer shown stay in a small LRU cache, then their GPU memory is freed
//   - frustum culling is three.js' own per-mesh test (each tile is one mesh with its own bounds)
//
// World frame = the pipeline's: x east, y up (metres above the vertical datum), z south,
// origin = manifest.origin (EPSG:5186). No scaling anywhere, 1 unit = 1 metre.
//
// Usage:
//   const terrain = await SeoulTerrain.load({ scene, loader: new GLTFLoader(), baseUrl: '/output/glb/' });
//   function frame() { terrain.update(camera); renderer.render(scene, camera); }
//   const y = terrain.heightAt(x, z);   // ground height under a point, or null if not loaded yet

import { Group } from 'three';

export class SeoulTerrain {
  static async load(options) {
    const response = await fetch(options.baseUrl + 'manifest.json');
    if (!response.ok) throw new Error('terrain manifest not found at ' + options.baseUrl);
    return new SeoulTerrain({ ...options, manifest: await response.json() });
  }

  constructor({ scene, loader, baseUrl, manifest,
                lodDistances = [2500, 6000, 14000], // metres: beyond [i] the tile drops to LOD i+1
                hysteresis = 0.12,                  // band around each distance where the LOD is kept
                maxConcurrentLoads = 6,
                cacheSize = 48,                     // hidden tile LODs kept in memory
                water = true,
                onTileLoaded = null }) {
    Object.assign(this, { scene, loader, baseUrl, manifest, lodDistances, hysteresis,
                          maxConcurrentLoads, cacheSize, water, onTileLoaded });
    this.size = manifest.tile_size_m;
    this.group = new Group();
    this.group.name = 'SeoulTerrain';
    scene.add(this.group);
    this.tiles = manifest.tiles.map((t) => ({
      ...t, cx: t.x + this.size / 2, cz: t.z + this.size / 2,
      shown: null, shownLod: -1, wantedLod: -1, loading: new Set(), waterMesh: null, waterState: 0,
    }));
    this.byCell = new Map(this.tiles.map((t) => [t.tx + ',' + t.ty, t]));
    this.cache = new Map();      // "id/lod" -> mesh (hidden, most recently used last)
    this.queue = [];
    this.active = 0;
    this.stats = { loaded: 0, failed: 0 };
  }

  // Lowest LOD index a tile offers that is >= the wanted one (context tiles have no LOD 0).
  _available(tile, lod) {
    for (const l of tile.lods) if (l >= lod) return l;
    return tile.lods[tile.lods.length - 1];
  }

  _wantedLod(tile, cam) {
    const dx = Math.max(Math.abs(cam.x - tile.cx) - this.size / 2, 0);
    const dz = Math.max(Math.abs(cam.z - tile.cz) - this.size / 2, 0);
    const dy = Math.max(cam.y - tile.h_max, 0);
    const d = Math.hypot(dx, dz, dy);
    let lod = this.lodDistances.length;
    for (let i = 0; i < this.lodDistances.length; i++) {
      // Hysteresis: to go finer the camera must be clearly inside, to go coarser clearly outside.
      const edge = this.lodDistances[i] * (tile.wantedLod > i ? 1 - this.hysteresis : 1 + this.hysteresis);
      if (d < edge) { lod = i; break; }
    }
    tile.distance = d;
    return this._available(tile, lod);
  }

  update(camera) {
    const cam = camera.position;
    for (const tile of this.tiles) {
      const lod = this._wantedLod(tile, cam);
      if (lod !== tile.wantedLod) { tile.wantedLod = lod; this._request(tile, lod); }
      if (this.water && tile.water && tile.waterState === 0) { tile.waterState = 1; this._enqueue(tile, 'water'); }
    }
    this.queue.sort((a, b) => a.tile.distance - b.tile.distance);
    this._pump();
  }

  // Start queued downloads up to the concurrency limit. Also called when a download ends, so the
  // queue keeps draining even while the page is not being animated (hidden tab).
  _pump() {
    while (this.active < this.maxConcurrentLoads && this.queue.length) this._start(this.queue.shift());
  }

  _request(tile, lod) {
    const key = tile.id + '/' + lod;
    const cached = this.cache.get(key);
    if (cached) { this.cache.delete(key); this._show(tile, lod, cached); return; }
    if (tile.shownLod === lod || tile.loading.has(lod)) return;
    this._enqueue(tile, lod);
  }

  _enqueue(tile, lod) {
    if (lod !== 'water') tile.loading.add(lod);
    this.queue.push({ tile, lod });
  }

  _start(job) {
    const { tile, lod } = job;
    if (lod !== 'water' && tile.wantedLod !== lod) { tile.loading.delete(lod); return; } // camera moved on
    this.active++;
    const url = this.baseUrl + (lod === 'water' ? 'water/' : 'lod' + lod + '/') + tile.id + '.glb';
    this.loader.load(url, (gltf) => {
      this.active--;
      let mesh = null;
      gltf.scene.traverse((o) => { if (o.isMesh) mesh = o; });
      mesh.removeFromParent();
      mesh.matrixAutoUpdate = false;
      mesh.updateMatrix();
      mesh.userData.tileId = tile.id;
      if (lod === 'water') {
        tile.waterMesh = mesh; tile.waterState = 2; mesh.renderOrder = 1; this.group.add(mesh);
      } else {
        tile.loading.delete(lod);
        mesh.userData.lod = lod;
        if (tile.wantedLod === lod) this._show(tile, lod, mesh); else this._store(tile.id + '/' + lod, mesh);
      }
      this.stats.loaded++;
      if (this.onTileLoaded) this.onTileLoaded(tile, lod);
      this._pump();
    }, undefined, () => {
      this.active--; this.stats.failed++;
      if (lod !== 'water') { tile.loading.delete(lod); if (tile.wantedLod === lod) tile.wantedLod = -1; }  // retried on the next update
      else tile.waterState = 0;
      this._pump();
    });
  }

  _show(tile, lod, mesh) {
    if (tile.shown) { this.group.remove(tile.shown); this._store(tile.id + '/' + tile.shownLod, tile.shown); }
    tile.shown = mesh; tile.shownLod = lod;
    this.group.add(mesh);
  }

  _store(key, mesh) {
    this.cache.set(key, mesh);
    while (this.cache.size > this.cacheSize) {
      const [oldKey, old] = this.cache.entries().next().value;
      this.cache.delete(oldKey);
      old.geometry.dispose();
    }
  }

  // Ground height (world y) under world (x, z), from the LOD currently shown there. null = not loaded.
  heightAt(x, z) {
    const o = this.manifest.grid_origin;      // world x of the west edge, world z of the north edge
    const tx = Math.floor((x - o.x) / this.size);
    const rowFromNorth = Math.floor((z - o.z) / this.size);
    const tile = this.byCell.get(tx + ',' + (this.manifest.grid[1] - 1 - rowFromNorth));
    if (!tile || !tile.shown) return null;
    const mesh = tile.shown, pos = mesh.geometry.attributes.position;
    const step = this.manifest.lods[tile.shownLod].vertex_spacing_m;
    const n = Math.round(this.size / step) + 1;
    const u = Math.min(Math.max((x - tile.x) / step, 0), n - 1.000001);
    const v = Math.min(Math.max((z - tile.z) / step, 0), n - 1.000001);
    const c = Math.floor(u), r = Math.floor(v), fu = u - c, fv = v - r;
    const y = (row, col) => pos.getY(row * n + col) * mesh.scale.y + mesh.position.y;
    return (y(r, c) * (1 - fu) + y(r, c + 1) * fu) * (1 - fv) + (y(r + 1, c) * (1 - fu) + y(r + 1, c + 1) * fu) * fv;
  }

  // Triangles and draw calls currently in the scene graph (before frustum culling).
  count() {
    let triangles = 0, meshes = 0;
    for (const m of this.group.children) { triangles += m.geometry.index.count / 3; meshes++; }
    return { triangles, meshes, cached: this.cache.size, queued: this.queue.length, ...this.stats };
  }

  dispose() {
    for (const m of [...this.group.children, ...this.cache.values()]) m.geometry.dispose();
    this.scene.remove(this.group);
    this.cache.clear();
  }
}
