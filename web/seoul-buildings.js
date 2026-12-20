// SEOUL BUILDING GENESIS - web integration module (three.js).
//
// Streams the building layer written by the pipeline (output/buildings) next to the terrain and roads:
//   - far tiles (1 km): every building of the cell as a simplified, vertex-coloured prism in ONE mesh; this is
//     what the whole district is drawn with from a distance
//   - when the camera comes close to a far tile it is split into its 500 m tiles: lod1 (textured walls, roofs,
//     silhouette pieces) and, closest, lod0 (parapets, roof objects, canopies, sign bands)
//   - a far tile stays on screen until all of its 500 m tiles have arrived, and a tile keeps its current LOD
//     until the wanted one has arrived, so there are no holes while loading
//   - one shared material per facade texture, built once from manifest.materials; the textures referenced
//     inside each tile file are never downloaded (URL modifier -> 1x1 pixel)
//   - pick(raycaster) returns the database record of the building that was clicked (vertex attribute
//     _FEATURE_ID -> the tile's building id list -> tiles/info/<tile>.json)
//   - collision(tileId) returns footprint prisms of a tile for game physics (tiles/collision/<tile>.json)
//
// World frame = the terrain's: x east, y up, z south, metres, same origin.
//
// Usage:
//   const buildings = await SeoulBuildings.load({ scene, GLTFLoader, baseUrl: '../output/buildings/' });
//   const jamsil = await SeoulBuildings.load({ scene, GLTFLoader, baseUrl: '../output/buildings_jamsil/',
//                                              sharedMaterials: buildings.materials });   // another district
//   function frame() { buildings.update(camera); renderer.render(scene, camera); }
//   const hit = await buildings.pick(raycaster);   // { id, info, point } or null

import { BufferAttribute, BufferGeometry, Color, Group, InstancedMesh, LoadingManager, Matrix4, MeshStandardMaterial,
         Quaternion, RepeatWrapping, SRGBColorSpace, TextureLoader, Vector3 } from 'three';

const BLANK = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';

export class SeoulBuildings {
  static async load(options) {
    const response = await fetch(options.baseUrl + 'manifest.json');
    if (!response.ok) throw new Error('building manifest not found at ' + options.baseUrl);
    return new SeoulBuildings({ ...options, manifest: await response.json() });
  }

  constructor({ scene, GLTFLoader, baseUrl, manifest, hysteresis = 0.12, maxConcurrentLoads = 6, cacheSize = 40,
                lodDistances, splitDistance, maxDistance, anisotropy = 4, sharedMaterials = null, envMap = null }) {
    Object.assign(this, { scene, baseUrl, manifest, hysteresis, maxConcurrentLoads, cacheSize, envMap });
    this.lodDistance = (lodDistances || manifest.lod_distances_m)[0];   // closer than this: lod0, else lod1
    this.splitDistance = splitDistance || manifest.far_distance_m;      // a far tile closer than this is split
    this.maxDistance = maxDistance || manifest.max_distance_m;
    const manager = new LoadingManager();
    manager.setURLModifier((url) => (/\.(jpg|png)$/i.test(url) ? BLANK : url));
    this.loader = new GLTFLoader(manager);
    this.size = manifest.tile_size_m; this.farSize = manifest.far_tile_size_m;
    this.group = new Group(); this.group.name = 'SeoulBuildings';
    scene.add(this.group);
    // optional (manifest.trees): one instanced tree mesh per tile from tiles/trees/<tile>.bin, shown with the
    // tile inside trees.max_distance_m. Kept out of this.group so picking never hits a tree.
    this.treeInfo = manifest.trees || null;
    this.treeGroup = new Group(); this.treeGroup.name = 'SeoulBuildingTrees';
    scene.add(this.treeGroup);
    // several districts are several instances of this class: pass the first one's .materials as
    // sharedMaterials and the others reuse its textures (the facade textures are the same files everywhere)
    this.materials = sharedMaterials && Object.keys(manifest.materials).every((n) => sharedMaterials['BLD_' + n])
      ? sharedMaterials : this._buildMaterials(anisotropy);
    const byId = new Map();
    this.tiles = manifest.tiles.map((t) => {
      const tile = { ...t, cx: t.x + this.size / 2, cz: t.z + this.size / 2, shown: null, shownLod: -1, wantedLod: -2,
                     loading: new Set(), distance: Infinity };
      byId.set(t.id, tile); return tile;
    });
    this.far = manifest.far_tiles.map((f) => ({ ...f, cx: f.x + this.farSize / 2, cz: f.z + this.farSize / 2,
      children: f.children.map((id) => byId.get(id)).filter(Boolean), object: null, state: 0, split: false, distance: Infinity }));
    this.cache = new Map(); this.queue = []; this.active = 0; this.stats = { loaded: 0, failed: 0 };
    this.info = new Map();        // tile id -> Promise of the tile's attribute table
  }

  _buildMaterials(anisotropy) {
    const loader = new TextureLoader();
    const out = {};
    for (const [name, m] of Object.entries(this.manifest.materials)) {
      const p = { vertexColors: true, roughness: m.roughness, metalness: m.metalness };
      if (m.env && this.envMap) { p.envMap = this.envMap; p.envMapIntensity = m.env; }   // reflective landmark materials (optional)
      if (m.texture) {
        const t = loader.load(this.baseUrl + this.manifest.textures_path + m.texture + '.jpg');
        t.flipY = false; t.wrapS = t.wrapT = RepeatWrapping; t.colorSpace = SRGBColorSpace; t.anisotropy = anisotropy;
        p.map = t;
      }
      out['BLD_' + name] = new MeshStandardMaterial(p);
    }
    return out;
  }

  _share(root) {
    root.traverse((o) => {
      if (!o.isMesh) return;
      const shared = this.materials[o.material.name];
      if (shared) { if (o.material.map) o.material.map.dispose(); o.material.dispose(); o.material = shared; }
    });
    root.updateMatrixWorld(true); root.matrixAutoUpdate = false;
  }

  _distance(cx, cz, half, top, cam) {
    const dx = Math.max(Math.abs(cam.x - cx) - half, 0), dz = Math.max(Math.abs(cam.z - cz) - half, 0);
    const dy = Math.max(cam.y - top, 0);
    return Math.hypot(dx, dz, dy);
  }

  update(camera) {
    const cam = camera.position, h = this.hysteresis;
    for (const f of this.far) {
      f.distance = this._distance(f.cx, f.cz, this.farSize / 2, f.h_max ?? 0, cam);
      const split = f.distance < this.splitDistance * (f.split ? 1 + h : 1 - h);
      const visible = f.distance < this.maxDistance;
      f.split = split;
      if (visible && f.state === 0) this._loadFar(f);
      let ready = split;
      for (const t of f.children) {
        if (!split) { if (t.wantedLod !== -1) { t.wantedLod = -1; this._hide(t); } if (t.treeOn) this._trees(t, false); continue; }
        t.distance = this._distance(t.cx, t.cz, this.size / 2, t.h_max ?? 0, cam);
        const lod = t.distance < this.lodDistance * (t.wantedLod === 0 ? 1 + h : 1 - h) ? 0 : 1;
        if (lod !== t.wantedLod) { t.wantedLod = lod; this._request(t, lod); }
        if (!t.shown) ready = false;
        if (this.treeInfo && t.trees) this._trees(t, !!t.shown && t.distance < this.treeInfo.max_distance_m * (t.treeOn ? 1 + h : 1 - h));
      }
      if (f.object) f.object.visible = visible && !(split && ready);
    }
    this.queue.sort((a, b) => a.tile.distance - b.tile.distance);
    this._pump();
  }

  // Unit tree: a five-sided crown in two tiers (widest at half the height, rounded off above) on a three-sided
  // trunk, 26 triangles; x/z scale = crown radius, y scale = height. Vertex colours shade the faces, the instance
  // colour is the leaf colour. blender/build_buildings.py bakes the same shape.
  _treeGeometry() {
    if (SeoulBuildings._tree) return SeoulBuildings._tree;
    const pos = [], col = [];
    const tri = (a, b, c, k) => { pos.push(...a, ...b, ...c); for (let i = 0; i < 3; i++) col.push(...k); };
    const ring = (n, r, y) => Array.from({ length: n }, (_, i) => [r * Math.cos(i * 2 * Math.PI / n), y, -r * Math.sin(i * 2 * Math.PI / n)]);
    const low = ring(5, 1, 0.5), high = ring(5, 0.62, 0.82), top = [0, 1, 0], under = [0, 0.27, 0];
    for (let i = 0; i < 5; i++) {
      const j = (i + 1) % 5, shade = 0.84 + 0.26 * (i / 4), k = [shade, shade, shade], k2 = [shade * 1.08, shade * 1.08, shade * 1.08];
      tri(low[i], low[j], high[j], k); tri(low[i], high[j], high[i], k);
      tri(high[i], high[j], top, k2);
      tri(low[j], low[i], under, [0.6, 0.6, 0.6]);
    }
    const t0 = ring(3, 0.07, 0), t1 = ring(3, 0.07, 0.5), bark = [1.7, 0.75, 0.6];
    for (let i = 0; i < 3; i++) {
      const j = (i + 1) % 3;
      tri(t0[i], t0[j], t1[j], bark); tri(t0[i], t1[j], t1[i], bark);
    }
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
    g.setAttribute('color', new BufferAttribute(new Float32Array(col), 3));
    g.computeVertexNormals();
    SeoulBuildings._tree = g;
    SeoulBuildings._treeMaterial = new MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0 });
    return g;
  }

  _trees(tile, on) {
    tile.treeOn = on;
    if (tile.treeMesh) { tile.treeMesh.visible = on; return; }
    if (!on || tile.treeState) return;
    tile.treeState = 1;
    fetch(this.baseUrl + this.treeInfo.path + tile.id + '.bin').then((r) => r.arrayBuffer()).then((buf) => {
      const rows = new Float32Array(buf), s = this.treeInfo.stride, n = Math.floor(rows.length / s);
      const mesh = new InstancedMesh(this._treeGeometry(), SeoulBuildings._treeMaterial, n);
      const m = new Matrix4(), q = new Quaternion(), p = new Vector3(), scale = new Vector3(), up = new Vector3(0, 1, 0), c = new Color();
      for (let i = 0; i < n; i++) {
        const o = i * s, rgb = this.treeInfo.palette[rows[o + 5] | 0], v = 0.86 + 0.28 * ((i * 0.6180339887) % 1);
        p.set(rows[o], rows[o + 1], rows[o + 2]); q.setFromAxisAngle(up, rows[o + 6]); scale.set(rows[o + 4], rows[o + 3], rows[o + 4]);
        mesh.setMatrixAt(i, m.compose(p, q, scale));
        mesh.setColorAt(i, c.setRGB(rgb[0] * v, rgb[1] * v, rgb[2] * v, SRGBColorSpace));
      }
      mesh.instanceMatrix.needsUpdate = true; if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.computeBoundingSphere(); mesh.matrixAutoUpdate = false; mesh.visible = !!tile.treeOn;
      tile.treeMesh = mesh; tile.treeState = 2; this.treeGroup.add(mesh);
    }).catch(() => { tile.treeState = 3; });
  }

  _loadFar(f) {
    if (this.active >= this.maxConcurrentLoads) return;      // far tiles share the download limit; retried next update
    f.state = 1; this.active++;
    this.loader.load(this.baseUrl + this.manifest.tiles_path + 'far/' + f.id + '.glb', (gltf) => {
      this.active--;
      this._share(gltf.scene); f.object = gltf.scene; f.state = 2; this.group.add(f.object); this.stats.loaded++;
      this._pump();
    }, undefined, () => { this.active--; f.state = 3; this.stats.failed++; this._pump(); });
  }

  _pump() { while (this.active < this.maxConcurrentLoads && this.queue.length) this._start(this.queue.shift()); }

  _request(tile, lod) {
    const key = tile.id + '/' + lod;
    const cached = this.cache.get(key);
    if (cached) { this.cache.delete(key); this._show(tile, lod, cached); return; }
    if (tile.shownLod === lod || tile.loading.has(lod)) return;
    tile.loading.add(lod); this.queue.push({ tile, lod });
  }

  _start({ tile, lod }) {
    if (tile.wantedLod !== lod) { tile.loading.delete(lod); return; }
    this.active++;
    this.loader.load(this.baseUrl + this.manifest.tiles_path + 'lod' + lod + '/' + tile.id + '.glb', (gltf) => {
      this.active--; tile.loading.delete(lod);
      const root = gltf.scene;
      let features = null;
      root.traverse((o) => { if (o.userData && o.userData.features) features = o.userData.features; });
      this._share(root);
      root.userData.features = features || []; root.userData.tile = tile.id;
      if (tile.wantedLod === lod) this._show(tile, lod, root); else this._store(tile.id + '/' + lod, root);
      this.stats.loaded++; this._pump();
    }, undefined, () => {
      this.active--; this.stats.failed++; tile.loading.delete(lod);
      if (tile.wantedLod === lod) tile.wantedLod = -2;
      this._pump();
    });
  }

  _show(tile, lod, object) {
    if (tile.shown) { this.group.remove(tile.shown); this._store(tile.id + '/' + tile.shownLod, tile.shown); }
    tile.shown = object; tile.shownLod = lod; this.group.add(object);
  }

  _hide(tile) {
    if (!tile.shown) return;
    this.group.remove(tile.shown); this._store(tile.id + '/' + tile.shownLod, tile.shown);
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

  _table(kind, tileId) {
    const key = kind + '/' + tileId;
    if (!this.info.has(key)) {
      this.info.set(key, fetch(this.baseUrl + this.manifest.tiles_path + kind + '/' + tileId + '.json').then((r) => r.json()));
    }
    return this.info.get(key);
  }

  // Footprint prisms of one tile: [[building id, base y, top y, [x0, z0, x1, z1, ...]], ...] in world metres.
  collision(tileId) { return this._table('collision', tileId); }

  async pick(raycaster) {
    const hits = raycaster.intersectObject(this.group, true);
    for (const hit of hits) {
      const attr = hit.object.geometry.attributes._feature_id;
      if (!attr || !hit.face) continue;
      let root = hit.object;
      while (root && !(root.userData && Array.isArray(root.userData.features))) root = root.parent;
      if (!root) continue;                       // far tiles carry no building ids
      const id = root.userData.features[attr.getX(hit.face.a)];
      if (!id) continue;
      const table = await this._table('info', root.userData.tile);
      return { id, info: table[id] || null, point: hit.point };
    }
    return null;
  }

  count() {
    let triangles = 0, meshes = 0;
    const add = (root) => root.traverse((o) => { if (o.isMesh && o.geometry.index) { triangles += o.geometry.index.count / 3; meshes++; } });
    const lods = { far: 0, 0: 0, 1: 0 };
    for (const f of this.far) if (f.object && f.object.visible) { lods.far++; add(f.object); }
    for (const t of this.tiles) if (t.shown) { lods[t.shownLod]++; add(t.shown); }
    let trees = 0;
    for (const t of this.tiles) if (t.treeMesh && t.treeMesh.visible) trees += t.treeMesh.count;
    return { triangles, meshes, lods, trees, cached: this.cache.size, queued: this.queue.length, ...this.stats };
  }

  dispose() {
    this.group.traverse((o) => { if (o.isMesh) o.geometry.dispose(); });
    this.scene.remove(this.group); this.scene.remove(this.treeGroup); this.cache.clear();
  }
}
