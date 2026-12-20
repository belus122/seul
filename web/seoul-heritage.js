// SEOUL HERITAGE GENESIS - web integration module (three.js).
//
// Streams the heritage layer written by the pipeline (output/heritage) next to the terrain and roads:
//   - 250 m tiles, three LODs each, picked by distance from the camera (with hysteresis); a tile keeps its
//     current LOD on screen until the wanted one has arrived
//   - one shared PBR material per material name, built once from manifest.materials and the shared textures;
//     the textures referenced inside each tile are never downloaded (URL modifier -> 1x1 pixel)
//   - tomb sculptures and trees are instanced (one InstancedMesh per prototype primitive and tile)
//   - every registered heritage item is a pin (THREE.Points, coloured by category), modelled or not
//   - pick(raycaster) returns the registry record of what was clicked (vertex attribute _FEATURE_ID ->
//     the tile's feature table -> registry id)
//
// World frame = the terrain's: x east, y up, z south, metres, same origin.
//
// Usage:
//   const heritage = await SeoulHeritage.load({ scene, GLTFLoader, baseUrl: '../output/heritage/' });
//   function frame() { heritage.update(camera); renderer.render(scene, camera); }
//   const info = heritage.pick(raycaster);   // { item, feature, site } or null

import { BufferAttribute, BufferGeometry, Color, DoubleSide, Group, InstancedMesh, LoadingManager, Matrix4, MeshStandardMaterial,
         Points, PointsMaterial, Quaternion, RepeatWrapping, SRGBColorSpace, TextureLoader, Vector3 } from 'three';

const BLANK = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';
export const CATEGORY_COLOURS = { A: 0xd9482b, B: 0x3f8f4a, C: 0x8a6d3b, D: 0xb07ad0, E: 0xe0a21a, F: 0x2f6fc0, G: 0x6c7a89, N: 0x2aa38a };

export class SeoulHeritage {
  static async load(options) {
    const base = options.baseUrl;
    const [manifest, registry] = await Promise.all([
      fetch(base + 'manifest.json').then((r) => { if (!r.ok) throw new Error('heritage manifest not found'); return r.json(); }),
      fetch(base + 'registry.json').then((r) => r.json()),
    ]);
    return new SeoulHeritage({ ...options, manifest, registry });
  }

  constructor({ scene, GLTFLoader, baseUrl, manifest, registry, hysteresis = 0.12, maxConcurrentLoads = 6, cacheSize = 60,
                treeDistance = 2200, sculptureDistance = 900 }) {
    Object.assign(this, { scene, baseUrl, manifest, registry, hysteresis, maxConcurrentLoads, cacheSize, treeDistance, sculptureDistance });
    const manager = new LoadingManager();
    manager.setURLModifier((url) => (/\.(jpg|png)$/i.test(url) ? BLANK : url));
    this.loader = new GLTFLoader(manager);
    this.size = manifest.tile_size_m;
    this.lodDistances = manifest.lod_distances_m;
    this.group = new Group(); this.group.name = 'SeoulHeritage';
    this.propGroup = new Group(); this.propGroup.name = 'SeoulHeritageProps';
    scene.add(this.group, this.propGroup);
    this.items = new Map(registry.items.map((r) => [r.id, r]));
    this.tiles = manifest.tiles.map((t) => ({ ...t, cx: t.x + this.size / 2, cz: t.z + this.size / 2,
      shown: null, shownLod: -1, wantedLod: -2, loading: new Set(), props: null, propState: 0, distance: Infinity }));
    this.cache = new Map(); this.queue = []; this.active = 0; this.stats = { loaded: 0, failed: 0 };
    this.materials = this._buildMaterials();
    this.prototypes = {};      // kind -> { lod0: [{geometry, material}], lod1: [...] } (loaded on demand)
    this.protoPromises = {};
    this.pins = this._buildPins();
    this.historical = this._buildHistorical();
  }

  // ------------------------------------------------------------------ materials
  _buildMaterials() {
    const tl = new TextureLoader();
    const tex = {};
    const get = (name, kind) => {
      const key = name + kind;
      if (!tex[key]) {
        const t = tl.load(this.baseUrl + this.manifest.textures_path + name + '_' + kind + '.jpg');
        t.wrapS = t.wrapT = RepeatWrapping; t.anisotropy = 4;
        if (kind === 'albedo') t.colorSpace = SRGBColorSpace;
        tex[key] = t;
      }
      return tex[key];
    };
    const out = {};
    for (const [name, m] of Object.entries(this.manifest.materials)) {
      const p = { roughness: m.roughness, metalness: m.metalness, transparent: m.transparent, opacity: m.opacity };
      if (m.transparent || name.startsWith('foliage')) p.side = DoubleSide;
      if (m.texture) {
        p.map = get(m.texture, 'albedo'); p.normalMap = get(m.texture, 'normal');
        p.color = new Color(...m.factor);
      } else p.color = new Color(...m.color);
      if (m.transparent) p.depthWrite = false;
      const mat = new MeshStandardMaterial(p);
      if (name === 'grass' || name === 'soil' || name === 'earthwork') {  // draped ground: keep it on top of the terrain mesh
        mat.polygonOffset = true; mat.polygonOffsetFactor = -2; mat.polygonOffsetUnits = -4;
      }
      out['HER_' + name] = mat;
    }
    return out;
  }

  _share(root) {
    root.traverse((o) => {
      if (!o.isMesh) return;
      const shared = this.materials[o.material.name];
      if (shared) {
        if (o.material.map) o.material.map.dispose();
        if (o.material.normalMap) o.material.normalMap.dispose();
        o.material.dispose(); o.material = shared;
        if (shared.transparent) o.renderOrder = 3;
      }
    });
  }

  // ------------------------------------------------------------------ registry pins and historical markers
  _buildPins() {
    const pos = [], col = [], ids = [];
    for (const r of this.registry.items) {
      if (!r.world || r.world[1] === null) continue;
      pos.push(r.world[0], r.world[1] + 6, r.world[2]);
      const c = new Color(CATEGORY_COLOURS[r.category] || 0xffffff);
      col.push(c.r, c.g, c.b); ids.push(r.id);
    }
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
    g.setAttribute('color', new BufferAttribute(new Float32Array(col), 3));
    const pts = new Points(g, new PointsMaterial({ size: 9, sizeAttenuation: false, vertexColors: true, depthTest: false, transparent: true }));
    pts.renderOrder = 8; pts.userData.ids = ids; pts.name = 'HeritagePins';
    this.scene.add(pts);
    return pts;
  }

  _buildHistorical() {
    const list = (this.registry.historical || []).filter((h) => h.world);
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(new Float32Array(list.flatMap((h) => [h.world[0], h.world[1] + 6, h.world[2]])), 3));
    const pts = new Points(g, new PointsMaterial({ size: 12, sizeAttenuation: false, color: 0xffffff, depthTest: false, transparent: true, opacity: 0.9 }));
    pts.renderOrder = 9; pts.userData.items = list; pts.name = 'HeritageHistorical'; pts.visible = false;
    this.scene.add(pts);
    return pts;
  }

  // ------------------------------------------------------------------ streaming
  _wanted(tile, cam) {
    const dx = Math.max(Math.abs(cam.x - tile.cx) - this.size / 2, 0);
    const dz = Math.max(Math.abs(cam.z - tile.cz) - this.size / 2, 0);
    const dy = Math.max(cam.y - (tile.h_max ?? 0), 0);
    const d = Math.hypot(dx, dz, dy);
    tile.distance = d;
    const n = this.lodDistances.length;
    let lod = -1;
    for (let i = 0; i < n; i++) {
      const edge = this.lodDistances[i] * (tile.wantedLod > i || tile.wantedLod < 0 ? 1 - this.hysteresis : 1 + this.hysteresis);
      if (d < edge) { lod = i; break; }
    }
    if (lod < 0 || !tile.lods.length) return -1;
    for (const l of tile.lods) if (l >= lod) return l;
    return tile.lods[tile.lods.length - 1];
  }

  update(camera) {
    const cam = camera.position;
    for (const tile of this.tiles) {
      const lod = this._wanted(tile, cam);
      if (lod !== tile.wantedLod) {
        tile.wantedLod = lod;
        if (lod < 0) this._hide(tile); else this._request(tile, lod);
      }
      if (tile.instances) this._updateProps(tile);
    }
    this.queue.sort((a, b) => a.tile.distance - b.tile.distance);
    this._pump();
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
      this._share(root);
      let feats = null;
      root.traverse((o) => { if (o.userData && o.userData.features) feats = o.userData.features; });
      root.userData.features = feats || [];
      root.userData.tile = tile.id;
      root.updateMatrixWorld(true); root.matrixAutoUpdate = false;
      if (tile.wantedLod === lod) this._show(tile, lod, root); else this._store(tile.id + '/' + lod, root);
      this.stats.loaded++; this._pump();
    }, undefined, () => {
      this.active--; this.stats.failed++; tile.loading.delete(lod);
      if (tile.wantedLod === lod) tile.wantedLod = -2;
      this._pump();
    });
  }

  _show(tile, lod, object) { this._hide(tile); tile.shown = object; tile.shownLod = lod; this.group.add(object); }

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

  // ------------------------------------------------------------------ instanced props
  _prototype(kind, lod) {
    const k = kind + '/' + lod;
    if (!this.protoPromises[k]) {
      this.protoPromises[k] = new Promise((resolve) => {
        this.loader.load(this.baseUrl + this.manifest.props_path + this.manifest.props[kind]['lod' + lod], (gltf) => {
          const parts = [];
          gltf.scene.updateMatrixWorld(true);
          gltf.scene.traverse((o) => {
            if (!o.isMesh) return;
            const geo = o.geometry.clone().applyMatrix4(o.matrixWorld);
            const mat = this.materials[o.material.name] || o.material;
            parts.push({ geometry: geo, material: mat });
          });
          resolve(parts);
        }, undefined, () => resolve([]));
      });
    }
    return this.protoPromises[k];
  }

  _updateProps(tile) {
    const near = tile.distance < this.treeDistance;
    if (near && tile.propState === 0) { tile.propState = 1; this._loadProps(tile); }
    if (tile.props) {
      tile.props.visible = near;
      for (const m of tile.props.children) m.visible = m.userData.tree ? near : tile.distance < this.sculptureDistance;
    }
  }

  async _loadProps(tile) {
    try {
      const items = await (await fetch(this.baseUrl + this.manifest.instances_path + tile.id + '.json')).json();
      const byKind = {};
      for (const it of items) (byKind[it[0]] = byKind[it[0]] || []).push(it);
      const group = new Group();
      const m = new Matrix4(), q = new Quaternion(), up = new Vector3(0, 1, 0);
      for (const [kind, list] of Object.entries(byKind)) {
        const tree = kind === 'pine' || kind === 'broad';
        const parts = await this._prototype(kind, tree ? 1 : 0);
        for (const { geometry, material } of parts) {
          const im = new InstancedMesh(geometry, material, list.length);
          list.forEach(([, x, y, z, rot, s], i) => {
            q.setFromAxisAngle(up, rot);
            m.compose(new Vector3(x, y, z), q, new Vector3(s, s, s));
            im.setMatrixAt(i, m);
          });
          im.userData.tree = tree; im.userData.items = list;
          group.add(im);
        }
      }
      tile.props = group; tile.propState = 2;
      this.propGroup.add(group);
    } catch (e) { tile.propState = 0; }
  }

  // ------------------------------------------------------------------ picking and info
  pick(raycaster) {
    raycaster.params.Points = { threshold: 12 };
    const hits = raycaster.intersectObjects([this.group, this.pins], true);
    for (const h of hits) {
      if (h.object === this.pins) {
        if (!this.pins.visible) continue;
        const id = this.pins.userData.ids[h.index];
        return { item: this.items.get(id), feature: null, point: h.point };
      }
      const attr = h.object.geometry.attributes._feature_id;
      if (!attr || !h.face) continue;
      const fid = attr.getX(h.face.a);
      let root = h.object;
      while (root && !(root.userData && root.userData.features && root.userData.tile)) root = root.parent;
      const feature = root ? root.userData.features[fid] : null;
      if (!feature) continue;
      return { item: this.items.get(feature.item) || null, feature, site: this.items.get(feature.site) || null, point: h.point };
    }
    return null;
  }

  sites() { return this.manifest.sites; }

  count() {
    let triangles = 0, meshes = 0;
    this.group.traverse((o) => { if (o.isMesh && o.geometry.index) { triangles += o.geometry.index.count / 3; meshes++; } });
    let instances = 0;
    this.propGroup.traverse((o) => { if (o.isInstancedMesh && o.visible) instances += o.count; });
    const lods = {};
    for (const t of this.tiles) lods[t.shownLod] = (lods[t.shownLod] || 0) + 1;
    return { triangles, meshes, instances, lods, cached: this.cache.size, queued: this.queue.length, ...this.stats };
  }

  dispose() {
    for (const g of [this.group, this.propGroup]) {
      g.traverse((o) => { if (o.isMesh) o.geometry.dispose(); });
      this.scene.remove(g);
    }
    this.scene.remove(this.pins, this.historical);
    this.cache.clear();
  }
}
