/**
 * Three.js WebGL renderer synchronized 1-to-1 with real MuJoCo WASM `MjModel` & `MjData`.
 * Runs natively in Z-up (`camera.up = [0, 0, 1]`) so MuJoCo transforms map directly with zero swizzling.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export const CAMERA_PRESETS = {
  broadcast: { pos: [0.82, -0.78, 0.72], target: [0.0, 0.0, 0.09] },
  white:     { pos: [0.00, -0.72, 0.56], target: [0.0, 0.03, 0.04] },
  black:     { pos: [0.00,  0.72, 0.56], target: [0.0, -0.03, 0.04] },
  overhead:  { pos: [0.00, -0.02, 0.88], target: [0.0, 0.00, 0.02] },
  side:      { pos: [0.76,  0.00, 0.42], target: [0.0, 0.00, 0.08] },
};

export class MuJoCoThreeRenderer {
  constructor(containerEl, mujoco, model, data, sceneMeta) {
    this.container = containerEl;
    this.mujoco = mujoco;
    this.model = model;
    this.data = data;
    this.sceneMeta = sceneMeta;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x131722);
    this.scene.fog = new THREE.Fog(0x131722, 2.2, 5.5);

    const w = Math.max(200, containerEl.clientWidth);
    const h = Math.max(180, containerEl.clientHeight);

    this.camera = new THREE.PerspectiveCamera(44, w / h, 0.02, 20.0);
    this.camera.up.set(0, 0, 1);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    containerEl.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.minDistance = 0.28;
    this.controls.maxDistance = 2.4;
    this.controls.maxPolarAngle = Math.PI * 0.49;

    this.setCameraPreset('broadcast');
    this._setupLights();

    this.geomEntries = []; // { geomId, mesh }
    this.clockLedMeshes = { white: null, black: null };
    this._tmpMat4 = new THREE.Matrix4();
    this._tmpQuat = new THREE.Quaternion();
    this._buildMuJoCoGeoms();
    this._buildBoardOverlay();

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this._boardPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -sceneMeta.board_top_z);

    this._onResize = () => this.resize();
    window.addEventListener('resize', this._onResize);
    if (typeof ResizeObserver !== 'undefined') {
      this._ro = new ResizeObserver(() => this.resize());
      this._ro.observe(containerEl);
    }
  }

  dispose() {
    window.removeEventListener('resize', this._onResize);
    if (this._ro) this._ro.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
  }

  resize() {
    const w = Math.max(200, this.container.clientWidth);
    const h = Math.max(180, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setCameraPreset(name) {
    const p = CAMERA_PRESETS[name] || CAMERA_PRESETS.broadcast;
    this.camera.position.set(p.pos[0], p.pos[1], p.pos[2]);
    this.controls.target.set(p.target[0], p.target[1], p.target[2]);
    this.controls.update();
  }

  _setupLights() {
    const hemi = new THREE.HemisphereLight(0xf1f5ff, 0x262b38, 0.78);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfff7ea, 1.45);
    key.position.set(0.85, -0.75, 1.55);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 0.2;
    key.shadow.camera.far = 4.2;
    const d = 0.72;
    key.shadow.camera.left = -d;
    key.shadow.camera.right = d;
    key.shadow.camera.top = d;
    key.shadow.camera.bottom = -d;
    key.shadow.bias = -0.0005;
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0xc2dcff, 0.55);
    rim.position.set(-0.9, 0.85, 1.1);
    this.scene.add(rim);
  }

  _buildMuJoCoMeshGeometry(meshId) {
    const m = this.model;
    const vAdr = m.mesh_vertadr[meshId];
    const vNum = m.mesh_vertnum[meshId];
    const fAdr = m.mesh_faceadr[meshId];
    const fNum = m.mesh_facenum[meshId];

    const positions = new Float32Array(vNum * 3);
    const srcVerts = m.mesh_vert;
    for (let i = 0; i < vNum * 3; i++) {
      positions[i] = srcVerts[vAdr * 3 + i];
    }

    const indices = new Uint32Array(fNum * 3);
    const srcFaces = m.mesh_face;
    for (let i = 0; i < fNum * 3; i++) {
      indices[i] = srcFaces[fAdr * 3 + i];
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setIndex(new THREE.BufferAttribute(indices, 1));
    geom.computeVertexNormals();
    return geom;
  }

  _buildMuJoCoGeoms() {
    const m = this.model;
    const GT = this.mujoco.mjtGeom;
    const OBJ_GEOM = this.mujoco.mjtObj.mjOBJ_GEOM.value;

    const wLedId = this.mujoco.mj_name2id(m, OBJ_GEOM, this.sceneMeta.clock_leds.white);
    const bLedId = this.mujoco.mj_name2id(m, OBJ_GEOM, this.sceneMeta.clock_leds.black);

    const meshGeoCache = new Map();

    for (let g = 0; g < m.ngeom; g++) {
      // Skip hidden collision-only geoms (group >= 3)
      const grp = m.geom_group[g];
      if (grp >= 3) continue;

      const gtype = m.geom_type[g];
      const sx = m.geom_size[g * 3];
      const sy = m.geom_size[g * 3 + 1];
      const sz = m.geom_size[g * 3 + 2];

      let geometry = null;
      let isFloor = false;

      if (gtype === GT.mjGEOM_PLANE.value) {
        geometry = new THREE.PlaneGeometry(6.0, 6.0);
        isFloor = true;
      } else if (gtype === GT.mjGEOM_BOX.value) {
        geometry = new THREE.BoxGeometry(sx * 2, sy * 2, sz * 2);
      } else if (gtype === GT.mjGEOM_SPHERE.value) {
        geometry = new THREE.SphereGeometry(sx, 20, 14);
      } else if (gtype === GT.mjGEOM_CYLINDER.value) {
        geometry = new THREE.CylinderGeometry(sx, sx, sy * 2, 24);
        geometry.rotateX(Math.PI / 2); // Align Three.js Y-axis to MuJoCo Z-axis
      } else if (gtype === GT.mjGEOM_CAPSULE.value) {
        geometry = new THREE.CapsuleGeometry(sx, sy * 2, 8, 16);
        geometry.rotateX(Math.PI / 2);
      } else if (gtype === GT.mjGEOM_MESH.value) {
        const meshId = m.geom_dataid[g];
        if (!meshGeoCache.has(meshId)) {
          meshGeoCache.set(meshId, this._buildMuJoCoMeshGeometry(meshId));
        }
        geometry = meshGeoCache.get(meshId);
      } else {
        continue;
      }

      const r = m.geom_rgba[g * 4];
      const gr = m.geom_rgba[g * 4 + 1];
      const b = m.geom_rgba[g * 4 + 2];
      const a = m.geom_rgba[g * 4 + 3];
      if (a <= 0.01) continue;

      const color = new THREE.Color(r, gr, b);
      let roughness = 0.48;
      let metalness = 0.08;
      if (isFloor) {
        color.setHex(0x1b202d);
        roughness = 0.85;
        metalness = 0.05;
      } else if (
        gtype === GT.mjGEOM_BOX.value &&
        Math.abs(r - 0.90) < 0.03 &&
        Math.abs(gr - 0.83) < 0.03 &&
        Math.abs(b - 0.70) < 0.03
      ) {
        // Slightly warmer maple for light squares so white Staunton pieces pop clearly in 3D
        color.setRGB(0.80, 0.69, 0.53);
        roughness = 0.62;
        metalness = 0.02;
      } else if (gtype === GT.mjGEOM_MESH.value) {
        // Satin lacquer look for Staunton pieces & powder-coated KUKA Agilus castings
        const isOrange = r > 0.8 && gr > 0.3 && b < 0.2;
        const isWhitePiece = r > 0.88 && gr > 0.85 && b > 0.78;
        if (isWhitePiece) color.setRGB(0.98, 0.97, 0.94);
        roughness = isOrange ? 0.34 : (isWhitePiece ? 0.28 : 0.30);
        metalness = isOrange ? 0.16 : 0.08;
      }

      const mat = new THREE.MeshStandardMaterial({
        color,
        roughness,
        metalness,
        transparent: a < 0.99,
        opacity: a,
      });

      const mesh = new THREE.Mesh(geometry, mat);
      mesh.castShadow = !isFloor;
      mesh.receiveShadow = true;
      mesh.userData = { geomId: g, bodyId: m.geom_bodyid[g] };
      this.scene.add(mesh);
      this.geomEntries.push({ geomId: g, mesh });

      if (g === wLedId) this.clockLedMeshes.white = mesh;
      if (g === bLedId) this.clockLedMeshes.black = mesh;
    }
  }

  _buildBoardOverlay() {
    // 64 subtle interactive square highlight overlays right on the board surface
    this.squareOverlays = [];
    this.legalDots = [];
    const s = this.sceneMeta.square_size;
    const z = this.sceneMeta.board_top_z + 0.0007;

    const tileGeo = new THREE.PlaneGeometry(s * 0.96, s * 0.96);
    const dotGeo = new THREE.RingGeometry(s * 0.14, s * 0.22, 24);

    for (let sq = 0; sq < 64; sq++) {
      const f = sq & 7;
      const r = sq >> 3;
      const x = (f - 3.5) * s;
      const y = (r - 3.5) * s;

      const tMat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.0,
        depthWrite: false,
      });
      const tile = new THREE.Mesh(tileGeo, tMat);
      tile.position.set(x, y, z);
      this.scene.add(tile);
      this.squareOverlays.push(tile);

      const dMat = new THREE.MeshBasicMaterial({
        color: 0x22c55e,
        transparent: true,
        opacity: 0.0,
        depthWrite: false,
      });
      const dot = new THREE.Mesh(dotGeo, dMat);
      dot.position.set(x, y, z + 0.0003);
      this.scene.add(dot);
      this.legalDots.push(dot);
    }
  }

  updateBoardHighlights({ selectedSq = -1, legalTargets = [], lastFrom = -1, lastTo = -1, checkSq = -1 }) {
    const legalSet = new Set(legalTargets);
    for (let sq = 0; sq < 64; sq++) {
      const tile = this.squareOverlays[sq];
      const dot = this.legalDots[sq];

      if (sq === selectedSq) {
        tile.material.color.setHex(0x38bdf8);
        tile.material.opacity = 0.42;
      } else if (sq === checkSq) {
        tile.material.color.setHex(0xef4444);
        tile.material.opacity = 0.46;
      } else if (sq === lastFrom || sq === lastTo) {
        tile.material.color.setHex(0xf59e0b);
        tile.material.opacity = 0.28;
      } else {
        tile.material.opacity = 0.0;
      }

      dot.material.opacity = legalSet.has(sq) ? 0.85 : 0.0;
    }
  }

  setActiveClockLed(activeColor, rejected = false) {
    for (const col of ['white', 'black']) {
      const mesh = this.clockLedMeshes[col];
      if (!mesh) continue;
      if (col === activeColor) {
        if (rejected) {
          mesh.material.color.setHex(0xff3b30);
          mesh.material.emissive.setHex(0xaa1111);
        } else {
          mesh.material.color.setHex(0x22c55e);
          mesh.material.emissive.setHex(0x16803c);
        }
      } else {
        mesh.material.color.setHex(0x22262e);
        mesh.material.emissive.setHex(0x000000);
      }
    }
  }

  /**
   * Convert a mouse click on the Three.js canvas to a chess square (0..63) or -1 if outside the 8x8 board.
   */
  pickBoardSquare(clientX, clientY) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);

    const hitPt = new THREE.Vector3();
    if (!this.raycaster.ray.intersectPlane(this._boardPlane, hitPt)) return -1;

    const s = this.sceneMeta.square_size;
    const half = 4 * s;
    if (Math.abs(hitPt.x) > half || Math.abs(hitPt.y) > half) return -1;
    const f = Math.min(7, Math.max(0, Math.floor(hitPt.x / s + 4)));
    const r = Math.min(7, Math.max(0, Math.floor(hitPt.y / s + 4)));
    return r * 8 + f;
  }

  syncAndRender() {
    const xpos = this.data.geom_xpos;
    const xmat = this.data.geom_xmat;
    const mat4 = this._tmpMat4;
    const quat = this._tmpQuat;

    for (let i = 0; i < this.geomEntries.length; i++) {
      const { geomId, mesh } = this.geomEntries[i];
      const pOff = geomId * 3;
      const mOff = geomId * 9;

      mesh.position.set(xpos[pOff], xpos[pOff + 1], xpos[pOff + 2]);
      mat4.set(
        xmat[mOff],     xmat[mOff + 1], xmat[mOff + 2], 0,
        xmat[mOff + 3], xmat[mOff + 4], xmat[mOff + 5], 0,
        xmat[mOff + 6], xmat[mOff + 7], xmat[mOff + 8], 0,
        0,              0,              0,              1,
      );
      quat.setFromRotationMatrix(mat4);
      mesh.quaternion.copy(quat);
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
