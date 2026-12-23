// Loading Rocketbox motion-capture clips (FBX, "static" takes: the root stays in place), without helper tracks.
import { FBXLoader } from "three/addons/loaders/FBXLoader.js";
import * as THREE from "three";

const mgr = new THREE.LoadingManager();
mgr.setURLModifier((u) => (u.toLowerCase().endsWith(".tga") ? "data:," : u));
export const FBX = new FBXLoader(mgr);
const cache = new Map();
export function loadClip(base, name) {
  if (!cache.has(name)) {
    cache.set(name, FBX.loadAsync(`${base}rb/anim/${name}.fbx`).then((o) => {
      const c = o.animations[0];
      c.name = name;
      c.tracks = c.tracks.filter((t) => !t.name.startsWith("Bip01_Footsteps") && !t.name.startsWith("MotionExtractionHelper")
        && t.name !== "Bip01.position" && !t.name.endsWith(".scale"));
      return c;
    }));
  }
  return cache.get(name);
}
