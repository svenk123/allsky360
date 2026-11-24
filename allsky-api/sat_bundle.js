// Browser bundle of satellite.js (SGP4) for the satellites overlay of the
// dashboard: npm run build -> public/js/satellite.bundle.min.js (global
// "Satellite"). The modules are imported directly from dist/: the package
// entry also loads its WASM bulk propagator, which needs node:worker_threads
// and does not bundle for the browser. The package exports only ".", so the
// paths go through node_modules.
export { json2satrec } from './node_modules/satellite.js/dist/io.js';
export { propagate, gstime } from './node_modules/satellite.js/dist/propagation.js';
export { eciToEcf, ecfToLookAngles, degreesToRadians } from './node_modules/satellite.js/dist/transforms.js';
export { sunPos } from './node_modules/satellite.js/dist/sun.js';
export { shadowFraction } from './node_modules/satellite.js/dist/shadow.js';
export { jday } from './node_modules/satellite.js/dist/ext.js';
