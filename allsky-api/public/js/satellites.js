// Satellites overlay of the dashboard.
//
// satellites.json (allsky360-satellites, CelesTrak OMM records) is loaded
// once; the positions are computed here with satellite.js (SGP4, bundle
// js/satellite.bundle.min.js, global "Satellite") for the station and the
// exposure of the image. A satellite is only visible while the sun lights it
// and the sky is dark: in the Earth's shadow it is returned with lit = false
// (drawn faint). With the sun above SATELLITE_SUN_MAX_ALT the sky hides
// them all; the dashboard then draws every satellite faint.

const SATELLITE_SUN_MAX_ALT = -6;      // civil twilight: a brighter sky hides them
const SATELLITE_RELOAD_MS = 60 * 60 * 1000;
const SATELLITE_TRACK_STEP_S = 2;      // track resolution
const SATELLITE_TRACK_MAX_POINTS = 60;
// The quick test (start, middle, end of the exposure) keeps satellites up to
// this far below the limit: a LEO satellite moves up to ~1 deg/s
const SATELLITE_PROBE_MARGIN_DEG = 15;

let satelliteData = null;              // { group, timestamp, status, error, list: [{ name, satrec }] }
let satelliteLoadedAt = 0;
let satelliteLoading = null;
const satelliteCache = { key: '', passes: [] };

function satelliteLibAvailable() {
  return typeof Satellite !== 'undefined' && typeof Satellite.json2satrec === 'function';
}

// Loads satellites.json (again after SATELLITE_RELOAD_MS). Resolves to
// satelliteData, null without file or library.
async function loadSatellites(force = false) {
  if (!satelliteLibAvailable()) return null;
  if (!force && satelliteData && Date.now() - satelliteLoadedAt < SATELLITE_RELOAD_MS)
    return satelliteData;
  if (satelliteLoading) return satelliteLoading;
  satelliteLoading = (async () => {
    try {
      const resp = await fetch('satellites.json', { cache: 'no-cache' });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const d = await resp.json();
      const list = [];
      for (const omm of Array.isArray(d.satellites) ? d.satellites : []) {
        try {
          const satrec = Satellite.json2satrec(omm);
          if (satrec && !satrec.error)
            list.push({ name: String(omm.OBJECT_NAME || omm.NORAD_CAT_ID), satrec });
        } catch (_) { /* invalid record: skipped */ }
      }
      satelliteData = { group: d.group || '', timestamp: d.timestamp || 0,
                        status: d.status || '', error: d.error || '', list };
      satelliteLoadedAt = Date.now();
      satelliteCache.key = '';
    } catch (e) {
      console.warn('satellites.json not available:', e.message);
      satelliteData = null;
    } finally {
      satelliteLoading = null;
    }
    return satelliteData;
  })();
  return satelliteLoading;
}

// Look angles (deg, azimuth from north over east) and the ECI position (km)
// of a satellite at a moment; null if SGP4 fails or the object has decayed
function satelliteLookAngles(satrec, date, observer) {
  const pv = Satellite.propagate(satrec, date, { communityDecayCheckEnabled: true });
  if (!pv || !pv.position || typeof pv.position === 'boolean') return null;
  const ecf = Satellite.eciToEcf(pv.position, Satellite.gstime(date));
  const la = Satellite.ecfToLookAngles(observer, ecf);
  return { az: la.azimuth * 180 / Math.PI, alt: la.elevation * 180 / Math.PI, eci: pv.position };
}

// Satellites above minAltDeg during the exposure [tStart, tStart + spanS]
// (Unix seconds). Each: { name, lit, points: [{ az, alt }, or null where it
// is below minAltDeg] } in time order. Cached per image and setting: the
// overlay is redrawn on every mouse move.
function computeSatellitePasses(tStart, spanS, latDeg, lonDeg, heightM, minAltDeg) {
  if (!satelliteData || !satelliteLibAvailable()) return [];
  const key = [tStart, spanS, latDeg, lonDeg, heightM, minAltDeg, satelliteLoadedAt].join('|');
  if (satelliteCache.key === key) return satelliteCache.passes;

  const observer = {
    latitude: Satellite.degreesToRadians(latDeg),
    longitude: Satellite.degreesToRadians(lonDeg),
    height: (heightM || 0) / 1000
  };
  const span = Math.max(0, spanS || 0);
  const n = Math.min(SATELLITE_TRACK_MAX_POINTS,
                     Math.max(2, Math.ceil(span / SATELLITE_TRACK_STEP_S) + 1));
  const times = Array.from({ length: n }, (_, i) => new Date((tStart + span * i / (n - 1)) * 1000));
  const mid = new Date((tStart + span / 2) * 1000);
  const sunEci = Satellite.sunPos(Satellite.jday(mid)).rsun;

  const passes = [];
  for (const s of satelliteData.list) {
    const probe = [times[0], mid, times[n - 1]].map(t => satelliteLookAngles(s.satrec, t, observer));
    if (probe.every(p => !p || p.alt < minAltDeg - SATELLITE_PROBE_MARGIN_DEG)) continue;

    const points = times.map(t => {
      const p = satelliteLookAngles(s.satrec, t, observer);
      return p && p.alt >= minAltDeg ? { az: p.az, alt: p.alt } : null;
    });
    if (!points.some(Boolean)) continue;
    // Lit or in the Earth's shadow (umbra and the darker half of the
    // penumbra) in the middle of the exposure
    const m = probe[1] || probe.find(Boolean);
    const lit = Satellite.shadowFraction(sunEci, m.eci) < 0.5;
    passes.push({ name: s.name, lit, points });
  }
  satelliteCache.key = key;
  satelliteCache.passes = passes;
  return passes;
}

// Tooltip of the checkbox: group, number and age of the data
function satelliteInfoText(nowSec = Date.now() / 1000) {
  if (!satelliteLibAvailable()) return 'satellite.js bundle not loaded';
  if (!satelliteData) return 'No satellite data (satellites.json, allsky360-satellites.timer)';
  const d = satelliteData;
  let s = `${d.list.length} satellites, CelesTrak group "${d.group}"`;
  if (d.timestamp > 0) s += `, elements from ${formatDateTime(d.timestamp, { seconds: false })}`;
  if (d.status && d.status !== 'ok') s += ` · last download: ${d.status}${d.error ? ` (${d.error})` : ''}`;
  if (d.timestamp > 0 && nowSec - d.timestamp > 3 * 86400)
    s += ' · elements older than 3 days, positions inaccurate';
  return s;
}

// ── Earth shadow ────────────────────────────────────────────────────────
// For each direction of the sky: up to which height above the ground the
// line of sight runs in the Earth's shadow. A satellite in that direction
// below this height is not lit by the sun, so it cannot be seen. The shadow
// is the cylinder behind the Earth (radius = Earth radius, the same border
// as shadowFraction() = 0.5 for the satellites; the umbra cone narrows by
// only ~5 km per 1000 km). The atmosphere is not modelled: it widens the
// real shadow a little, so the borders are on the safe side.

const EARTH_SHADOW_RADIUS_KM = 6378.137;   // satellite.js earthRadius
const EARTH_SHADOW_BANDS_KM = [500, 1000, 2000];
const EARTH_SHADOW_STEP_ALT = 2;           // grid of the overlay, deg
const EARTH_SHADOW_STEP_AZ = 3;
const earthShadowCache = { key: '', grid: null };

// Observer (ECF km), local east/north/up axes and the sun direction (ECF,
// unit vector) for one moment
function earthShadowFrame(tSec, latDeg, lonDeg, heightM) {
  const date = new Date(tSec * 1000);
  const rs = Satellite.sunPos(Satellite.jday(date)).rsun;
  const s = Satellite.eciToEcf(rs, Satellite.gstime(date));
  const sl = Math.hypot(s.x, s.y, s.z);
  const sun = [s.x / sl, s.y / sl, s.z / sl];

  const lat = latDeg * Math.PI / 180, lon = lonDeg * Math.PI / 180;
  const a = 6378.137, f = 1 / 298.257223563, e2 = f * (2 - f);
  const sinLat = Math.sin(lat), cosLat = Math.cos(lat);
  const sinLon = Math.sin(lon), cosLon = Math.cos(lon);
  const N = a / Math.sqrt(1 - e2 * sinLat * sinLat);
  const h = (heightM || 0) / 1000;
  const obs = [(N + h) * cosLat * cosLon, (N + h) * cosLat * sinLon, (N * (1 - e2) + h) * sinLat];
  return {
    obs, sun,
    east:  [-sinLon, cosLon, 0],
    north: [-sinLat * cosLon, -sinLat * sinLon, cosLat],
    up:    [cosLat * cosLon, cosLat * sinLon, sinLat]
  };
}

// Height (km above the ellipsoid, approx.) up to which the line of sight
// az/alt (deg) stays in the shadow from the observer on: 0 if the observer
// is lit, Infinity straight towards the antisolar point
function earthShadowHeight(fr, azDeg, altDeg) {
  const az = azDeg * Math.PI / 180, al = altDeg * Math.PI / 180;
  const ce = Math.cos(al) * Math.sin(az), cn = Math.cos(al) * Math.cos(az), cu = Math.sin(al);
  const d = [0, 1, 2].map(i => ce * fr.east[i] + cn * fr.north[i] + cu * fr.up[i]);
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const os = dot(fr.obs, fr.sun), ds = dot(d, fr.sun);
  const po = fr.obs.map((v, i) => v - os * fr.sun[i]);   // parts across the shadow axis
  const pd = d.map((v, i) => v - ds * fr.sun[i]);
  const R2 = EARTH_SHADOW_RADIUS_KM * EARTH_SHADOW_RADIUS_KM;
  const c = dot(po, po) - R2;
  if (os >= 0 || c >= 0) return 0;                       // observer in sunlight
  const qa = dot(pd, pd);
  if (qa < 1e-12) return Infinity;
  const qb = 2 * dot(po, pd);
  const t = (-qb + Math.sqrt(qb * qb - 4 * qa * c)) / (2 * qa);   // leaves the cylinder
  const p = fr.obs.map((v, i) => v + t * d[i]);
  const r = Math.hypot(p[0], p[1], p[2]);
  // Earth radius below the point (WGS84, geocentric latitude)
  const e2 = 0.00669437999014, cos2 = 1 - (p[2] / r) ** 2;
  const rEarth = 6378.137 * Math.sqrt((1 - e2) / (1 - e2 * cos2));
  return r - rEarth;
}

// Shadow heights on the az/alt grid for one moment, cached:
// grid.h[i][j] at alt = i * STEP_ALT, az = j * STEP_AZ
function earthShadowGrid(tSec, latDeg, lonDeg, heightM) {
  if (!satelliteLibAvailable()) return null;
  const key = [tSec, latDeg, lonDeg, heightM].join('|');
  if (earthShadowCache.key === key) return earthShadowCache.grid;
  const fr = earthShadowFrame(tSec, latDeg, lonDeg, heightM);
  const nAlt = Math.round(90 / EARTH_SHADOW_STEP_ALT) + 1;
  const nAz = Math.round(360 / EARTH_SHADOW_STEP_AZ) + 1;
  const h = [];
  for (let i = 0; i < nAlt; i++) {
    const row = new Float64Array(nAz);
    for (let j = 0; j < nAz; j++)
      row[j] = earthShadowHeight(fr, j * EARTH_SHADOW_STEP_AZ, i * EARTH_SHADOW_STEP_ALT);
    h.push(row);
  }
  const grid = { frame: fr, nAlt, nAz, h, observerLit: earthShadowHeight(fr, 0, 90) === 0 };
  earthShadowCache.key = key;
  earthShadowCache.grid = grid;
  return grid;
}

// Highest apogee (km) of the loaded satellites: above this shadow height a
// direction has no lit satellite of the group at all
function satelliteMaxApogeeKm() {
  if (!satelliteData || !satelliteData.list.length) return 0;
  let m = 0;
  for (const s of satelliteData.list)
    if (Number.isFinite(s.satrec.alta)) m = Math.max(m, s.satrec.alta * EARTH_SHADOW_RADIUS_KM);
  return m;
}
