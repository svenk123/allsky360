// Satellites overlay of the dashboard.
//
// satellites.json (allsky360-satellites, CelesTrak OMM records) is loaded
// once; the positions are computed here with satellite.js (SGP4, bundle
// js/satellite.bundle.min.js, global "Satellite") for the station and the
// exposure of the image. A satellite is only visible while the sun lights it
// and the sky is dark: in the Earth's shadow it is returned with lit = false
// (drawn faint); with the sun above SATELLITE_SUN_MAX_ALT the caller draws
// nothing.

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
