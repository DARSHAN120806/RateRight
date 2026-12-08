/**
 * api.js - Centralized API access layer.
 * All HTTP communication with the FastAPI backend flows through this file.
 */

// Dynamic API base resolution
function getApiBase() {
  const custom = localStorage.getItem("FREIGHT_API_BASE");
  if (custom && custom.trim().startsWith("http")) {
    return custom.trim().replace(/\/+$/, "");
  }
  const { hostname, port, origin } = window.location;
  if (["localhost", "127.0.0.1"].includes(hostname) && ["3000", "5500"].includes(port)) {
    return "http://localhost:8000";
  }
  return origin;
}

function setApiBase(url) {
  if (url && url.trim().startsWith("http")) {
    const clean = url.trim().replace(/\/+$/, "");
    localStorage.setItem("FREIGHT_API_BASE", clean);
  } else {
    localStorage.removeItem("FREIGHT_API_BASE");
  }
  return getApiBase();
}

async function apiCall(path, options = {}) {
  const base = getApiBase();
  const url = `${base}${path}`;
  try {
    const res = await fetch(url, options);
    if (!res.ok) {
      let errDetail = `${res.status} ${res.statusText}`;
      const rawText = await res.text();
      try {
        const d = JSON.parse(rawText).detail;
        if (typeof d === "string") errDetail = d;
        else if (d && d.message) errDetail = d.message + (d.missing_fields ? ` (${d.missing_fields.join(", ")})` : "");
        else if (d) errDetail = JSON.stringify(d);
      } catch (_) {
        if (rawText) errDetail = rawText.slice(0, 300);
      }
      const error = new Error(errDetail);
      error.status = res.status;
      throw error;
    }
    return await res.json();
  } catch (err) {
    console.error(`API Call failed: ${path}`, err);
    throw err;
  }
}

const api = {
  /**
   * Post an invoice file to the audit pipeline
   */
  extract: (file, extractor = "auto") => {
    const form = new FormData();
    form.append("file", file);
    return apiCall(`/api/extract?extractor=${encodeURIComponent(extractor)}`, { method: "POST", body: form });
  },

  /** Re-validate user-edited fields (order exists, vendor matches, line items add up). */
  check: (payload) => apiCall("/api/check", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }),

  /** Run gate + Model 1 + Model 2 on confirmed fields. */
  score: (payload) => apiCall("/api/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }),

  /** Download the explainable audit verdict as a PDF (returns {blob, filename}). */
  reportPdf: async (result) => {
    const res = await fetch(`${getApiBase()}/api/report`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(result),
    });
    if (!res.ok) {
      let msg = `${res.status} ${res.statusText}`;
      try { const d = (await res.json()).detail; if (typeof d === "string") msg = d; } catch (_) { /* keep status text */ }
      throw new Error(msg);
    }
    const m = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") || "");
    return { blob: await res.blob(), filename: m ? m[1] : "RateRight_Audit.pdf" };
  },

  extractors: () => apiCall("/api/extractors"),

  /** Logistics hubs (city, state) for the city dropdowns. */
  hubs: () => apiCall("/api/hubs"),

  /** Latest audits for the dashboard table. */
  recentAudits: (limit = 20) => apiCall(`/api/audits/recent?limit=${encodeURIComponent(limit)}`),

  /** Live diesel price + Open-Meteo weather for a route and date. */
  context: (origin, dest, shipDate, transitDays) => {
    const q = new URLSearchParams({ origin_hub_id: origin, dest_hub_id: dest });
    if (shipDate) q.set("ship_date", shipDate);
    if (transitDays) q.set("transit_days", transitDays);
    return apiCall(`/api/context?${q}`);
  },

  /**
   * Fetch aggregate audit analytics
   */
  dashboard: (n = 300) => apiCall(`/api/dashboard?n=${encodeURIComponent(n)}`),

  /**
   * Fetch real-time vendor risk leaderboard
   */
  vendors: () => apiCall("/api/vendors"),

  /**
   * Calculate pre-shipment cost estimate via Model 1
   */
  quote: (payload) => apiCall("/api/quote", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }),

  /**
   * Liveness and database connectivity health check
   */
  health: () => apiCall("/api/health"),

  getBaseUrl: () => getApiBase(),
  setBaseUrl: (url) => setApiBase(url),
};
