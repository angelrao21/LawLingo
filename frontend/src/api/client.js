const API_BASE = "";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const msg = (data && data.detail) || (typeof data === "string" ? data : `Request failed (${res.status})`);
    throw new Error(msg);
  }
  return data;
}

export const api = {
  getHealth: () => request("/api/health"),
  getSampleQueries: () => request("/api/sample-queries"),
  getDatasetsStats: () => request("/api/datasets/stats"),
  getModelsMetadata: () => request("/api/models/metadata"),
  getBenchmarks: () => request("/api/benchmarks"),
  getLLMStatus: () => request("/api/llm/status"),
  getLLMHistory: (limit = 25) => request(`/api/llm/history?limit=${limit}`),

  nlpSearch: (payload) =>
    request("/api/nlp/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  compareSearch: (payload) =>
    request("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  submitLLMJob: (payload) =>
    request("/api/llm/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getLLMJob: (jobId) => request(`/api/llm/jobs/${jobId}`),

  analyzePdf: (file, summarySentences = 5) => {
    const form = new FormData();
    form.append("file", file);
    return request(`/api/analyze/pdf?summary_sentences=${summarySentences}`, {
      method: "POST",
      body: form,
    });
  },

  analyzeText: (payload) =>
    request("/api/analyze/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  analyzeSamplePdf: (docKey) =>
    request(`/api/demo/analyze-sample/${encodeURIComponent(docKey)}`, {
      method: "POST",
    }),

  nlpLab: (payload) =>
    request("/api/nlp/lab", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  translateText: (payload) =>
    request("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  assistantChat: (payload) =>
    request("/api/assistant/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  assistantReset: (sessionId) =>
    request("/api/assistant/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    }),

  listCases: ({ search = "", year = "", limit = 20, offset = 0 } = {}) => {
    const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (search) params.set("search", search);
    if (year) params.set("year", String(year));
    return request(`/api/cases?${params.toString()}`);
  },

  getJudgment: (caseId) => request(`/api/judgment/${encodeURIComponent(caseId)}`),
  getJudgmentCitations: (caseId) => request(`/api/judgment/${encodeURIComponent(caseId)}/citations`),
  getCitationNetwork: (caseId = "", limit = 25) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (caseId) params.set("case_id", caseId);
    return request(`/api/citations/network?${params.toString()}`);
  },
};
