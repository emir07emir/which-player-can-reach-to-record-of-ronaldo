import type {
  CompareRequestPayload,
  CompareResponse,
  HealthResponse,
  LeaderboardEntry,
  PlayerInfo,
} from "./types";

const API_BASE = "/api";

let searchAbortController: AbortController | null = null;
let compareAbortController: AbortController | null = null;

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    const errText = await response.text();
    throw new Error(`API Hatası (${response.status}): ${errText || response.statusText}`);
  }
  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>(`${API_BASE}/health`);
}

export async function fetchLeaderboard(): Promise<LeaderboardEntry[]> {
  return requestJson<LeaderboardEntry[]>(`${API_BASE}/leaderboard`);
}

/**
 * AJAX Otomatik Tamamlama Araması:
 * Kullanıcı her harf yazdığında önceki bekleyen HTTP isteğini iptal eder (AbortController),
 * böylece yarış durumu (race condition) oluşmaz.
 */
export async function searchPlayersAjax(
  query: string,
  activeOnly = false,
  limit = 18
): Promise<PlayerInfo[]> {
  if (searchAbortController) {
    searchAbortController.abort();
  }
  searchAbortController = new AbortController();

  const params = new URLSearchParams({
    q: query,
    active_only: String(activeOnly),
    limit: String(limit),
  });

  return requestJson<PlayerInfo[]>(`${API_BASE}/players?${params.toString()}`, {
    signal: searchAbortController.signal,
  });
}

/**
 * Seçilen tüm oyuncular için FastAPI üzerinden canlı XGBoost + Monte Carlo simülasyonu çalıştırır.
 */
export async function comparePlayersAjax(
  payload: CompareRequestPayload
): Promise<CompareResponse> {
  if (compareAbortController) {
    compareAbortController.abort();
  }
  compareAbortController = new AbortController();

  return requestJson<CompareResponse>(`${API_BASE}/compare`, {
    method: "POST",
    body: JSON.stringify(payload),
    signal: compareAbortController.signal,
  });
}
