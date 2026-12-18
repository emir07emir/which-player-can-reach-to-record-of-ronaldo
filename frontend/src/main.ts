import {
  comparePlayersAjax,
  fetchHealth,
  searchPlayersAjax,
} from "./api";
import {
  buildColorMap,
  RONALDO_COLOR,
  renderStitchSvgChart,
} from "./charts";
import type {
  CompareResponse,
  PlayerComparison,
  PlayerInfo,
  RonaldoBenchmark,
} from "./types";

const DEFAULT_ROSTER_IDS: number[] = [
  342229, // Kylian Mbappé
  418560, // Erling Haaland
  937958, // Lamine Yamal
  28003,  // Lionel Messi
  38253,  // Robert Lewandowski
  132098, // Harry Kane
  371998, // Vinícius Jr.
];

// Arama kutusuna tıklandığında hızlı keşif için öne çıkarılan popüler futbolcular
const SUGGESTED_STAR_QUERIES = [
  "Arda Güler",
  "Kenan Yıldız",
  "Victor Osimhen",
  "Mohamed Salah",
  "Jude Bellingham",
  "Mauro Icardi",
  "Julián Alvarez",
  "Lautaro Martínez",
  "Karim Benzema",
  "Neymar",
  "Zlatan Ibrahimović",
  "Cristiano Ronaldo",
];

interface WorkbenchState {
  rosterIds: number[];
  focusedPlayerId: number | null;
  retireAge: number;
  pacePct: number;
  injuryMultiplier: number;
  nSimulations: number;
  lateCareerMove: boolean;
  overlayAll: boolean;
  latestResponse: CompareResponse | null;
  latestBenchmark: RonaldoBenchmark | null;
  dropdownPlayers: PlayerInfo[];
  highlightedDropdownIdx: number;
  suggestedCache: PlayerInfo[];
}

const state: WorkbenchState = {
  rosterIds: [...DEFAULT_ROSTER_IDS],
  focusedPlayerId: 342229,
  retireAge: 41,
  pacePct: 100,
  injuryMultiplier: 1.0,
  nSimulations: 5000,
  lateCareerMove: true,
  overlayAll: true, // Varsayılan olarak tüm seçili oyuncuları grafikte kıyasla!
  latestResponse: null,
  latestBenchmark: null,
  dropdownPlayers: [],
  highlightedDropdownIdx: -1,
  suggestedCache: [],
};

const dom = {
  telemetryStrip: document.getElementById("telemetry-strip") as HTMLElement,
  ajaxStatusBadge: document.getElementById("ajax-status-badge") as HTMLElement,
  errorBanner: document.getElementById("error-banner") as HTMLElement,
  rosterCountLabel: document.getElementById("roster-count-label") as HTMLElement,
  clearRosterBtn: document.getElementById("clear-roster-btn") as HTMLButtonElement,
  restoreDefaultsBtn: document.getElementById("restore-defaults-btn") as HTMLButtonElement,

  searchInput: document.getElementById("player-search-input") as HTMLInputElement,
  searchClearBtn: document.getElementById("search-clear-btn") as HTMLButtonElement,
  searchDropdown: document.getElementById("search-dropdown") as HTMLElement,
  playerChips: document.getElementById("player-chips") as HTMLElement,
  overlayAllCheckbox: document.getElementById("overlay-all-checkbox") as HTMLInputElement,

  resetScenarioBtn: document.getElementById("reset-scenario-btn") as HTMLButtonElement,
  presetBtns: Array.from(document.querySelectorAll<HTMLButtonElement>(".chip-preset")),
  retireAgeSlider: document.getElementById("retire-age-slider") as HTMLInputElement,
  retireAgeVal: document.getElementById("retire-age-val") as HTMLElement,
  paceMultSlider: document.getElementById("pace-mult-slider") as HTMLInputElement,
  paceMultVal: document.getElementById("pace-mult-val") as HTMLElement,
  injuryMultSlider: document.getElementById("injury-mult-slider") as HTMLInputElement,
  injuryMultVal: document.getElementById("injury-mult-val") as HTMLElement,
  simCountSelect: document.getElementById("sim-count-select") as HTMLSelectElement,
  lateMoveCheckbox: document.getElementById("late-move-checkbox") as HTMLInputElement,

  duelPlayerName: document.getElementById("duel-player-name") as HTMLElement,
  duelPlayerMeta: document.getElementById("duel-player-meta") as HTMLElement,
  duelProb: document.getElementById("duel-prob") as HTMLElement,
  duelProjected: document.getElementById("duel-projected") as HTMLElement,
  duelCurrent: document.getElementById("duel-current") as HTMLElement,
  duelRonaldoSameAge: document.getElementById("duel-ronaldo-same-age") as HTMLElement,
  duelGapNote: document.getElementById("duel-gap-note") as HTMLElement,

  chartVerdict: document.getElementById("chart-verdict") as HTMLElement,
  chartLegend: document.getElementById("chart-legend") as HTMLElement,
  trajectorySvg: document.getElementById("trajectory-chart") as unknown as SVGSVGElement,
  chartTooltip: document.getElementById("chart-tooltip") as HTMLElement,
  tooltipAge: document.getElementById("tooltip-age") as HTMLElement,
  tooltipRows: document.getElementById("tooltip-rows") as HTMLElement,

  milestonePost30: document.getElementById("milestone-post30") as HTMLElement,
  milestoneRemaining: document.getElementById("milestone-remaining") as HTMLElement,
  milestoneCi: document.getElementById("milestone-ci") as HTMLElement,

  contendersTbody: document.getElementById("contenders-tbody") as HTMLElement,

  methodologyModal: document.getElementById("methodology-modal") as HTMLElement,
  openMethodologyBtn: document.getElementById("open-methodology-btn") as HTMLButtonElement,
  closeMethodologyBtn: document.getElementById("close-methodology-btn") as HTMLButtonElement,
  modalDoneBtn: document.getElementById("modal-done-btn") as HTMLButtonElement,
  modalMaeStat: document.getElementById("modal-mae-stat") as HTMLElement,
};

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatPctTr(prob: number): string {
  const digits = prob > 0 && prob < 0.1 ? 2 : 1;
  return `%${prob.toFixed(digits).replace(".", ",")}`;
}

function formatInjuryLabel(mult: number): string {
  const numStr = mult.toFixed(2).replace(".", ",");
  if (mult <= 0.75) return `${numStr}× (Dayanıklı)`;
  if (mult >= 1.25) return `${numStr}× (Yüksek Risk)`;
  return `${numStr}× (Normal)`;
}

function getRonaldoAtAge(benchmark: RonaldoBenchmark, age: number): number {
  const clamped = Math.max(17, Math.min(41, age));
  const found = benchmark.cumulative_by_age.find((r) => r.age === clamped);
  return found ? found.cumulative_goals : benchmark.record_goals;
}

function computePlayerPost30Goals(comp: PlayerComparison): number {
  let goalsAt29 = 0;
  for (const h of comp.historical_curve) {
    if (h.age <= 29) {
      goalsAt29 = Math.max(goalsAt29, h.historical_goals);
    }
  }
  for (const p of comp.projected_curve) {
    if (p.age <= 29) {
      goalsAt29 = Math.max(goalsAt29, Math.round(p.mean_goals));
    }
  }
  return Math.max(0, comp.summary.expected_final_goals - goalsAt29);
}

function setError(message: string | null): void {
  if (!message) {
    dom.errorBanner.hidden = true;
    dom.errorBanner.textContent = "";
    return;
  }
  dom.errorBanner.hidden = false;
  dom.errorBanner.textContent = message;
}

function renderEmptyWorkbench(): void {
  dom.rosterCountLabel.textContent = "0 futbolcu";
  dom.playerChips.innerHTML = `
    <div class="empty-roster-box">
      Henüz futbolcu seçilmedi. Yukarıdaki arama kutusuna tıklayarak istediğiniz futbolcuları ekleyip karşılaştırın.
    </div>
  `;

  dom.duelPlayerName.textContent = "Futbolcu Seçin";
  dom.duelPlayerMeta.textContent = "—";
  dom.duelProb.textContent = "—";
  dom.duelProjected.textContent = "—";
  dom.duelCurrent.textContent = "—";
  dom.duelRonaldoSameAge.textContent = "—";
  dom.duelGapNote.textContent =
    "Arama kutusundan en az 1 futbolcu seçtiğinizde Monte Carlo projeksiyonu burada gösterilir.";

  dom.chartVerdict.textContent =
    "Grafikte karşılaştırma yapmak için sol panelden futbolcu arayıp ekleyin.";
  dom.chartLegend.innerHTML = `
    <div class="legend-pill legend-pill-ronaldo">
      <span class="dot" style="background:${RONALDO_COLOR}"></span>
      <span class="text-label-sm">C. Ronaldo (991)</span>
    </div>
  `;

  dom.milestonePost30.textContent = "Ronaldo 30+: 506 gol";
  dom.milestoneRemaining.textContent = "—";
  dom.milestoneCi.textContent = "—";

  dom.contendersTbody.innerHTML = `
    <tr>
      <td colspan="8" class="table-loading">
        Karşılaştırma listesi boş. Arama kutusundan istediğiniz futbolcuları ekleyin veya "Varsayılanlar" butonuna tıklayın.
      </td>
    </tr>
  `;

  if (state.latestBenchmark) {
    renderStitchSvgChart(
      dom.trajectorySvg,
      dom.chartTooltip,
      dom.tooltipAge,
      dom.tooltipRows,
      state.latestBenchmark,
      null,
      [],
      new Map(),
      state.overlayAll,
      state.retireAge
    );
  }
}

/**
 * Sol paneldeki oyuncu chip'lerini oluşturur. TÜM oyuncular (varsayılanlar dahil) × ile çıkarılabilir!
 */
function renderChips(
  comparisons: PlayerComparison[],
  colorMap: Map<number, string>
): void {
  dom.rosterCountLabel.textContent = `${comparisons.length} futbolcu`;
  if (comparisons.length === 0) {
    renderEmptyWorkbench();
    return;
  }

  dom.playerChips.innerHTML = comparisons
    .map((comp) => {
      const p = comp.player;
      const isSelected = p.player_id === state.focusedPlayerId;
      const color = colorMap.get(p.player_id) ?? "#1D4ED8";
      return `
        <button
          type="button"
          class="chip-player ${isSelected ? "is-selected" : ""}"
          data-focus-id="${p.player_id}"
          aria-pressed="${isSelected}"
          title="${escapeHtml(p.name)} odakla"
        >
          <span class="chip-color-dot" style="background:${color}"></span>
          <span>${escapeHtml(p.name)}</span>
          <span class="chip-remove-x" data-remove-id="${p.player_id}" title="${escapeHtml(p.name)} listeden çıkar">×</span>
        </button>
      `;
    })
    .join("");
}

/**
 * Grafik üstü tıklanabilir çoklu oyuncu lejantını oluşturur.
 */
function renderLegend(
  comparisons: PlayerComparison[],
  focused: PlayerComparison,
  colorMap: Map<number, string>
): void {
  const pills: string[] = [
    `
      <div class="legend-pill legend-pill-ronaldo">
        <span class="dot" style="background:${RONALDO_COLOR}"></span>
        <span class="text-label-sm">C. Ronaldo (991)</span>
      </div>
    `,
  ];

  const listToRender = state.overlayAll ? comparisons : [focused];
  for (const comp of listToRender) {
    const pid = comp.player.player_id;
    if (pid === 8198) continue;
    const isFocused = pid === focused.player.player_id;
    const color = colorMap.get(pid) ?? "#1D4ED8";
    pills.push(`
      <button
        type="button"
        class="legend-pill ${isFocused ? "legend-pill-focused" : ""}"
        data-focus-id="${pid}"
        title="${escapeHtml(comp.player.name)} odakla"
      >
        <span class="dot" style="background:${color}"></span>
        <span class="text-label-sm ${isFocused ? "text-on-secondary-container" : ""}">
          ${escapeHtml(comp.player.name)} (${comp.summary.expected_final_goals})
        </span>
      </button>
    `);
  }

  dom.chartLegend.innerHTML = pills.join("");
}

function renderWorkbenchFromResponse(resp: CompareResponse): void {
  const { benchmark, comparisons } = resp;
  state.latestBenchmark = benchmark;

  if (comparisons.length === 0) {
    renderEmptyWorkbench();
    return;
  }

  const sortedComps = [...comparisons].sort((a, b) => {
    if (b.summary.prob_reach_991 !== a.summary.prob_reach_991) {
      return b.summary.prob_reach_991 - a.summary.prob_reach_991;
    }
    return b.summary.expected_final_goals - a.summary.expected_final_goals;
  });

  const focused =
    comparisons.find((c) => c.player.player_id === state.focusedPlayerId) ??
    sortedComps[0];
  state.focusedPlayerId = focused.player.player_id;

  const colorMap = buildColorMap(sortedComps, state.focusedPlayerId);

  renderChips(sortedComps, colorMap);
  renderLegend(sortedComps, focused, colorMap);

  // 1) Duel Summary Card
  const fp = focused.player;
  const fs = focused.summary;
  const rAtSameAge = getRonaldoAtAge(benchmark, fp.age_int);
  const diffAtAge = fs.current_goals - rAtSameAge;
  const diffAtAgeStr = diffAtAge >= 0 ? `+${diffAtAge}` : `${diffAtAge}`;
  const probStr = formatPctTr(fs.prob_reach_991);

  const statusSuffix = fp.is_active ? "" : " · Emekli/Pasif";
  dom.duelPlayerName.textContent = fp.name;
  dom.duelPlayerMeta.textContent = `${fp.age_int} yaş · ${fp.club}${statusSuffix}`;
  dom.duelProb.textContent = probStr;
  dom.duelProjected.textContent = String(fs.expected_final_goals);
  dom.duelCurrent.textContent = String(fs.current_goals);
  dom.duelRonaldoSameAge.textContent = `${rAtSameAge} (${diffAtAgeStr})`;

  const remaining = Math.max(0, benchmark.record_goals - fs.current_goals);

  if (fp.player_id === 8198) {
    dom.duelGapNote.textContent =
      "Cristiano Ronaldo 991 gollük referans rekorun sahibidir.";
    dom.chartVerdict.textContent =
      "Cristiano Ronaldo 17–41 yaş arasında resmi kulüp ve milli maçlarda toplam 991 gole ulaşarak modelin referans barajını oluşturur.";
  } else if (!fp.is_active) {
    dom.duelGapNote.textContent = `Aktif futbol kariyeri tamamlandığı için gelecek sezon simülasyonu uygulanmadı (Kariyer toplamı: ${fs.current_goals} gol).`;
    dom.chartVerdict.textContent = `${fp.name} aktif kariyerini ${fs.current_goals} resmi golle tamamladı (991 gol rekorunun ${remaining} gol gerisinde).`;
  } else if (fp.age_int >= state.retireAge) {
    dom.duelGapNote.textContent = `Seçilen hedef emeklilik yaşı (${state.retireAge}), oyuncunun mevcut yaşından (${fp.age_int}) küçük veya eşit olduğu için ek sezon simüle edilmedi.`;
    dom.chartVerdict.textContent = `${fp.name} (${fp.age_int} yaş) için ek sezon projeksiyonu görmek üzere Hedef Emeklilik Yaşı kaydırıcısını ${fp.age_int + 1}+ yaşa yükseltin.`;
  } else {
    const yearsLeft = Math.max(1, state.retireAge - fp.age_int);
    const neededPerYear = (remaining / yearsLeft).toFixed(1).replace(".", ",");
    dom.duelGapNote.textContent =
      remaining > 0
        ? `991 gol barajına ulaşmak için kalan ${remaining} gol; ${state.retireAge} yaşına kadar yıllık ortalama ${neededPerYear} gol gerektiriyor.`
        : `991 gol barajına ulaşıldı.`;

    dom.chartVerdict.textContent = `${fp.name}, %${state.pacePct} tempo ve ${state.retireAge} yaş emeklilik varsayımında Çift XGBoost + Monte Carlo projeksiyonuna göre kariyerini ortalama ${fs.expected_final_goals} golle tamamlıyor (991 olasılığı: ${probStr}).`;
  }

  // 2) Dynamic Milestones under Chart
  const ronaldoAt29 = getRonaldoAtAge(benchmark, 29);
  const ronaldoPost30 = benchmark.record_goals - ronaldoAt29;
  const playerPost30 = computePlayerPost30Goals(focused);
  const shortFocusedName = fp.name.split(" ").slice(-1)[0] || fp.name;

  dom.milestonePost30.textContent =
    fp.player_id === 8198
      ? `Ronaldo 30+: ${ronaldoPost30} gol`
      : `${shortFocusedName}: ${playerPost30} · Ronaldo: ${ronaldoPost30}`;
  dom.milestoneRemaining.textContent = `${remaining} gol`;
  dom.milestoneCi.textContent = `${fs.p10_final_goals} – ${fs.p90_final_goals} gol`;

  // 3) Interactive Stitch SVG Trajectory Chart
  renderStitchSvgChart(
    dom.trajectorySvg,
    dom.chartTooltip,
    dom.tooltipAge,
    dom.tooltipRows,
    benchmark,
    focused,
    sortedComps,
    colorMap,
    state.overlayAll,
    state.retireAge
  );

  // 4) Full-Width Comparison Table
  dom.contendersTbody.innerHTML = sortedComps
    .map((comp) => {
      const p = comp.player;
      const s = comp.summary;
      const isSelected = p.player_id === state.focusedPlayerId;
      const dotColor = colorMap.get(p.player_id) ?? "#1D4ED8";
      const rAgeGoals = getRonaldoAtAge(benchmark, p.age_int);
      const diff = s.current_goals - rAgeGoals;
      const diffStr = diff >= 0 ? `+${diff}` : `${diff}`;
      const diffClass = diff >= 0 ? "diff-pos" : "diff-neg";

      const upcoming = comp.season_breakdown.slice(0, 3);
      const annualPace =
        upcoming.length > 0
          ? Math.round(
              upcoming.reduce((acc, x) => acc + x.expected_total_season_goals, 0) /
                upcoming.length
            )
          : p.is_active
            ? p.last_season_goals
            : 0;

      const rowProbStr = formatPctTr(s.prob_reach_991);
      const probFillClass =
        s.prob_reach_991 >= 5
          ? "prob-fill-high"
          : s.prob_reach_991 >= 0.5
            ? "prob-fill-mid"
            : "prob-fill-low";
      const probTextClass =
        s.prob_reach_991 >= 5
          ? "text-secondary"
          : s.prob_reach_991 >= 0.5
            ? "text-primary"
            : "text-muted";
      const barWidth =
        s.prob_reach_991 > 0
          ? Math.min(100, Math.max(6, s.prob_reach_991 * 2.2))
          : 2;

      const clubLabel = p.is_active ? p.club : `${p.club} (Emekli/Pasif)`;

      return `
        <tr class="${isSelected ? "is-selected" : ""}" data-row-id="${p.player_id}" aria-selected="${isSelected}">
          <td>
            <div class="table-player-wrap">
              <span class="row-indicator" style="background:${dotColor}"></span>
              <div>
                <span class="table-player-name">${escapeHtml(p.name)}</span>
                <span class="table-player-club">${escapeHtml(clubLabel)}</span>
              </div>
            </div>
          </td>
          <td class="align-right text-mono-md">${p.age_int}</td>
          <td class="align-right text-mono-md">${s.current_goals}</td>
          <td class="align-right text-mono-md text-muted">
            <span>${rAgeGoals}</span>
            <span class="diff-badge ${diffClass}">${diffStr}</span>
          </td>
          <td class="align-right text-mono-md">${annualPace}</td>
          <td class="align-right text-mono-md">
            <strong>${s.expected_final_goals}</strong>
            <span class="text-mono-sm text-muted"> (${s.p10_final_goals}–${s.p90_final_goals})</span>
          </td>
          <td class="align-right text-mono-md ${probTextClass}">
            <div class="prob-cell-inner">
              <div class="prob-track">
                <div class="prob-fill ${probFillClass}" style="width: ${barWidth}%"></div>
              </div>
              <span>${rowProbStr}</span>
            </div>
          </td>
          <td class="align-right">
            <button
              type="button"
              class="btn-row-remove"
              data-remove-id="${p.player_id}"
              title="${escapeHtml(p.name)} listeden çıkar"
              aria-label="${escapeHtml(p.name)} listeden çıkar"
            >×</button>
          </td>
        </tr>
      `;
    })
    .join("");
}

async function syncSimulationAjax(): Promise<void> {
  setError(null);

  if (state.rosterIds.length === 0) {
    state.latestResponse = null;
    renderEmptyWorkbench();
    dom.telemetryStrip.textContent =
      "Hedef Baraj: 991 Gol (C. Ronaldo) · Karşılaştırmak için futbolcu ekleyin";
    return;
  }

  const t0 = performance.now();
  try {
    const resp = await comparePlayersAjax({
      player_ids: state.rosterIds,
      n_simulations: state.nSimulations,
      retirement_age: state.retireAge,
      injury_risk_multiplier: Number(state.injuryMultiplier.toFixed(2)),
      late_career_move: state.lateCareerMove,
      form_multiplier: Number((state.pacePct / 100).toFixed(2)),
    });

    const dt = Math.round(performance.now() - t0);
    state.latestResponse = resp;
    renderWorkbenchFromResponse(resp);

    const totalPaths = (
      resp.comparisons.length * state.nSimulations
    ).toLocaleString("tr-TR");
    dom.telemetryStrip.textContent = `Hedef Baraj: 991 Gol (C. Ronaldo) · ${totalPaths} Monte Carlo Yolu (${dt} ms AJAX)`;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      return;
    }
    setError(
      err instanceof Error
        ? `Simülasyon servisine ulaşılamadı: ${err.message}. Lütfen FastAPI sunucusunun (port 8000) çalıştığından emin olun.`
        : "Bilinmeyen bir ağ hatası oluştu."
    );
  }
}

let sliderTimer: number | undefined;
function scheduleAjaxSync(delayMs = 130): void {
  window.clearTimeout(sliderTimer);
  sliderTimer = window.setTimeout(() => {
    void syncSimulationAjax();
  }, delayMs);
}

function removePlayerFromRoster(pid: number): void {
  state.rosterIds = state.rosterIds.filter((id) => id !== pid);
  if (state.focusedPlayerId === pid) {
    state.focusedPlayerId = state.rosterIds.length > 0 ? state.rosterIds[0] : null;
  }
  void syncSimulationAjax();
}

function addOrFocusPlayer(pid: number): void {
  if (!state.rosterIds.includes(pid)) {
    if (state.rosterIds.length >= 20) {
      setError("Aynı anda en fazla 20 futbolcu kıyaslanabilir. Önce listeden bir oyuncuyu çıkarın.");
      return;
    }
    state.rosterIds.push(pid);
  }
  state.focusedPlayerId = pid;
  closeSearchDropdown();
  dom.searchInput.value = "";
  dom.searchClearBtn.hidden = true;
  void syncSimulationAjax();
}

/* ==========================================================================
   26.925 Futbolcu AJAX Otomatik Tamamlama Araması & Klavye Navigasyonu
   ========================================================================== */
let searchTimer: number | undefined;

function closeSearchDropdown(): void {
  dom.searchDropdown.hidden = true;
  dom.searchInput.setAttribute("aria-expanded", "false");
  state.highlightedDropdownIdx = -1;
}

async function loadSuggestedStars(): Promise<PlayerInfo[]> {
  if (state.suggestedCache.length > 0) {
    return state.suggestedCache;
  }
  try {
    const batches = await Promise.all(
      SUGGESTED_STAR_QUERIES.map((q) => searchPlayersAjax(q, false, 1))
    );
    // Not: searchPlayersAjax tek AbortController paylaştığı için sıralı veya toplu listeden çekelim:
    const seen = new Set<number>();
    const list: PlayerInfo[] = [];
    for (const b of batches) {
      if (b[0] && !seen.has(b[0].player_id)) {
        seen.add(b[0].player_id);
        list.push(b[0]);
      }
    }
    if (list.length >= 4) {
      state.suggestedCache = list;
      return list;
    }
  } catch {
    // Fallback: boş sorguyla en çok gol atan oyuncuları çek
  }
  const topList = await searchPlayersAjax("", false, 24);
  state.suggestedCache = topList;
  return topList;
}

function renderSearchDropdown(results: PlayerInfo[], headingText: string): void {
  state.dropdownPlayers = results;
  state.highlightedDropdownIdx = results.length > 0 ? 0 : -1;

  if (results.length === 0) {
    dom.searchDropdown.innerHTML = `
      <div class="search-section-label">${escapeHtml(headingText)}</div>
      <div class="search-status-msg">Eşleşen futbolcu bulunamadı. Farklı bir isim veya kulüp deneyin.</div>
    `;
    dom.searchDropdown.hidden = false;
    dom.searchInput.setAttribute("aria-expanded", "true");
    return;
  }

  const rowsHtml = results
    .map((p, idx) => {
      const inRoster = state.rosterIds.includes(p.player_id);
      const isHighlighted = idx === state.highlightedDropdownIdx;
      const statusTag = p.is_active
        ? ""
        : `<span class="search-opt-tag">Emekli/Pasif</span>`;
      const ctaText = inRoster ? "✓ Listede (Odakla)" : "+ Kıyaslamaya Ekle";
      return `
        <button
          type="button"
          class="search-option ${inRoster ? "is-in-roster" : ""} ${
            isHighlighted ? "is-highlighted" : ""
          }"
          data-add-id="${p.player_id}"
          data-opt-idx="${idx}"
          role="option"
          aria-selected="${isHighlighted}"
        >
          <div>
            <span class="search-opt-name">${escapeHtml(p.name)}${statusTag}</span>
            <span class="search-opt-meta">${escapeHtml(p.club)} · ${p.age_int} yaş · ${escapeHtml(p.sub_position || p.position)}</span>
          </div>
          <div class="search-opt-right">
            <span class="search-opt-goals">${p.current_goals} gol</span>
            <span class="search-opt-cta">${ctaText}</span>
          </div>
        </button>
      `;
    })
    .join("");

  dom.searchDropdown.innerHTML = `
    <div class="search-section-label">${escapeHtml(headingText)}</div>
    ${rowsHtml}
  `;
  dom.searchDropdown.hidden = false;
  dom.searchInput.setAttribute("aria-expanded", "true");
}

function updateDropdownHighlight(): void {
  const buttons = dom.searchDropdown.querySelectorAll<HTMLButtonElement>(".search-option");
  buttons.forEach((btn, idx) => {
    const active = idx === state.highlightedDropdownIdx;
    btn.classList.toggle("is-highlighted", active);
    btn.setAttribute("aria-selected", String(active));
    if (active) {
      btn.scrollIntoView({ block: "nearest" });
    }
  });
}

async function openDefaultSuggestions(): Promise<void> {
  dom.searchDropdown.innerHTML = `<div class="search-status-msg">Önerilen futbolcular yükleniyor...</div>`;
  dom.searchDropdown.hidden = false;
  try {
    const topList = await searchPlayersAjax("", false, 30);
    // Önce henüz listede olmayan popüler yıldızları göster, sonra listedekileri
    const notInRoster = topList.filter((p) => !state.rosterIds.includes(p.player_id));
    const inRoster = topList.filter((p) => state.rosterIds.includes(p.player_id));
    renderSearchDropdown(
      [...notInRoster, ...inRoster].slice(0, 16),
      "Hızlı Ekle — En Golcü & Popüler Futbolcular (26.925 oyuncu içinde yazarak arayın)"
    );
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") return;
    dom.searchDropdown.innerHTML = `<div class="search-status-msg">Arama servisine ulaşılamadı (FastAPI port 8000 kontrol edin).</div>`;
  }
}

function runLiveSearchQuery(rawQuery: string): void {
  const q = rawQuery.trim();
  dom.searchClearBtn.hidden = q.length === 0;
  window.clearTimeout(searchTimer);

  if (q.length === 0) {
    void openDefaultSuggestions();
    return;
  }

  dom.searchDropdown.innerHTML = `<div class="search-status-msg">"${escapeHtml(q)}" aranıyor...</div>`;
  dom.searchDropdown.hidden = false;

  searchTimer = window.setTimeout(async () => {
    try {
      const players = await searchPlayersAjax(q, false, 16);
      renderSearchDropdown(players, `"${q}" için arama sonuçları (Enter ile ekle)`);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      dom.searchDropdown.innerHTML = `<div class="search-status-msg">Arama sırasında ağ hatası oluştu.</div>`;
    }
  }, 130);
}

function updatePresetActiveState(): void {
  for (const btn of dom.presetBtns) {
    const pVal = Number(btn.dataset.preset);
    const iVal = Number(btn.dataset.injury ?? "1.0");
    const isMatch =
      pVal === state.pacePct && Math.abs(iVal - state.injuryMultiplier) < 0.02;
    btn.classList.toggle("is-active", isMatch);
  }
}

function bindEvents(): void {
  // Listeyi tamamen temizle -> kendi sıfırdan kıyaslamanı kur!
  dom.clearRosterBtn.addEventListener("click", () => {
    state.rosterIds = [];
    state.focusedPlayerId = null;
    void syncSimulationAjax();
    dom.searchInput.focus();
    void openDefaultSuggestions();
  });

  // Varsayılan 7 yıldız adayı geri yükle
  dom.restoreDefaultsBtn.addEventListener("click", () => {
    state.rosterIds = [...DEFAULT_ROSTER_IDS];
    state.focusedPlayerId = DEFAULT_ROSTER_IDS[0];
    void syncSimulationAjax();
  });

  // Chip tıklaması: Odak değiştir veya herhangi bir oyuncuyu listeden çıkar
  dom.playerChips.addEventListener("click", (ev) => {
    const removeEl = (ev.target as HTMLElement).closest<HTMLElement>("[data-remove-id]");
    if (removeEl) {
      ev.stopPropagation();
      removePlayerFromRoster(Number(removeEl.dataset.removeId));
      return;
    }

    const chipBtn = (ev.target as HTMLElement).closest<HTMLButtonElement>("[data-focus-id]");
    if (!chipBtn) return;
    state.focusedPlayerId = Number(chipBtn.dataset.focusId);
    if (state.latestResponse) {
      renderWorkbenchFromResponse(state.latestResponse);
    }
  });

  // Grafik üstü lejant pill'ine tıklayınca odak değiştir
  dom.chartLegend.addEventListener("click", (ev) => {
    const pill = (ev.target as HTMLElement).closest<HTMLButtonElement>("[data-focus-id]");
    if (!pill) return;
    state.focusedPlayerId = Number(pill.dataset.focusId);
    if (state.latestResponse) {
      renderWorkbenchFromResponse(state.latestResponse);
    }
  });

  // Tablo satırına tıklayınca odakla veya sağdaki × butonuna tıklayınca sil
  dom.contendersTbody.addEventListener("click", (ev) => {
    const remBtn = (ev.target as HTMLElement).closest<HTMLButtonElement>("[data-remove-id]");
    if (remBtn) {
      ev.stopPropagation();
      removePlayerFromRoster(Number(remBtn.dataset.removeId));
      return;
    }

    const tr = (ev.target as HTMLElement).closest<HTMLTableRowElement>("[data-row-id]");
    if (!tr) return;
    state.focusedPlayerId = Number(tr.dataset.rowId);
    if (state.latestResponse) {
      renderWorkbenchFromResponse(state.latestResponse);
    }
  });

  // Tüm seçili oyuncuları grafikte aynı anda çizme anahtarı
  dom.overlayAllCheckbox.addEventListener("change", () => {
    state.overlayAll = dom.overlayAllCheckbox.checked;
    if (state.latestResponse) {
      renderWorkbenchFromResponse(state.latestResponse);
    }
  });

  // Arama kutusu: Tıklanınca önerileri aç, yazdıkça tüm 26.925 oyuncuda ara
  dom.searchInput.addEventListener("focus", () => {
    if (dom.searchInput.value.trim().length === 0) {
      void openDefaultSuggestions();
    } else if (state.dropdownPlayers.length > 0) {
      dom.searchDropdown.hidden = false;
    }
  });

  dom.searchInput.addEventListener("input", () => {
    runLiveSearchQuery(dom.searchInput.value);
  });

  dom.searchClearBtn.addEventListener("click", () => {
    dom.searchInput.value = "";
    dom.searchClearBtn.hidden = true;
    dom.searchInput.focus();
    void openDefaultSuggestions();
  });

  // Klavye navigasyonu: ArrowDown, ArrowUp, Enter, Escape
  dom.searchInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      closeSearchDropdown();
      return;
    }
    if (dom.searchDropdown.hidden || state.dropdownPlayers.length === 0) {
      return;
    }
    if (ev.key === "ArrowDown") {
      ev.preventDefault();
      state.highlightedDropdownIdx =
        (state.highlightedDropdownIdx + 1) % state.dropdownPlayers.length;
      updateDropdownHighlight();
    } else if (ev.key === "ArrowUp") {
      ev.preventDefault();
      state.highlightedDropdownIdx =
        (state.highlightedDropdownIdx - 1 + state.dropdownPlayers.length) %
        state.dropdownPlayers.length;
      updateDropdownHighlight();
    } else if (ev.key === "Enter") {
      ev.preventDefault();
      const chosen =
        state.dropdownPlayers[Math.max(0, state.highlightedDropdownIdx)];
      if (chosen) {
        addOrFocusPlayer(chosen.player_id);
      }
    }
  });

  dom.searchDropdown.addEventListener("click", (ev) => {
    const opt = (ev.target as HTMLElement).closest<HTMLButtonElement>("[data-add-id]");
    if (!opt) return;
    addOrFocusPlayer(Number(opt.dataset.addId));
  });

  document.addEventListener("click", (ev) => {
    if (
      !dom.searchDropdown.hidden &&
      !(ev.target as HTMLElement).closest(".search-wrapper")
    ) {
      closeSearchDropdown();
    }
  });

  // Global Escape tuşu ile modal veya arama menüsünü kapat
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (!dom.methodologyModal.hidden) {
        dom.methodologyModal.hidden = true;
      }
      if (!dom.searchDropdown.hidden) {
        closeSearchDropdown();
      }
    }
  });

  // Senaryo Kaydırıcıları (Emeklilik, Tempo, Sakatlık)
  dom.retireAgeSlider.addEventListener("input", () => {
    state.retireAge = Number(dom.retireAgeSlider.value);
    dom.retireAgeVal.textContent = `${state.retireAge} yaş`;
    scheduleAjaxSync();
  });

  dom.paceMultSlider.addEventListener("input", () => {
    state.pacePct = Number(dom.paceMultSlider.value);
    dom.paceMultVal.textContent = `%${state.pacePct}`;
    updatePresetActiveState();
    scheduleAjaxSync();
  });

  dom.injuryMultSlider.addEventListener("input", () => {
    state.injuryMultiplier = Number(dom.injuryMultSlider.value);
    dom.injuryMultVal.textContent = formatInjuryLabel(state.injuryMultiplier);
    updatePresetActiveState();
    scheduleAjaxSync();
  });

  for (const btn of dom.presetBtns) {
    btn.addEventListener("click", () => {
      state.pacePct = Number(btn.dataset.preset ?? "100");
      state.injuryMultiplier = Number(btn.dataset.injury ?? "1.00");

      dom.paceMultSlider.value = String(state.pacePct);
      dom.paceMultVal.textContent = `%${state.pacePct}`;
      dom.injuryMultSlider.value = state.injuryMultiplier.toFixed(2);
      dom.injuryMultVal.textContent = formatInjuryLabel(state.injuryMultiplier);

      updatePresetActiveState();
      void syncSimulationAjax();
    });
  }

  dom.simCountSelect.addEventListener("change", () => {
    state.nSimulations = Number(dom.simCountSelect.value);
    void syncSimulationAjax();
  });

  dom.lateMoveCheckbox.addEventListener("change", () => {
    state.lateCareerMove = dom.lateMoveCheckbox.checked;
    void syncSimulationAjax();
  });

  dom.resetScenarioBtn.addEventListener("click", () => {
    state.retireAge = 41;
    state.pacePct = 100;
    state.injuryMultiplier = 1.0;
    state.nSimulations = 5000;
    state.lateCareerMove = true;

    dom.retireAgeSlider.value = "41";
    dom.retireAgeVal.textContent = "41 yaş";
    dom.paceMultSlider.value = "100";
    dom.paceMultVal.textContent = "%100";
    dom.injuryMultSlider.value = "1.00";
    dom.injuryMultVal.textContent = formatInjuryLabel(1.0);
    dom.simCountSelect.value = "5000";
    dom.lateMoveCheckbox.checked = true;
    updatePresetActiveState();
    void syncSimulationAjax();
  });

  // Metodoloji Modalı
  dom.openMethodologyBtn.addEventListener("click", () => {
    dom.methodologyModal.hidden = false;
  });
  dom.closeMethodologyBtn.addEventListener("click", () => {
    dom.methodologyModal.hidden = true;
  });
  dom.modalDoneBtn.addEventListener("click", () => {
    dom.methodologyModal.hidden = true;
  });
  dom.methodologyModal.addEventListener("click", (ev) => {
    if (ev.target === dom.methodologyModal) {
      dom.methodologyModal.hidden = true;
    }
  });
}

// Kullanılmayan yardımcı uyarılarını önlemek için referans tut
void loadSuggestedStars;

async function bootstrap(): Promise<void> {
  bindEvents();

  try {
    const health = await fetchHealth();
    dom.ajaxStatusBadge.textContent = `Veri Seti: ${health.total_players.toLocaleString("tr-TR")} Futbolcu · XGBoost MAE: ${health.model_metrics.combined_goals_mae}`;
    dom.modalMaeStat.textContent = `Test MAE: ${health.model_metrics.combined_goals_mae} gol/sezon, Gol/90 MAE: ${health.model_metrics.g90_mae}`;
  } catch {
    dom.ajaxStatusBadge.textContent = "API Bağlantı Hatası";
  }

  await syncSimulationAjax();
}

void bootstrap();
