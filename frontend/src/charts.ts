import type {
  HistoricalPoint,
  PlayerComparison,
  RonaldoBenchmark,
} from "./types";

export const RONALDO_COLOR = "#760009";
export const FOCUSED_COLOR = "#1D4ED8";

export const OVERLAY_PALETTE = [
  "#0F766E", // Zümrüt / Teal
  "#B45309", // Kehribar / Amber
  "#6D28D9", // Mor / Violet
  "#0369A1", // Okyanus Mavisi
  "#BE185D", // Fuşya / Rose
  "#4D7C0F", // Zeytin Yeşili
  "#C2410C", // Kiremit Turuncu
  "#374151", // Antrasit
];

export function buildColorMap(
  comparisons: PlayerComparison[],
  focusedId: number | null
): Map<number, string> {
  const map = new Map<number, string>();
  let paletteIdx = 0;
  for (const comp of comparisons) {
    const pid = comp.player.player_id;
    if (pid === 8198) {
      map.set(pid, RONALDO_COLOR);
    } else if (pid === focusedId) {
      map.set(pid, FOCUSED_COLOR);
    } else {
      map.set(pid, OVERLAY_PALETTE[paletteIdx % OVERLAY_PALETTE.length]);
      paletteIdx++;
    }
  }
  return map;
}

function escapeXml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function ensureDrawableHistory(
  pts: HistoricalPoint[],
  minAge: number,
  maxAge: number
): HistoricalPoint[] {
  const filtered = pts.filter((h) => h.age >= minAge && h.age <= maxAge);
  if (filtered.length === 1 && filtered[0].age > minAge) {
    return [
      { age: filtered[0].age - 1, historical_goals: 0 },
      filtered[0],
    ];
  }
  return filtered;
}

interface EndLabelItem {
  x: number;
  rawY: number;
  adjustedY: number;
  text: string;
  color: string;
  bold: boolean;
}

/**
 * Sağ kenardaki oyuncu bitiş etiketlerinin üst üste binmesini önler.
 */
function resolveLabelCollisions(
  items: EndLabelItem[],
  minY: number,
  maxY: number
): void {
  const minGap = 13;
  items.sort((a, b) => a.rawY - b.rawY);
  for (let i = 0; i < items.length; i++) {
    if (i === 0) {
      items[i].adjustedY = Math.max(minY, Math.min(maxY, items[i].rawY));
    } else {
      items[i].adjustedY = Math.max(
        items[i].rawY,
        items[i - 1].adjustedY + minGap
      );
    }
  }
  // Alttan taşma olduysa yukarı doğru geri it
  if (items.length > 0 && items[items.length - 1].adjustedY > maxY) {
    items[items.length - 1].adjustedY = maxY;
    for (let i = items.length - 2; i >= 0; i--) {
      items[i].adjustedY = Math.min(
        items[i].adjustedY,
        items[i + 1].adjustedY - minGap
      );
    }
  }
}

export function renderStitchSvgChart(
  svg: SVGSVGElement,
  tooltipEl: HTMLElement,
  tooltipAgeEl: HTMLElement,
  tooltipRowsEl: HTMLElement,
  benchmark: RonaldoBenchmark,
  focused: PlayerComparison | null,
  allComparisons: PlayerComparison[],
  colorMap: Map<number, string>,
  overlayAll: boolean,
  targetRetireAge: number
): void {
  const W = 760;
  const H = 410;
  const pad = { top: 28, right: 86, bottom: 42, left: 52 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const minAge = 17;
  const maxAge = Math.max(42, targetRetireAge);

  let highestGoalSeen = 1050;
  for (const comp of allComparisons) {
    if (!overlayAll && focused && comp.player.player_id !== focused.player.player_id) {
      continue;
    }
    highestGoalSeen = Math.max(highestGoalSeen, comp.summary.current_goals);
    for (const p of comp.projected_curve) {
      const bound =
        focused && comp.player.player_id === focused.player.player_id
          ? p.p90_goals
          : p.mean_goals;
      highestGoalSeen = Math.max(highestGoalSeen, bound);
    }
  }
  const maxGoals = Math.max(1100, Math.ceil((highestGoalSeen + 40) / 100) * 100);

  const xOf = (age: number): number =>
    pad.left + ((age - minAge) / (maxAge - minAge)) * plotW;
  const yOf = (goals: number): number =>
    pad.top +
    plotH -
    (Math.min(maxGoals, Math.max(0, goals)) / maxGoals) * plotH;

  let html = "";

  // 1) Warm plot background & 991+ Crimson Target Zone
  const y991 = yOf(benchmark.record_goals);
  html += `<rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="#FCF9F4" rx="4" />`;
  html += `<rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${Math.max(
    0,
    y991 - pad.top
  ).toFixed(1)}" fill="#FFEDEA" opacity="0.65" rx="4" />`;

  // 2) Horizontal Grid Lines
  const yTicks = [0, 250, 500, 750, 1000];
  if (maxGoals >= 1250) yTicks.push(1250);
  for (const g of yTicks) {
    const y = yOf(g);
    html += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${
      pad.left + plotW
    }" y2="${y.toFixed(1)}" stroke="#E5E2DD" stroke-width="1" />`;
    html += `<text x="${pad.left - 10}" y="${(y + 4).toFixed(
      1
    )}" text-anchor="end" fill="#59413E" font-family="JetBrains Mono, monospace" font-size="11">${g}</text>`;
  }

  // 3) X-Axis Age Ticks
  for (let a = 18; a <= maxAge; a += 4) {
    const x = xOf(a);
    html += `<line x1="${x.toFixed(1)}" y1="${pad.top + plotH}" x2="${x.toFixed(
      1
    )}" y2="${pad.top + plotH + 5}" stroke="#C8C6C2" stroke-width="1" />`;
    html += `<text x="${x.toFixed(1)}" y="${
      H - 14
    }" text-anchor="middle" fill="#59413E" font-family="JetBrains Mono, monospace" font-size="11">${a}y</text>`;
  }

  // 4) 991 Benchmark Horizontal Line
  html += `<line x1="${pad.left}" y1="${y991.toFixed(1)}" x2="${
    pad.left + plotW
  }" y2="${y991.toFixed(
    1
  )}" stroke="#760009" stroke-width="1.75" stroke-dasharray="5 4" />`;
  html += `<text x="${pad.left + 8}" y="${(y991 - 8).toFixed(
    1
  )}" fill="#760009" font-family="DM Sans, sans-serif" font-weight="600" font-size="12">991 Gol Rekoru</text>`;

  // 5) Focused Challenger Monte Carlo P10 - P90 Confidence Polygon (#DCE1FF)
  if (focused && focused.player.player_id !== 8198) {
    const projPts = focused.projected_curve.filter(
      (p) => p.age >= minAge && p.age <= maxAge
    );
    if (projPts.length > 1) {
      const upper = projPts.map(
        (p) => `${xOf(p.age).toFixed(1)},${yOf(p.p90_goals).toFixed(1)}`
      );
      const lower = [...projPts]
        .reverse()
        .map((p) => `${xOf(p.age).toFixed(1)},${yOf(p.p10_goals).toFixed(1)}`);
      html += `<polygon points="${upper
        .concat(lower)
        .join(" ")}" fill="#DCE1FF" opacity="0.68" />`;
    }
  }

  const endLabels: EndLabelItem[] = [];

  // 6) Cristiano Ronaldo Historical Benchmark Curve (#760009)
  const rPts = benchmark.cumulative_by_age.filter(
    (r) => r.age >= minAge && r.age <= maxAge
  );
  if (rPts.length > 0) {
    const rPath = rPts
      .map(
        (r, i) =>
          `${i === 0 ? "M" : "L"} ${xOf(r.age).toFixed(1)} ${yOf(
            r.cumulative_goals
          ).toFixed(1)}`
      )
      .join(" ");
    const rStrokeWidth = focused?.player.player_id === 8198 ? "3.1" : "2.5";
    html += `<path d="${rPath}" fill="none" stroke="${RONALDO_COLOR}" stroke-width="${rStrokeWidth}" stroke-linecap="round" stroke-linejoin="round" />`;
    const rLast = rPts[rPts.length - 1];
    endLabels.push({
      x: xOf(rLast.age) + 7,
      rawY: yOf(rLast.cumulative_goals) + 3,
      adjustedY: 0,
      text: "Ronaldo · 991",
      color: RONALDO_COLOR,
      bold: true,
    });
  }

  // 7) Multi-Player Comparison Overlay Curves (Diğer seçili tüm oyuncular)
  const visibleComparisons = overlayAll
    ? allComparisons
    : focused
      ? [focused]
      : [];

  for (const comp of visibleComparisons) {
    const pid = comp.player.player_id;
    if (pid === 8198) continue;
    const isFocused = focused !== null && pid === focused.player.player_id;
    if (isFocused) continue; // Odaklı oyuncuyu en üst katmanda çizeceğiz

    const stroke = colorMap.get(pid) ?? "#0F766E";
    const hPts = ensureDrawableHistory(comp.historical_curve, minAge, maxAge);
    if (hPts.length > 1) {
      const hPath = hPts
        .map(
          (h, i) =>
            `${i === 0 ? "M" : "L"} ${xOf(h.age).toFixed(1)} ${yOf(
              h.historical_goals
            ).toFixed(1)}`
        )
        .join(" ");
      html += `<path d="${hPath}" fill="none" stroke="${stroke}" stroke-width="2" opacity="0.82" stroke-linecap="round" stroke-linejoin="round" />`;
    }

    const pPts = comp.projected_curve.filter(
      (p) => p.age >= minAge && p.age <= maxAge
    );
    if (pPts.length > 1) {
      const pPath = pPts
        .map(
          (p, i) =>
            `${i === 0 ? "M" : "L"} ${xOf(p.age).toFixed(1)} ${yOf(
              p.mean_goals
            ).toFixed(1)}`
        )
        .join(" ");
      html += `<path d="${pPath}" fill="none" stroke="${stroke}" stroke-width="2" opacity="0.82" stroke-dasharray="5 4" stroke-linecap="round" stroke-linejoin="round" />`;

      const lastP = pPts[pPts.length - 1];
      html += `<circle cx="${xOf(lastP.age).toFixed(1)}" cy="${yOf(
        lastP.mean_goals
      ).toFixed(1)}" r="3.5" fill="#FFFFFF" stroke="${stroke}" stroke-width="2" />`;

      const shortName =
        comp.player.name.split(" ").slice(-1)[0] || comp.player.name;
      endLabels.push({
        x: xOf(lastP.age) + 7,
        rawY: yOf(lastP.mean_goals) + 3,
        adjustedY: 0,
        text: `${shortName} · ${comp.summary.expected_final_goals}`,
        color: stroke,
        bold: false,
      });
    } else if (hPts.length > 0) {
      // Emekli veya yaş sınırındaki oyuncu için bitiş noktası ve etiket
      const lastH = hPts[hPts.length - 1];
      html += `<circle cx="${xOf(lastH.age).toFixed(1)}" cy="${yOf(
        lastH.historical_goals
      ).toFixed(1)}" r="3.8" fill="${stroke}" stroke="#FFFFFF" stroke-width="1.5" />`;

      const shortName =
        comp.player.name.split(" ").slice(-1)[0] || comp.player.name;
      endLabels.push({
        x: xOf(lastH.age) + 7,
        rawY: yOf(lastH.historical_goals) + 3,
        adjustedY: 0,
        text: `${shortName} · ${comp.summary.current_goals}`,
        color: stroke,
        bold: false,
      });
    }
  }

  // 8) Focused Challenger (En üst katmanda belirgin çizim)
  if (focused && focused.player.player_id !== 8198) {
    const histPts = ensureDrawableHistory(
      focused.historical_curve,
      minAge,
      maxAge
    );
    const projPts = focused.projected_curve.filter(
      (p) => p.age >= minAge && p.age <= maxAge
    );

    if (histPts.length > 1) {
      const cPath = histPts
        .map(
          (h, i) =>
            `${i === 0 ? "M" : "L"} ${xOf(h.age).toFixed(1)} ${yOf(
              h.historical_goals
            ).toFixed(1)}`
        )
        .join(" ");
      const firstX = xOf(histPts[0].age).toFixed(1);
      const lastX = xOf(histPts[histPts.length - 1].age).toFixed(1);
      const zeroY = yOf(0).toFixed(1);
      const areaPath = `${cPath} L ${lastX} ${zeroY} L ${firstX} ${zeroY} Z`;
      html += `<path d="${areaPath}" fill="#DCE1FF" opacity="0.28" />`;
      html += `<path d="${cPath}" fill="none" stroke="${FOCUSED_COLOR}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" />`;
    }

    if (projPts.length > 1) {
      const pPath = projPts
        .map(
          (p, i) =>
            `${i === 0 ? "M" : "L"} ${xOf(p.age).toFixed(1)} ${yOf(
              p.mean_goals
            ).toFixed(1)}`
        )
        .join(" ");
      html += `<path d="${pPath}" fill="none" stroke="${FOCUSED_COLOR}" stroke-width="2.6" stroke-dasharray="6 4" stroke-linecap="round" stroke-linejoin="round" />`;
    }

    const curAge = Math.max(minAge, Math.min(maxAge, focused.player.age_int));
    const curX = xOf(curAge);
    const curY = yOf(focused.summary.current_goals);
    html += `<circle cx="${curX.toFixed(1)}" cy="${curY.toFixed(
      1
    )}" r="5.5" fill="${FOCUSED_COLOR}" stroke="#FFFFFF" stroke-width="2" />`;

    const shortName =
      focused.player.name.split(" ").slice(-1)[0] || focused.player.name;

    if (projPts.length > 1) {
      const endPt = projPts[projPts.length - 1];
      const endX = xOf(endPt.age);
      const endY = yOf(endPt.mean_goals);
      html += `<circle cx="${endX.toFixed(1)}" cy="${endY.toFixed(
        1
      )}" r="4.5" fill="#FFFFFF" stroke="${FOCUSED_COLOR}" stroke-width="2.5" />`;
      endLabels.push({
        x: endX + 7,
        rawY: endY + 3,
        adjustedY: 0,
        text: `${shortName} · ${focused.summary.expected_final_goals}`,
        color: FOCUSED_COLOR,
        bold: true,
      });
    } else {
      endLabels.push({
        x: curX + 8,
        rawY: curY + 3,
        adjustedY: 0,
        text: `${shortName} · ${focused.summary.current_goals}`,
        color: FOCUSED_COLOR,
        bold: true,
      });
    }
  }

  // 9) Sağ kenar bitiş etiketlerini çakışmasız yerleştir
  resolveLabelCollisions(endLabels, pad.top + 8, pad.top + plotH - 4);
  for (const lbl of endLabels) {
    const safeX = Math.min(W - 82, lbl.x);
    html += `<text x="${safeX.toFixed(1)}" y="${lbl.adjustedY.toFixed(
      1
    )}" fill="${lbl.color}" font-family="JetBrains Mono, monospace" font-weight="${
      lbl.bold ? "600" : "500"
    }" font-size="${lbl.bold ? "11.5" : "10.5"}">${escapeXml(lbl.text)}</text>`;
  }

  // 10) Boş liste mesajı
  if (allComparisons.length === 0) {
    html += `<text x="${(pad.left + plotW / 2).toFixed(1)}" y="${(
      pad.top +
      plotH / 2
    ).toFixed(
      1
    )}" text-anchor="middle" fill="#59413E" font-family="DM Sans, sans-serif" font-size="13" font-weight="500">Sol üstteki arama kutusundan kıyaslamak istediğiniz futbolcuları ekleyin.</text>`;
  }

  // 11) Hover Crosshair Line & Hit Area
  html += `<line id="svg-hover-line" x1="0" y1="${pad.top}" x2="0" y2="${
    pad.top + plotH
  }" stroke="#8D706D" stroke-width="1" stroke-dasharray="3 3" visibility="hidden" />`;
  html += `<rect id="svg-hitarea" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent" class="cursor-crosshair" />`;

  svg.innerHTML = html;

  // Hover Tooltip için tüm görünür oyuncuların yaş haritaları
  const ronaldoMap = new Map<number, number>();
  for (const r of benchmark.cumulative_by_age) {
    ronaldoMap.set(r.age, r.cumulative_goals);
  }

  const playerLookups = visibleComparisons
    .filter((c) => c.player.player_id !== 8198)
    .map((comp) => {
      const hMap = new Map<number, number>();
      for (const h of comp.historical_curve) {
        hMap.set(h.age, h.historical_goals);
      }
      const pMap = new Map<number, number>();
      for (const p of comp.projected_curve) {
        pMap.set(p.age, Math.round(p.mean_goals));
      }
      return {
        comp,
        color: colorMap.get(comp.player.player_id) ?? FOCUSED_COLOR,
        hMap,
        pMap,
      };
    });

  const hit = svg.querySelector<SVGRectElement>("#svg-hitarea");
  const hoverLine = svg.querySelector<SVGLineElement>("#svg-hover-line");
  if (!hit || !hoverLine) return;

  hit.addEventListener("mousemove", (ev: MouseEvent) => {
    const rect = svg.getBoundingClientRect();
    const svgX = ((ev.clientX - rect.left) / rect.width) * W;
    const rawAge = minAge + ((svgX - pad.left) / plotW) * (maxAge - minAge);
    const snappedAge = Math.max(minAge, Math.min(maxAge, Math.round(rawAge)));
    const xSnap = xOf(snappedAge).toFixed(1);

    hoverLine.setAttribute("x1", xSnap);
    hoverLine.setAttribute("x2", xSnap);
    hoverLine.setAttribute("visibility", "visible");

    const rVal = ronaldoMap.get(Math.min(41, snappedAge)) ?? 991;
    const entries: Array<{
      name: string;
      color: string;
      goals: number;
      suffix: string;
    }> = [
      {
        name: "C. Ronaldo",
        color: RONALDO_COLOR,
        goals: rVal,
        suffix: "",
      },
    ];

    for (const item of playerLookups) {
      const ageInt = item.comp.player.age_int;
      const shortName =
        item.comp.player.name.split(" ").slice(-1)[0] || item.comp.player.name;
      if (snappedAge <= ageInt && item.hMap.has(snappedAge)) {
        entries.push({
          name: shortName,
          color: item.color,
          goals: item.hMap.get(snappedAge)!,
          suffix: "",
        });
      } else if (snappedAge > ageInt && item.pMap.has(snappedAge)) {
        entries.push({
          name: shortName,
          color: item.color,
          goals: item.pMap.get(snappedAge)!,
          suffix: " (ML)",
        });
      }
    }

    entries.sort((a, b) => b.goals - a.goals);

    tooltipAgeEl.textContent = `${snappedAge} Yaş Kıyaslaması`;
    tooltipRowsEl.innerHTML = entries
      .slice(0, 9)
      .map(
        (e) => `
        <div class="tooltip-row-item tabular-nums">
          <span class="tooltip-row-label">
            <span class="dot" style="background:${e.color}"></span>
            <span>${escapeXml(e.name)}</span>
          </span>
          <strong style="color:${e.color}">${e.goals}${e.suffix}</strong>
        </div>
      `
      )
      .join("");
    tooltipEl.hidden = false;
  });

  hit.addEventListener("mouseleave", () => {
    hoverLine.setAttribute("visibility", "hidden");
    tooltipEl.hidden = true;
  });
}
