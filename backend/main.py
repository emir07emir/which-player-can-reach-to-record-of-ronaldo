"""
5. ADIM: FastAPI REST Servisi (Model & Monte Carlo Sunucusu).

TypeScript + AJAX (fetch) web arayüzünün konuşacağı JSON endpoint'leri:
  - GET  /api/health       -> Model metrikleri ve veri seti özeti
  - GET  /api/benchmark    -> Cristiano Ronaldo (991 gol) yaş-yaş referans eğrisi
  - GET  /api/leaderboard  -> En güçlü rekor adayları sıralaması
  - GET  /api/players?q=.. -> 26.925 futbolcu içinde Türkçe/aksan duyarsız anlık arama
  - POST /api/compare      -> Seçilen futbolcular için canlı XGBoost + Monte Carlo kıyaslaması
"""

import json
from pathlib import Path
import sys
import unicodedata
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from monte_carlo import CareerSimulator, SimulationConfig, generate_leaderboard  # noqa: E402


def normalize_text(text: str) -> str:
    """'Mbappé' -> 'mbappe', 'Kenan Yıldız' -> 'kenan yildiz' aksan/harf normalizasyonu."""
    text = text.lower().replace("ı", "i").replace("İ", "i")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


class CompareRequest(BaseModel):
    player_ids: list[int] = Field(..., min_length=1, max_length=20)
    n_simulations: int = Field(default=3000, ge=500, le=10000)
    retirement_age: int = Field(default=41, ge=35, le=44)
    injury_risk_multiplier: float = Field(default=1.0, ge=0.2, le=2.0)
    late_career_move: bool = Field(default=True)
    form_multiplier: float = Field(default=1.0, ge=0.70, le=1.35)


app = FastAPI(
    title="Who Can Reach Ronaldo's 991 Goal Record? API",
    description="Dual XGBoost + Vectorized Monte Carlo Football Career Simulator",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

simulator: CareerSimulator | None = None
search_index: list[dict[str, Any]] = []


@app.on_event("startup")
def startup_event() -> None:
    global simulator, search_index
    simulator = CareerSimulator()

    # Hızlı arama indeksi oluştur (26.925 futbolcu)
    df = simulator.players_df.copy()
    df["mv_fill"] = df["market_value_in_eur"].fillna(0.0)
    df.sort_values(
        by=["is_active", "total_career_goals", "mv_fill"],
        ascending=[False, False, False],
        inplace=True,
    )

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        info = simulator._serialize_player_info(row)
        info["_norm_only_name"] = normalize_text(info["name"])
        info["_norm_name"] = normalize_text(f"{info['name']} {info['club']} {info['country']}")
        records.append(info)
    search_index = records

    leaderboard_path = PROCESSED_DIR / "leaderboard_cache.json"
    if not leaderboard_path.exists():
        generate_leaderboard(top_n=25)


def get_sim() -> CareerSimulator:
    if simulator is None:
        raise HTTPException(status_code=503, detail="Simülasyon motoru henüz yüklenmedi.")
    return simulator


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    sim = get_sim()
    return {
        "status": "ok",
        "total_players": len(sim.players_df),
        "active_players": int((sim.players_df["is_active"] == 1).sum()),
        "ronaldo_record": sim.ronaldo_benchmark["record_goals"],
        "model_metrics": {
            k: v for k, v in sim.metrics.items() if k != "feature_columns"
        },
    }


@app.get("/api/benchmark")
def get_benchmark() -> dict[str, Any]:
    sim = get_sim()
    return sim.ronaldo_benchmark


@app.get("/api/leaderboard")
def get_leaderboard() -> list[dict[str, Any]]:
    leaderboard_path = PROCESSED_DIR / "leaderboard_cache.json"
    if not leaderboard_path.exists():
        return generate_leaderboard(top_n=25)
    return json.loads(leaderboard_path.read_text(encoding="utf-8"))


@app.get("/api/players")
def search_players(
    q: str = Query(default="", description="Oyuncu adı, kulüp veya ülke ara"),
    active_only: bool = Query(default=False),
    limit: int = Query(default=20, ge=1, le=100),
) -> list[dict[str, Any]]:
    norm_q = normalize_text(q.strip())

    if not norm_q:
        # Arama kutusuna ilk tıklandığında hızlı keşif için popüler yıldızları öne çıkar
        featured_ids = [
            861410,  # Arda Güler
            845654,  # Kenan Yıldız
            401923,  # Victor Osimhen
            68863,   # Mauro Icardi
            148455,  # Mohamed Salah
            581678,  # Jude Bellingham
            576024,  # Julián Alvarez
            406625,  # Lautaro Martínez
            44352,   # Luis Suárez
            18922,   # Karim Benzema
            68290,   # Neymar
            3455,    # Zlatan Ibrahimović
        ]
        by_id = {int(it["player_id"]): it for it in search_index}
        results: list[dict[str, Any]] = []
        seen_ids: set[int] = set()

        for fid in featured_ids:
            it = by_id.get(fid)
            if it is None:
                continue
            if active_only and not it["is_active"]:
                continue
            results.append({k: v for k, v in it.items() if not k.startswith("_norm")})
            seen_ids.add(fid)
            if len(results) >= limit:
                return results

        for item in search_index:
            pid = int(item["player_id"])
            if pid in seen_ids:
                continue
            if active_only and not item["is_active"]:
                continue
            results.append({k: v for k, v in item.items() if not k.startswith("_norm")})
            if len(results) >= limit:
                break
        return results

    # Alaka sıralaması: 0 = isim/kelime tam eşleşme, 1 = isim veya kelime başı eşleşme,
    # 2 = isim içinde geçiyor, 3 = yalnızca kulüp/ülke eşleşmesi.
    # Aynı seviyede, kariyer golü yüksek olan önce gelir (emekli efsaneler de dahil).
    ranked: list[tuple[int, int, dict[str, Any]]] = []
    for item in search_index:
        if active_only and not item["is_active"]:
            continue
        if norm_q not in item["_norm_name"]:
            continue

        only_name = item["_norm_only_name"]
        words = only_name.split()
        if only_name == norm_q or norm_q in words:
            tier = 0
        elif only_name.startswith(norm_q) or any(w.startswith(norm_q) for w in words):
            tier = 1
        elif norm_q in only_name:
            tier = 2
        else:
            tier = 3

        clean_item = {k: v for k, v in item.items() if not k.startswith("_norm")}
        ranked.append((tier, -int(clean_item["current_goals"]), clean_item))

    ranked.sort(key=lambda t: (t[0], t[1]))
    return [r[2] for r in ranked[:limit]]


@app.post("/api/compare")
def compare_players(req: CompareRequest) -> dict[str, Any]:
    sim = get_sim()
    cfg = SimulationConfig(
        n_simulations=req.n_simulations,
        retirement_age=req.retirement_age,
        injury_risk_multiplier=req.injury_risk_multiplier,
        late_career_move=req.late_career_move,
        form_multiplier=req.form_multiplier,
    )

    compared: list[dict[str, Any]] = []
    for pid in req.player_ids:
        if pid not in sim.players_by_id:
            raise HTTPException(status_code=404, detail=f"Oyuncu bulunamadı: {pid}")
        compared.append(sim.simulate_player(pid, cfg))

    return {
        "benchmark": sim.ronaldo_benchmark,
        "config": {
            "n_simulations": req.n_simulations,
            "retirement_age": req.retirement_age,
            "injury_risk_multiplier": req.injury_risk_multiplier,
            "late_career_move": req.late_career_move,
            "form_multiplier": req.form_multiplier,
        },
        "comparisons": compared,
    }


FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
