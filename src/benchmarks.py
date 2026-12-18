"""
Ronaldo Benchmark & Kariyer Başlangıç (Baseline) Düzeltme Modülü.

Neden bu modül var?
-------------------
`archive/` içindeki maç bazlı `appearances.csv` tablosu 2012/13 - 2025/26 arasındaki
Avrupa ana liglerini ve büyük turnuvaları kapsar.
1. Cristiano Ronaldo için hedef rekorumuz 991 gol olarak sabitlenmiştir ve
   grafiklerde yaş-yaş kıyaslama yapabilmek için Ronaldo'nun 17 yaşından 41 yaşına
   kadar kümülatif gol eğrisi referans olarak tanımlanmıştır.
2. 2012 öncesinde profesyonel kariyeri başlayan (Messi, Lewandowski, Kane vb.) veya
   veri setinde yer almayan yerel kupa / alt lig maçlarında resmi golleri bulunan
   elit oyuncular için eksik resmi kulüp golü farkları (delta) burada tutulur.
   Diğer tüm genç/aktif oyuncular için `appearances.csv (kulüp golleri) + players.csv (milli goller)`
   otomatik olarak birleştirilir.
"""

import json
from pathlib import Path

RONALDO_RECORD_GOALS = 991
MILESTONE_1000_GOALS = 1000

# Cristiano Ronaldo'nun yaş bazında gerçekçi kümülatif resmi gol eğrisi (17 -> 41 yaş = 991 gol)
RONALDO_CUMULATIVE_BY_AGE: dict[int, int] = {
    17: 5,
    18: 11,
    19: 24,
    20: 42,
    21: 69,
    22: 111,
    23: 146,
    24: 179,
    25: 232,
    26: 292,
    27: 355,
    28: 424,
    29: 485,
    30: 542,
    31: 597,
    32: 650,
    33: 699,
    34: 738,
    35: 775,
    36: 822,
    37: 839,
    38: 893,
    39: 943,
    40: 975,
    41: 991,
}

# Lionel Messi'nin 17-38 yaş (2004/05 - 2025/26) gerçekçi resmi kulüp + A milli kümülatif gol eğrisi
# Not: Transfermarkt / resmi sezon kayıtları (Barcelona, PSG, Inter Miami + Arjantin A Milli).
# MLS maçları ham `appearances.csv` içinde yer almadığından 35-38 yaş arası düz çizgi oluşmasını önler.
MESSI_CUMULATIVE_BY_AGE: dict[int, int] = {
    17: 1,     # 2004/05 (Barcelona)
    18: 9,     # 2005/06
    19: 28,    # 2006/07
    20: 50,    # 2007/08
    21: 90,    # 2008/09
    22: 140,   # 2009/10
    23: 195,   # 2010/11
    24: 272,   # 2011/12
    25: 344,   # 2012/13
    26: 391,   # 2013/14
    27: 454,   # 2014/15
    28: 506,   # 2015/16
    29: 564,   # 2016/17
    30: 616,   # 2017/18
    31: 671,   # 2018/19
    32: 707,   # 2019/20
    33: 750,   # 2020/21
    34: 775,   # 2021/22 (PSG)
    35: 807,   # 2022/23 (PSG + 2022 Dünya Kupası)
    36: 838,   # 2023/24 (Inter Miami + Arjantin)
    37: 867,   # 2024/25 (Inter Miami + Copa América)
    38: 902,   # 2025/26 (Inter Miami + Arjantin)
}

# Veri setinde 2012 öncesi sezonlar veya kapsam dışı lig/kupalar (örn. MLS, Suudi Ligi öncesi,
# Coupe de France, alt lig başlangıç yılları) nedeniyle eksik kalan resmi KULÜP golü eklentileri.
# Not: Milli takım golleri zaten players.csv -> international_goals sütunundan otomatik eklenir.
MISSING_OFFICIAL_CLUB_GOALS_BY_PLAYER_ID: dict[int, int] = {
    8198: 413,    # Cristiano Ronaldo -> 432 (dataset kulüp) + 146 (milli) + 413 = 991 gol
    28003: 325,   # Lionel Messi (2004-2012 Barcelona + MLS dönemleri)
    38253: 95,    # Robert Lewandowski (2006-2012 Polonya & ilk Dortmund yılları)
    44352: 224,   # Luis Suárez (Nacional, Groningen, Ajax, 2012 öncesi Liverpool, Grêmio, Inter Miami)
    3455: 377,    # Zlatan Ibrahimović (1999-2012 Malmö, Ajax, Juve, Inter, Barça, Milan + LA Galaxy)
    18922: 193,   # Karim Benzema (2004-2012 Lyon & erken Real Madrid + Al-Ittihad)
    68290: 148,   # Neymar (2009-2013 Santos + Al-Hilal resmi kulüp golleri)
    48280: 172,   # Edinson Cavani (Danubio, Palermo, 2012 öncesi Napoli, Boca Juniors)
    28396: 118,   # Edin Džeko (Teplice, Wolfsburg, 2012 öncesi Man City)
    132098: 14,   # Harry Kane (2011-2012 erken kiralık dönemleri & İngiltere Lig Kupası)
    342229: 38,   # Kylian Mbappé (Coupe de France / Coupe de la Ligue kapsam dışı maçlar)
    418560: 29,   # Erling Haaland (Molde / RB Salzburg yerel kupa ve erken dönem maçları)
    148455: 22,   # Mohamed Salah (Al Mokawloon & FC Basel erken dönem kupa/lig maçları)
    125781: 28,   # Antoine Griezmann (2009-2012 Real Sociedad dönemleri)
    58358: 46,    # Thomas Müller (2008-2012 Bayern Münih erken dönem resmi golleri)
    371998: 14,   # Vinicius Junior (Flamengo dönemi resmi kulüp golleri)
    576024: 54,   # Julián Alvarez (River Plate dönemi resmi kulüp golleri)
    406625: 27,   # Lautaro Martínez (Racing Club dönemi resmi kulüp golleri)
}


def export_ronaldo_benchmark(output_dir: Path) -> Path:
    """Ronaldo referans verisini backend ve frontend'in okuyacağı JSON olarak kaydeder."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "player_id": 8198,
        "name": "Cristiano Ronaldo",
        "record_goals": RONALDO_RECORD_GOALS,
        "milestone_1000": MILESTONE_1000_GOALS,
        "cumulative_by_age": [
            {"age": age, "cumulative_goals": goals}
            for age, goals in sorted(RONALDO_CUMULATIVE_BY_AGE.items())
        ],
    }
    out_path = output_dir / "ronaldo_benchmark.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
