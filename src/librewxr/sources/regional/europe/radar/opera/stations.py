# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Joshua Kimsey
"""OPERA pan-European CIRRUS composite radar network.

Sourced verbatim from the official EUMETNET OPERA radar database
(``status="operational"`` only):
    https://www.eumetnet.eu/wp-content/themes/aeron-child/observations-programme/current-activities/opera/database/OPERA_Database/

Used for station-circle coverage masks to prevent ECMWF fallback
suppression across the entire LAEA grid bbox.  Regenerate this list by
downloading ``Data/OPERA_RADARS_DB_<date>.json`` from the OPERA Database
page and filtering on ``status="1"``.

Range override: 200 km. European C-band radars in the OPERA network
detect precipitation out to ~300 km, but far from the radar the beam
overshoots low cloud and snow, and OPERA's nodata reads as dry. A pixel
inside the circle is "covered": the composite shows OPERA there (dry
included), and the radar data tiles show it as radar. Outside the
circle the satellite estimate (RRQPE, 58°S–68°N) or the model fills
the pixels where OPERA is dry; wet OPERA pixels stay. The circle was
300 km until 2026-12; 200 km keeps the "radar" area to where the
radar sees the ground well.

Where the model expects snow the circle is shorter,
``LIBREWXR_OPERA_SNOW_RANGE_KM`` (150 km by default): at 150-200 km the
lowest beam passes 1.3-5.8 km above the ground and misses shallow snow
showers that the satellite estimate partly sees (checked over Belarus,
2026-12-08).
"""
from __future__ import annotations


# ODIM node code (``how.nodes`` of a composite) -> (latitude, longitude).
STATIONS_BY_CODE: dict[str, tuple[float, float]] = {
    # Belgium (BE) - 3 radars
    "behel": (51.0702, 5.4054),    # Helchteren
    "bejab": (51.1919, 3.0641),    # Jabbeke
    "bewid": (49.9135, 5.5044),    # Wideumont
    # Croatia (HR) - 6 radars
    "hrbil": (45.8835, 17.2005),   # Bilogora
    "hrdeb": (44.0455, 15.3765),   # Debeljak
    "hrgol": (45.0205, 14.1223),   # Goli
    "hrgra": (45.1592, 18.7033),   # Gradište
    "hrpun": (45.9078, 15.9683),   # Puntijarka
    "hrulj": (42.8944, 17.4783),   # Uljenje
    # Czechia (CZ) - 2 radars
    "czbrd": (49.6583, 13.8178),   # Brdy-Praha
    "czska": (49.5011, 16.7885),   # Skalky
    # Denmark (DK) - 4 radars
    "dkbor": (55.1127, 14.8875),   # Bornholm
    "dkrom": (55.1731, 8.5520),    # Römö
    "dksin": (57.4893, 10.1365),   # Sindal
    "dkste": (55.3262, 12.4493),   # Stevns
    # Estonia (EE) - 2 radars
    "eehar": (59.3971, 24.6021),   # Harku
    "eesur": (58.4823, 25.5187),   # Sürgavere
    # Finland (FI) - 12 radars
    "fianj": (60.9039, 27.1081),   # Anjalankoski
    "fikan": (61.8108, 22.5020),   # Kankaanpää
    "fikau": (68.4344, 27.4440),   # Kaunispää
    "fikes": (61.9069, 29.7977),   # Kesälahti
    "fikor": (60.1285, 21.6434),   # Korpo
    "fikuo": (62.8626, 27.3815),   # Kuopio
    "filuo": (67.1391, 26.8969),   # Luosto
    "finur": (63.8378, 29.4489),   # Nurmes
    "fipet": (62.3045, 25.4401),   # Petäjävesi
    "fiuta": (64.7749, 26.3189),   # Utajärvi
    "fivih": (60.5562, 24.4956),   # Vihti
    "fivim": (63.1048, 23.8209),   # Vimpeli
    # France (FR) - 25 radars
    "frabb": (50.1360, 1.8347),    # Abbeville
    "fraja": (41.9531, 8.7005),    # Ajaccio
    "frale": (42.1298, 9.4964),    # Aléria
    "frave": (50.1283, 3.8118),    # Avesnes
    "frbla": (47.3552, 4.7759),    # Blaisy-Haut
    "frbol": (44.3230, 4.7621),    # Bollène
    "frbor": (44.8315, -0.6919),   # Bordeaux
    "frbou": (47.0586, 2.3595),    # Bourges
    "frcae": (48.9272, -0.1496),   # Falaise
    "frcol": (43.2166, 6.3729),    # Collobrières
    "frgre": (45.1044, 1.3697),    # Grèzes
    "frlep": (45.2892, 3.7095),    # Sembadel
    "frmau": (44.0128, 6.5292),    # Mont Maurel
    "frmcl": (43.9905, 2.6096),    # Montclar
    "frmom": (43.6245, -0.6094),   # Momuy
    "frmtc": (47.3686, 7.0190),    # Montancy
    "frnan": (48.7158, 6.5816),    # Nancy
    "frnim": (43.8061, 4.5027),    # Nîmes
    "frniz": (46.0678, 4.4453),    # Saint Nizier
    "fropo": (42.9184, 2.8650),    # Opoul
    "frpla": (48.4609, -4.4298),   # Plabennec
    "frtou": (43.5743, 1.3763),    # Toulouse
    "frtra": (48.7746, 2.0083),    # Trappes
    "frtre": (47.3374, -1.6563),   # Treillères
    "frtro": (48.4621, 4.3093),    # Arcis-sur-Aube
    # Germany (DE) - 17 radars
    "deasb": (53.5640, 6.7482),    # Isle of Borkum
    "deboo": (54.0043, 10.0468),   # Boostedt
    "dedrs": (51.1246, 13.7686),   # Dresden
    "deeis": (49.5407, 12.4028),   # Eisberg
    "deess": (51.4055, 6.9669),    # Essen
    "defbg": (47.8736, 8.0039),    # Feldberg
    "defld": (51.3112, 8.8020),    # Flechtdorf
    "dehnr": (52.4600, 9.6945),    # Hannover
    "deisn": (48.1747, 12.1017),   # Isen/München
    "demem": (48.0421, 10.2192),   # Memmingen
    "deneu": (50.5001, 11.1351),   # Neuhaus
    "denhb": (50.1097, 6.5483),    # Neuheilenbach
    "deoft": (49.9847, 8.7129),    # Offenthal
    "depro": (52.6486, 13.8580),   # Protzel/Berlin
    "deros": (54.1757, 12.0580),   # Rostock
    "detur": (48.5853, 9.7828),    # Tuerkheim
    "deumd": (52.1601, 11.1761),   # Ummendorf
    # Greece (GR) - 5 radars
    "grakt": (38.9166, 20.7528),   # Aktio
    "grand": (37.9261, 21.2894),   # Andravida
    "grlar": (39.6446, 22.4603),   # Larisa
    "grthe": (40.5282, 22.9757),   # Thessaloniki
    "grymi": (37.9461, 23.8138),   # Ymittos
    # Hungary (HU) - 5 radars
    "hubud": (47.4294, 19.1817),   # Budapest
    "huhar": (46.1775, 18.3372),   # Harmashegy
    "hunap": (47.9622, 21.8867),   # Napkor
    "hupog": (46.6604, 17.0624),   # Poganyvar
    "husze": (46.6397, 20.4325),   # Szentes
    # Iceland (IS) - 3 radars
    "isbjo": (65.2658, -14.0618),  # Bjolfur
    "iskef": (64.0257, -22.6353),  # Keflavik
    "isska": (66.0557, -20.2680),  # Skagi
    # Ireland (IE) - 2 radars
    "iedub": (53.4299, -6.2443),   # Dublin
    "iesha": (52.6928, -8.9201),   # Shannon
    # Latvia (LV) - 1 radars
    "lvrix": (56.9143, 23.9897),   # Riga
    # Lithuania (LT) - 2 radars
    "ltlau": (55.6090, 22.2395),   # Laukuva
    "ltvil": (54.6262, 25.1067),   # Vilnius
    # Malta (MT) - 1 radars
    "mtgud": (35.8529, 14.4748),   # Gudja
    # Netherlands (NL) - 2 radars
    "nldhl": (52.9528, 4.7906),    # Den Helder
    "nlhrw": (51.8371, 5.1380),    # Herwijnen
    # Norway (NO) - 12 radars
    "noand": (69.2414, 16.0030),   # Andoya
    "nober": (70.5107, 29.0184),   # Berlevaag
    "nobml": (59.8537, 5.0896),    # Boemlo
    "nohas": (70.6052, 22.4430),   # Hasvik
    "nohfj": (61.2318, 10.5273),   # Hafjell
    "nohgb": (58.3601, 7.1648),    # Haegebostad
    "nohur": (59.6272, 10.5645),   # Hurum
    "norsa": (63.6905, 10.2039),   # Rissa
    "norsg": (69.2186, 23.4398),   # Rassegalvarri
    "norst": (67.5304, 12.0989),   # Rost
    "nosmn": (65.2199, 11.9925),   # Soemna
    "nosta": (62.1871, 5.1275),    # Stad
    # Poland (PL) - 10 radars
    "plbrz": (50.3942, 20.0832),   # Brzuchania
    "plgdy": (54.5009, 18.2718),   # Gdynia-Szemud
    "plgsa": (50.4639, 18.1532),   # Góra Św. Anny
    "plleg": (52.4053, 20.9611),   # Legionowo
    "plpas": (50.8925, 16.0395),   # Pastewnik
    "plpoz": (52.4133, 16.7970),   # Poznań
    "plram": (50.1513, 18.7251),   # Ramża
    "plrze": (50.1141, 22.0370),   # Rzeszów
    "plswi": (53.7958, 15.8368),   # Świdwin
    "pluzr": (53.8565, 21.4121),   # Uzranki
    # Portugal (PT) - 6 radars
    "ptfar": (37.3041, -7.9530),   # Loulé/Cavalos do Caldeirão
    "ptflr": (39.4634, -31.2200),  # Flores/Morro Alto
    "ptlis": (39.0714, -8.4001),   # Coruche/Cruz do Leão
    "ptprt": (40.8450, -8.2797),   # Arouca/Pico do Gralheiro
    "ptsmg": (37.8191, -25.7516),  # São Miguel/Pico Santos de Cima
    "pttrc": (38.7302, -27.3208),  # Terceira/ Santa Barbara
    # Romania (RO) - 7 radars
    "robar": (47.0118, 27.5826),   # Barnova
    "robob": (46.3602, 24.2252),   # Bobohalma
    "robuc": (44.5127, 26.0773),   # Bucuresti
    "rocra": (44.3103, 23.8674),   # Craiova
    "romed": (44.2434, 28.2506),   # Medgidia
    "roora": (47.0922, 21.9429),   # Oradea
    "rotim": (45.7717, 21.2577),   # Timisoara
    # Serbia (RS) - 3 radars
    "rsfrg": (45.1573, 19.8109),   # Fruska gora
    "rsjas": (43.3913, 21.4436),   # Jastrebac
    "rssam": (45.1876, 20.7707),   # Samos
    # Slovakia (SK) - 4 radars
    "skjav": (48.2556, 17.1524),   # Maly Javornik
    "skkoj": (48.7827, 20.9873),   # Kojsovska hola
    "skkub": (49.2717, 19.2494),   # Kubinska hola
    "sklaz": (48.2404, 19.2573),   # Spani laz
    # Slovenia (SI) - 2 radars
    "silis": (46.0680, 15.2850),   # Lisca
    "sipas": (46.0980, 14.2283),   # Pasja ravan
    # Spain (ES) - 15 radars
    "esahr": (36.6133, -4.6593),   # Alhaurin el Grande (Malaga)
    "esalm": (36.8324, -2.0821),   # Nijar (Almeria)
    "escor": (43.1690, -8.5269),   # Cerceda ( La Coruna)
    "esgld": (41.4081, 1.8848),    # Gelida (Barcelona)
    "eslid": (41.9956, -4.6028),   # Autilla Pino (Palencia)
    "eslpa": (28.0186, -15.6144),  # Artenara (Gran Canaria)
    "esmur": (38.2644, -1.1897),   # Fortuna (Murcia)
    "espma": (39.3797, 2.7851),    # Llucmajor (Baleares)
    "essan": (43.4625, -6.3019),   # Aguión (Asturias)
    "essev": (37.6887, -6.3331),   # Castillo las Guardas (Sevilla)
    "essft": (39.4288, -6.2853),   # Sierra de Fuentes (Caceres)
    "essse": (43.4033, -2.8419),   # Baquio (Vizcaya)
    "estjv": (40.1759, -3.7136),   # Torrejon de Velasco (Madrid)
    "esval": (39.1761, -0.2521),   # Cullera (Valencia)
    "eszar": (41.7339, -0.5459),   # Perdiguera (Zaragoza)
    # Sweden (SE) - 12 radars
    "seang": (56.3675, 12.8517),   # Ängelholm
    "seatv": (58.1059, 15.9365),   # Åtvidaberg (Vilebo)
    "sebaa": (59.6110, 17.5833),   # Bålsta
    "sehem": (57.3035, 18.4001),   # Hemse (Ase)
    "sehuv": (61.5771, 16.7144),   # Hudiksvall
    "sekaa": (56.2955, 15.6102),   # Karlskrona
    "sekrn": (67.7088, 20.6178),   # Kiruna
    "selek": (60.7230, 14.8776),   # Leksand
    "sella": (65.4309, 21.8650),   # Luleå (Rosvik)
    "seoer": (63.6395, 18.4019),   # Örnsköldsvik
    "seosd": (63.2951, 14.7591),   # Östersund
    "sevax": (58.2556, 12.8260),   # Vara
    # Switzerland (CH) - 5 radars
    "chalb": (47.2843, 8.5120),    # Albis
    "chdol": (46.4251, 6.0994),    # La Dole
    "chlem": (46.0408, 8.8332),    # Monte Lema
    "chppm": (46.3706, 7.4866),    # Plaine Monte
    "chwei": (46.8350, 9.7945),    # Weissfluhgiptel
    # United Kingdom (UK) - 16 radars
    "ukcas": (54.5020, -6.3429),   # Castor Bay
    "ukche": (51.6895, -0.5302),   # Chenies
    "ukcle": (52.3986, -2.5954),   # Clee Hill
    "ukcob": (50.9639, -3.4521),   # Cobbacombe Cross
    "ukcyg": (51.9798, -4.4446),   # Crug y Gorllwyn
    "ukdea": (51.0307, -1.6534),   # Dean Hill
    "ukdud": (57.4304, -2.0367),   # Hill Of Dudwick
    "ukham": (53.7548, -2.2892),   # Hameldon Hill
    "ukhhd": (56.0180, -4.2171),   # Holehead
    "ukhmy": (54.8034, -1.4746),   # High Moorsley
    "uking": (53.3347, -0.5594),   # Ingham
    "ukjer": (49.1772, -2.2239),   # Jersey
    "uklew": (58.2117, -6.1821),   # Druim A'Starraig
    "ukmun": (56.2148, -3.3118),   # Munduff Hill
    "ukpre": (50.0034, -5.2230),   # Predannack
    "ukthu": (51.2948, 0.6043),    # Thurnham
}

STATIONS: list[tuple[float, float]] = list(STATIONS_BY_CODE.values())

STATION_MAP: dict[str, list[tuple[float, float]]] = {
    "OPERA": STATIONS,
}

RANGE_OVERRIDES: dict[str, float] = {
    "OPERA": 200.0,
}
