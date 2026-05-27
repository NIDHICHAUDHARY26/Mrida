"""
Shared business logic used by the MCP server and future app refactors.
"""

from __future__ import annotations

from typing import Any


def get_soil_data(village: str, district: str = "") -> dict[str, Any]:
    from services.geocode_service import geocode_location
    from src.inference import predict_soc, BLOCK_DATA_KEYS
    from src.validator import get_validation_soc
    from src.reco import soil_score

    query = f"{village}, {district}" if district else village
    location = geocode_location(query)
    if location is None:
        return {
            "error": f"Could not find '{village}' in Gujarat. "
                     f"Try adding district: '{village}, <district>'"
        }

    lat = location.latitude
    lon = location.longitude

    soc_val, soc_std, indices = predict_soc(
        lat=lat,
        lon=lon,
        district_hint=district,
        all_block_keys=BLOCK_DATA_KEYS,
    )
    if soc_val is None:
        return {"error": "Model prediction failed. Ensure model is trained."}

    gt_soc, gt_source = get_validation_soc(
        lat,
        lon,
        district_hint=district,
        village_hint=village,
    )
    gt_reliable = gt_source.startswith("Village")

    fe = float(indices.get("fe_ratio", 0.65))
    zn = float(indices.get("zn_ratio", 0.55))
    sal = float(indices.get("salinity", 0.10))

    score, grade, _color, breakdown = soil_score(soc_val, fe, zn, sal)
    err = abs(soc_val - gt_soc)
    acc = round(max(0, 100 - (err / max(gt_soc, 1) * 100)), 1)

    return {
        "village": village,
        "district": district,
        "lat": round(lat, 4),
        "lon": round(lon, 4),
        "predicted_soc": round(soc_val, 2),
        "soc_std": round(soc_std, 2),
        "ground_truth": round(gt_soc, 2),
        "gt_source": gt_source,
        "gt_reliable": gt_reliable,
        "accuracy_pct": acc if gt_reliable else "N/A (no village data)",
        "fe_ratio": round(fe, 3),
        "zn_ratio": round(zn, 3),
        "salinity": round(sal, 3),
        "soil_score": score,
        "soil_grade": grade,
        "score_breakdown": breakdown,
    }


def get_recommendations(
    soc: float,
    fe: float = 0.65,
    zn: float = 0.55,
    salinity: float = 0.10,
    temp: float = 27.0,
    humidity: float = 50.0,
) -> dict[str, Any]:
    from src.reco import full_analysis

    weather = {"temp": temp, "humidity": humidity, "wind_speed": 3.0}
    return full_analysis(soc, fe, zn, salinity, weather)


def search_villages(
    name: str = "",
    district: str = "",
    block: str = "",
    filter_by: str = "",
    limit: int = 10,
) -> list[dict[str, Any]]:
    from src.validator import get_village_df

    df = get_village_df()
    if df is None or df.empty:
        return [{"error": "Village CSV not loaded. Check data/Gujarat_Soil_Health_All_Levels.csv"}]

    if name:
        df = df[df["Village"].str.upper().str.contains(name.upper(), na=False)]
    if district:
        district_q = district.upper().replace(" ", "")
        df = df[
            df["district_n"].str.replace(" ", "", regex=False).str.contains(district_q, na=False)
        ]
    if block:
        block_q = block.upper().replace(" ", "")
        df = df[
            df["block_n"].str.replace(" ", "", regex=False).str.contains(block_q, na=False)
        ]

    if filter_by == "high_salinity":
        df = df[df["sal"] > 0.30]
    elif filter_by == "low_soc":
        df = df[df["soc"] < 4.0]
    elif filter_by == "zn_deficient":
        df = df[df["zn"] < 0.40]
    elif filter_by == "high_soc":
        df = df[df["soc"] > 8.0]

    limit = min(limit, 50)
    df = df.head(limit)

    return [
        {
            "village": row.get("Village", ""),
            "district": row.get("District", ""),
            "block": row.get("Block", ""),
            "soc": round(float(row.get("soc", 0)), 2),
            "fe_ratio": round(float(row.get("fe", 0)), 3),
            "zn_ratio": round(float(row.get("zn", 0)), 3),
            "salinity": round(float(row.get("sal", 0)), 3),
        }
        for _, row in df.iterrows()
    ]


def answer_soil_question(question: str) -> str:
    from src.kb import query_kb

    relevant_docs = query_kb(question, n_results=3)
    if not relevant_docs:
        return (
            "Knowledge base not built yet. "
            "Run: python src/kb.py\n"
            "This builds the ICAR semantic search database."
        )

    context = "\n\n".join(relevant_docs)
    return (
        "Based on ICAR guidelines for Gujarat:\n\n"
        f"{context}\n\n"
        "[Source: ICAR Soil Fertility & Crop Management Guidelines, "
        "Soil Health Card Scheme - Government of India]"
    )
