"""Benchmark evaluation script for GenAI Travel Planner.

Measures real, reproducible metrics missing from travel_planner.ipynb:
1. Baseline (ungrounded LLM-only) vs. Hybrid RAG + API pipeline grounding rate
2. OpenTripMap POI retrieval cleanliness (OTM geoname vs. Nominatim + 8km + JUNK filter)
3. Structured output parse rate and LLM budget arithmetic error
4. End-to-end latency (mean / p50) and Groq token usage per trip

Usage:
    export GROQ_API_KEY="..."
    export OPENTRIPMAP_API_KEY="..."
    python evaluate_planner.py
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import statistics
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from groq import Groq

JUNK_KEYWORDS = [
    "community", "network", "node", "boundary", "residential",
    "administrative", "unknown", "unnamed", "possible", "area",
    "district", "region", "zone", "ward", "quarter",
    "hospital", "crematorium", "cemetery", "graveyard", "school",
    "college", "smashana", "theater", "cinema", "pvr", "multiplex",
]

OTM_KINDS = {
    "cultural": "historic,cultural,architecture,religion,museums",
    "adventure": "natural,amusements,sport,water",
    "foodie": "foods,restaurants,markets,fast_food",
    "relaxation": "natural,gardens,parks,beaches,thermal_springs",
}

BENCHMARK_TRIPS = [
    ("Mumbai", "Delhi", 2, 3, 45000, "cultural"),
    ("Delhi", "Bangalore", 2, 3, 50000, "foodie"),
    ("Bangalore", "Hyderabad", 1, 2, 25000, "cultural"),
    ("Kolkata", "Delhi", 3, 4, 65000, "cultural"),
    ("Chennai", "Kolkata", 2, 3, 40000, "foodie"),
    ("Mumbai", "Mysore", 2, 3, 60000, "cultural"),
    ("Delhi", "Jaipur", 2, 3, 35000, "cultural"),
    ("Bangalore", "Goa", 4, 4, 80000, "relaxation"),
    ("Mumbai", "Udaipur", 2, 3, 55000, "relaxation"),
    ("Delhi", "Manali", 2, 4, 30000, "adventure"),
    ("Pune", "Hampi", 2, 3, 24000, "cultural"),
    ("Chennai", "Pondicherry", 2, 2, 20000, "relaxation"),
]


@dataclass
class TokenCounter:
    prompt: int = 0
    completion: int = 0

    def add(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage:
            self.prompt += getattr(usage, "prompt_tokens", 0) or 0
            self.completion += getattr(usage, "completion_tokens", 0) or 0

    @property
    def total(self) -> int:
        return self.prompt + self.completion


def enc(query: str) -> str:
    return urllib.parse.quote(str(query))


def cln(text: str) -> str:
    return str(text).strip().lower()


def is_valid_place(name: str) -> bool:
    return (
        isinstance(name, str)
        and len(name.strip()) > 3
        and not any(junk in name.lower() for junk in JUNK_KEYWORDS)
    )


def load_and_clean_datasets(data_dir: str = "datasets") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and clean Swiggy, HotelData, and Flight datasets matching the notebook."""
    swiggy_df = pd.read_csv(os.path.join(data_dir, "swiggy.csv"))
    hotel_df = pd.read_csv(os.path.join(data_dir, "HotelData.csv"))
    flight_df = pd.read_excel(os.path.join(data_dir, "Data_Train.xlsx"))

    flight_df = flight_df.dropna(subset=["Source", "Destination", "Price"])
    flight_df["Price"] = pd.to_numeric(flight_df["Price"], errors="coerce")
    flight_df = flight_df.dropna(subset=["Price"])
    flight_df["Price"] = flight_df["Price"].astype(int)
    flight_df["Source"] = flight_df["Source"].str.strip().replace({"Banglore": "Bangalore"})
    flight_df["Destination"] = flight_df["Destination"].str.strip().replace(
        {"Banglore": "Bangalore", "New Delhi": "Delhi"}
    )
    flight_df["Total_Stops"] = flight_df["Total_Stops"].fillna("unknown")

    hotel_df = hotel_df.dropna(subset=["Name", "City", "Price"])
    hotel_df["Price"] = pd.to_numeric(hotel_df["Price"], errors="coerce")
    hotel_df["Rating"] = pd.to_numeric(hotel_df["Rating"], errors="coerce")
    hotel_df = hotel_df.dropna(subset=["Price"])
    hotel_df = hotel_df[hotel_df["Price"] > 0].copy()
    hotel_df["City"] = hotel_df["City"].str.strip()
    hotel_df["Name"] = hotel_df["Name"].str.strip()
    hotel_df = hotel_df.rename(columns={"Name": "hotel_name"})

    swiggy_df["city_clean"] = swiggy_df["city"].str.split(",").str[-1].str.strip()
    swiggy_df["name"] = swiggy_df["name"].str.strip()
    swiggy_df["cost_numeric"] = (
        swiggy_df["cost"]
        .astype(str)
        .str.replace(r"[\u20B9Rs.\s,]", "", regex=True)
        .replace("", np.nan)
    )
    swiggy_df["cost_numeric"] = pd.to_numeric(swiggy_df["cost_numeric"], errors="coerce")
    swiggy_df["rating_clean"] = pd.to_numeric(
        swiggy_df["rating"].replace("--", np.nan), errors="coerce"
    )
    swiggy_df = swiggy_df.dropna(subset=["name", "city_clean"])

    return swiggy_df, hotel_df, flight_df


def fetch_otm_legacy(city: str, preference: str, api_key: str) -> dict[str, Any]:
    """Baseline OTM lookup (legacy geoname + single comma-joined kinds query + 20km)."""
    kinds = OTM_KINDS.get(preference, "historic,cultural,architecture")
    try:
        geo = requests.get(
            f"https://api.opentripmap.com/0.1/en/places/geoname?name={enc(city)}&country=IN&apikey={api_key}",
            timeout=6,
        ).json()
        lat, lon = geo.get("lat"), geo.get("lon")
        if not lat or not lon:
            return {"geocoded": False, "http_errors": 0, "raw_count": 0, "valid_count": 0}
        raw = requests.get(
            f"https://api.opentripmap.com/0.1/en/places/radius"
            f"?radius=20000&lon={lon}&lat={lat}&kinds={kinds}&rate=2&format=json&limit=30&apikey={api_key}",
            timeout=8,
        ).json()
        if isinstance(raw, dict) and raw.get("error"):
            return {"geocoded": True, "http_errors": 1, "raw_count": 0, "valid_count": 0}
        if not isinstance(raw, list):
            return {"geocoded": True, "http_errors": 1, "raw_count": 0, "valid_count": 0}
        names = [str(r.get("name", "")).strip() for r in raw if str(r.get("name", "")).strip()]
        valid = [n for n in dict.fromkeys(names) if is_valid_place(n)]
        return {"geocoded": True, "http_errors": 0, "raw_count": len(names), "valid_count": len(valid)}
    except Exception:
        return {"geocoded": False, "http_errors": 1, "raw_count": 0, "valid_count": 0}


def fetch_otm_improved(city: str, preference: str, api_key: str) -> dict[str, Any]:
    """Improved OTM lookup (Nominatim India geocoding + 8km core + per-kind queries + JUNK filter)."""
    kinds = OTM_KINDS.get(preference, "historic,cultural,architecture")
    lat, lon = None, None
    time.sleep(1.0)  # Respect Nominatim 1 req/sec usage policy
    try:
        nom = requests.get(
            f"https://nominatim.openstreetmap.org/search?q={enc(city)}+India&countrycodes=IN&limit=1&format=json",
            headers={"User-Agent": "TravelPlannerProEval/1.0"},
            timeout=7,
        ).json()
        if nom:
            lat, lon = float(nom[0]["lat"]), float(nom[0]["lon"])
    except Exception:
        pass

    if not lat or not lon:
        return {"geocoded": False, "http_errors": 0, "raw_count": 0, "valid_count": 0, "places": []}

    raw_count, http_errors = 0, 0
    valid_places: list[str] = []
    seen: set[str] = set()
    for kind in [k.strip() for k in kinds.split(",") if k.strip()]:
        try:
            raw = requests.get(
                f"https://api.opentripmap.com/0.1/en/places/radius"
                f"?radius=8000&lon={lon}&lat={lat}&kinds={kind}&rate=1&format=json&limit=20&apikey={api_key}",
                timeout=8,
            ).json()
            if isinstance(raw, dict) and raw.get("error"):
                http_errors += 1
                continue
            if not isinstance(raw, list):
                continue
            for item in raw:
                nm = str(item.get("name", "")).strip()
                if not nm:
                    continue
                raw_count += 1
                if nm not in seen and is_valid_place(nm):
                    seen.add(nm)
                    valid_places.append(nm)
        except Exception:
            http_errors += 1

    return {
        "geocoded": True,
        "http_errors": http_errors,
        "raw_count": raw_count,
        "valid_count": len(valid_places),
        "places": valid_places[:12],
    }


def call_groq(client: Groq, model: str, system: str, user: str, temperature: float, tokens: TokenCounter, max_tokens: int | None = None) -> str:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    res = client.chat.completions.create(**kwargs)
    tokens.add(res)
    return res.choices[0].message.content.strip()


def extract_itinerary_items(text: str) -> tuple[list[str], list[str]]:
    """Extract Visit place names and Lunch/Dinner restaurant names from formatted itinerary."""
    places = re.findall(r"Visit\s*:\s*([^|\n]+)", text, flags=re.IGNORECASE)
    restaurants = re.findall(r"(?:Lunch|Dinner)\s*:\s*([^|\n]+)", text, flags=re.IGNORECASE)
    return [p.strip() for p in places if p.strip()], [r.strip() for r in restaurants if r.strip()]


def match_rate(predicted: list[str], reference: list[str]) -> float:
    """Fraction of predicted items matching a reference item (case-insensitive substring)."""
    if not predicted:
        return 0.0
    ref_lower = [r.lower() for r in reference]
    hits = 0
    for item in predicted:
        item_l = item.lower()
        if any(item_l in r or r in item_l for r in ref_lower):
            hits += 1
    return hits / len(predicted)


def check_budget_arithmetic(table_md: str) -> tuple[bool, float | None]:
    """Validate markdown table parsing and calculate % drift between row sum and TOTAL."""
    lines = [l.strip() for l in table_md.splitlines() if l.strip().startswith("|")]
    if len(lines) < 4:
        return False, None
    row_costs: list[float] = []
    reported_total: float | None = None
    for line in lines:
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 4 or cols[0].startswith("---") or cols[0] == "#":
            continue
        cost_match = re.search(r"[\d,]+(?:\.\d+)?", cols[3])
        if not cost_match:
            continue
        val = float(cost_match.group(0).replace(",", ""))
        if "TOTAL" in cols[0].upper():
            reported_total = val
        elif cols[0].isdigit():
            row_costs.append(val)
    if not row_costs or reported_total is None or reported_total == 0:
        return False, None
    expected = sum(row_costs)
    drift_pct = abs(reported_total - expected) / expected * 100.0
    return True, drift_pct


def resolve_groq_models(client: Groq, primary: str | None, fallback: str | None) -> tuple[str, str]:
    """Use requested models if active, otherwise fall back to active Groq chat models."""
    available = {m.id for m in client.models.list().data if getattr(m, "active", True)}
    fast_candidates = [primary, "llama-3.1-8b-instant", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
    large_candidates = [fallback, "llama3-70b-8192", "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
    chosen_fast = next((m for m in fast_candidates if m and m in available), "")
    chosen_large = next((m for m in large_candidates if m and m in available), "")
    if not chosen_fast or not chosen_large:
        raise SystemExit(f"No suitable active Groq chat models found. Available: {sorted(available)}")
    return chosen_fast, chosen_large


def evaluate_live(args: argparse.Namespace) -> None:
    load_dotenv()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    otm_key = os.getenv("OPENTRIPMAP_API_KEY", "").strip()
    if not groq_key or not otm_key:
        raise SystemExit("Set GROQ_API_KEY and OPENTRIPMAP_API_KEY before running live evaluation.")

    swiggy_df, hotel_df, flight_df = load_and_clean_datasets(args.data_dir)
    client = Groq(api_key=groq_key)
    fast_model, large_model = resolve_groq_models(client, args.model, args.fallback_model)
    print(f"Using Groq models: fast={fast_model}, places_fallback={large_model}")

    trips = BENCHMARK_TRIPS[: args.limit]
    latencies: list[float] = []
    token_totals: list[int] = []

    legacy_geo_ok, improved_geo_ok = 0, 0
    legacy_http_err, improved_http_err = 0, 0
    legacy_valid_total, improved_valid_total = 0, 0

    baseline_rest_rates: list[float] = []
    rag_rest_rates: list[float] = []
    rag_place_rates: list[float] = []
    budget_parse_ok, budget_drifts = 0, []
    fallback_parse_attempts, fallback_parse_ok = 0, 0

    for dep, dest, pax, days, budget, pref in trips:
        pipeline_tokens = TokenCounter()
        baseline_tokens = TokenCounter()

        # 1. Baseline OTM lookup (measured separately from pipeline latency)
        leg = fetch_otm_legacy(dest, pref, otm_key)
        legacy_geo_ok += int(leg["geocoded"])
        legacy_http_err += leg["http_errors"]
        legacy_valid_total += leg["valid_count"]

        t_pipe_start = time.perf_counter()

        foods = swiggy_df[swiggy_df["city_clean"].apply(cln).str.contains(cln(dest), na=False)]
        hotels = hotel_df[hotel_df["City"].apply(cln).str.contains(cln(dest), na=False)]
        flights = flight_df[
            flight_df["Source"].apply(cln).str.contains(cln(dep))
            & flight_df["Destination"].apply(cln).str.contains(cln(dest))
        ]

        # Improved OTM retrieval
        imp = fetch_otm_improved(dest, pref, otm_key)
        improved_geo_ok += int(imp["geocoded"])
        improved_http_err += imp["http_errors"]
        improved_valid_total += imp["valid_count"]

        places = list(imp["places"])
        if len(places) < 3:
            fallback_parse_attempts += 1
            raw_p = call_groq(
                client,
                large_model,
                'Output ONLY a valid Python list of strings. Format: ["Place1","Place2",...]',
                f"List 10 real verifiable {pref} tourist attractions strictly inside {dest}, India.",
                0.0,
                pipeline_tokens,
            )
            try:
                parsed = ast.literal_eval(raw_p[raw_p.find("[") : raw_p.rfind("]") + 1])
                if isinstance(parsed, list):
                    fallback_parse_ok += 1
                    places.extend([str(p).strip() for p in parsed if is_valid_place(str(p))])
            except Exception:
                pass

        city_restaurants = list(foods["name"].unique())
        top_restaurants = (
            list(foods.sort_values("rating_clean", ascending=False, na_position="last")["name"].head(15))
            if not foods.empty
            else []
        )

        # 2. Hybrid RAG itinerary (grounded in retrieved places + restaurants)
        rag_prompt = (
            f"Generate a {days}-day {pref} itinerary in {dest} for {pax} travelers (budget Rs.{budget}).\n"
            f"Prioritize ONLY Places: {places}\n"
            f"Prioritize ONLY Restaurants: {top_restaurants}\n"
            f"Format lines strictly as:\n"
            f"09:00 AM | Visit : PLACE_NAME | Rs.COST ({pax} pax) | (Dataset)\n"
            f"01:00 PM | Lunch : RESTAURANT | Rs.COST ({pax} pax) | (Dataset)\n"
            f"03:00 PM | Visit : PLACE_NAME | Rs.COST ({pax} pax) | (Dataset)\n"
            f"07:00 PM | Dinner : RESTAURANT | Rs.COST ({pax} pax) | (Dataset)"
        )
        rag_text = call_groq(
            client,
            fast_model,
            "You are an expert travel planner grounded strictly in provided data.",
            rag_prompt,
            0.2,
            pipeline_tokens,
        )
        rag_places, rag_rests = extract_itinerary_items(rag_text)
        rag_place_rates.append(match_rate(rag_places, places))
        if city_restaurants:
            rag_rest_rates.append(match_rate(rag_rests, city_restaurants))

        # 3. Budget table parse + arithmetic drift check
        flight_str = f"Rs.{int(flights['Price'].min()) * pax}" if not flights.empty else f"Estimate {dep}->{dest}"
        hotel_str = f"Rs.{round(hotels['Price'].mean() * days * pax, 0)}" if not hotels.empty else "Estimate"
        food_avg = foods["cost_numeric"].dropna().mean() if not foods.empty else np.nan
        food_str = f"Rs.{round(food_avg * 3 * days * pax, 0)}" if pd.notna(food_avg) else "Estimate"
        budget_prompt = (
            f"Output ONLY one markdown table for {pax} pax, {days} days, budget Rs.{budget}.\n"
            f"| # | Category | Details | Cost (Rs.) | Source |\n|---|---|---|---|---|\n"
            f"| 1 | Flights | {dep}->{dest} | {flight_str} | Dataset |\n"
            f"| 2 | Hotels | {days}n | {hotel_str} | Dataset |\n"
            f"| 3 | Food | {days}d | {food_str} | Dataset |\n"
            f"| 4 | Attractions | {pref} | FILL | Estimated |\n"
            f"| 5 | Local Transport | {days}d | FILL | Estimated |\n"
            f"| 6 | Shopping/Misc | {days}d | FILL | Estimated |\n"
            f"| TOTAL | - | Total | GRAND_SUM | - |"
        )
        budget_md = call_groq(
            client,
            fast_model,
            "Output ONLY one markdown table. First char must be |. Zero prose.",
            budget_prompt,
            0.0,
            pipeline_tokens,
            max_tokens=800,
        )
        parsed_ok, drift = check_budget_arithmetic(budget_md)
        budget_parse_ok += int(parsed_ok)
        if drift is not None:
            budget_drifts.append(drift)

        elapsed = time.perf_counter() - t_pipe_start
        latencies.append(elapsed)
        token_totals.append(pipeline_tokens.total)

        # 4. Baseline LLM-only itinerary (measured separately from pipeline latency)
        baseline_prompt = (
            f"Generate a {days}-day {pref} travel itinerary in {dest}, India for {pax} travelers, "
            f"budget Rs.{budget}. For each day output lines strictly in format:\n"
            f"09:00 AM | Visit : PLACE_NAME | Rs.COST ({pax} pax) | (Estimated)\n"
            f"01:00 PM | Lunch : RESTAURANT | Rs.COST ({pax} pax) | (Estimated)\n"
            f"03:00 PM | Visit : PLACE_NAME | Rs.COST ({pax} pax) | (Estimated)\n"
            f"07:00 PM | Dinner : RESTAURANT | Rs.COST ({pax} pax) | (Estimated)"
        )
        baseline_text = call_groq(
            client,
            fast_model,
            "You are a travel planner.",
            baseline_prompt,
            0.2,
            baseline_tokens,
        )
        _, base_rests = extract_itinerary_items(baseline_text)
        if city_restaurants:
            baseline_rest_rates.append(match_rate(base_rests, city_restaurants))

        print(f"Evaluated {dep} -> {dest} | pipeline {elapsed:.2f}s | {pipeline_tokens.total} tokens")

    n = len(trips)
    print("\n" + "=" * 60)
    print(f"EVALUATION SUMMARY ({n} benchmark trips)")
    print("=" * 60)
    print(f"OTM Geocoding Success  : Legacy {legacy_geo_ok}/{n} ({legacy_geo_ok/n*100:.1f}%) -> Improved {improved_geo_ok}/{n} ({improved_geo_ok/n*100:.1f}%)")
    print(f"OTM HTTP Errors        : Legacy {legacy_http_err} -> Improved {improved_http_err}")
    print(f"OTM Valid POIs Found   : Legacy {legacy_valid_total} -> Improved {improved_valid_total}")
    if baseline_rest_rates and rag_rest_rates:
        print(
            f"Restaurant Grounding   : Baseline {statistics.mean(baseline_rest_rates)*100:.1f}% "
            f"-> Hybrid RAG {statistics.mean(rag_rest_rates)*100:.1f}%"
        )
    if rag_place_rates:
        print(f"Place Grounding (RAG)  : {statistics.mean(rag_place_rates)*100:.1f}%")
    if fallback_parse_attempts:
        print(f"LLM List Parse Rate    : {fallback_parse_ok}/{fallback_parse_attempts} ({fallback_parse_ok/fallback_parse_attempts*100:.1f}%)")
    print(f"Budget Table Parse Rate: {budget_parse_ok}/{n} ({budget_parse_ok/n*100:.1f}%)")
    if budget_drifts:
        print(f"Budget Arithmetic Drift: mean {statistics.mean(budget_drifts):.2f}% (max {max(budget_drifts):.2f}%)")
    print(f"Latency per Trip       : mean {statistics.mean(latencies):.2f}s | p50 {statistics.median(latencies):.2f}s")
    print(f"Tokens per Trip        : mean {statistics.mean(token_totals):.0f} | p50 {statistics.median(token_totals):.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GenAI Travel Planner metrics.")
    parser.add_argument("--data-dir", default="datasets", help="Directory containing swiggy.csv, HotelData.csv, Data_Train.xlsx")
    parser.add_argument("--limit", type=int, default=len(BENCHMARK_TRIPS), help="Number of benchmark trips to run")
    parser.add_argument("--model", default=None, help="Primary Groq model (auto-detects active replacement if deprecated)")
    parser.add_argument("--fallback-model", default=None, help="Places-fallback Groq model")
    args = parser.parse_args()
    evaluate_live(args)


if __name__ == "__main__":
    main()
