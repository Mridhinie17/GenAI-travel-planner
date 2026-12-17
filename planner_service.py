"""Core travel planning, dataset retrieval, LLM generation, and PDF export service."""

from __future__ import annotations

import ast
import os
import re
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from groq import Groq

# Palette aligned with travel_planner.ipynb PDF & Burgundy UI
PDF_COLORS = {
    "navy": (15, 30, 80),
    "teal": (0, 128, 128),
    "gold": (180, 140, 40),
    "coral": (210, 90, 70),
    "sage": (90, 140, 110),
    "lavndr": (110, 90, 160),
    "cream": (255, 252, 240),
    "ltgrey": (245, 245, 248),
    "midgrey": (180, 180, 185),
    "dark": (30, 30, 35),
    "white": (255, 255, 255),
}

PREF_COLOR = {
    "foodie": PDF_COLORS["coral"],
    "cultural": PDF_COLORS["gold"],
    "adventure": PDF_COLORS["sage"],
    "relaxation": PDF_COLORS["lavndr"],
}

OTM_KINDS = {
    "cultural": "historic,cultural,architecture,religion,museums",
    "adventure": "natural,amusements,sport,water",
    "foodie": "foods,restaurants,markets,fast_food",
    "relaxation": "natural,gardens,parks,beaches,thermal_springs",
}

JUNK_KEYWORDS = [
    "community", "network", "node", "boundary", "residential",
    "administrative", "unknown", "unnamed", "possible", "area",
    "district", "region", "zone", "ward", "quarter",
    "hospital", "crematorium", "cemetery", "graveyard", "school",
    "college", "smashana", "theater", "cinema", "pvr", "multiplex",
]

EMOJI_MAP = {
    "✈️": "[Plane]", "✈": "[Plane]", "\U0001f3c1": "[Dest]",
    "\U0001f465": "[Group]", "\U0001f4c5": "[Date]", "\U0001f4b0": "[Budget]",
    "\U0001f464": "[Person]", "\U0001f3af": "[Target]",
    "\U0001f324\uFE0F": "[Weather]", "\U0001f324": "[Weather]",
    "☀️": "[Sun]", "☀": "[Sun]", "\U0001f5fa\uFE0F": "[Map]", "\U0001f5fa": "[Map]",
    "\U0001f4cd": "[Pin]", "\U0001f374": "[Fork]",
    "\U0001f37d\uFE0F": "[Plate]", "\U0001f37d": "[Plate]",
    "\U0001f3e8": "[Hotel]", "⭐": "[Star]", "✅": "[OK]",
    "⚠️": "[Warn]", "⚠": "[Warn]", "❌": "[Err]",
    "\U0001f9e0": "[AI]", "\U0001f4c4": "[PDF]", "\U0001f517": "[Link]",
    "\U0001f680": "[Go]", "\U0001f4a1": "[Tip]", "\U0001f4ca": "[Data]",
    "\U0001f511": "[Key]", "\U0001f4c2": "[Folder]", "₹": "Rs.",
}


def enc(query: str) -> str:
    return urllib.parse.quote(str(query))


def cln(text: str) -> str:
    return str(text).strip().lower()


def gmaps_url(place: str, city: str = "") -> str:
    query = f"{place} {city} India".strip()
    return f"https://www.google.com/maps/search/?api=1&query={enc(query)}"


def is_valid_place(name: str) -> bool:
    return (
        isinstance(name, str)
        and len(name.strip()) > 3
        and not any(junk in name.lower() for junk in JUNK_KEYWORDS)
    )


def safe_latin1(text: Any) -> str:
    """Replace emojis with readable ASCII tags and encode safely for FPDF2."""
    out = str(text).strip()
    for emoji, replacement in EMOJI_MAP.items():
        out = out.replace(emoji, replacement)
    return out.encode("latin-1", "replace").decode("latin-1")


@dataclass
class DatasetStore:
    swiggy_df: pd.DataFrame
    hotel_df: pd.DataFrame
    flight_df: pd.DataFrame
    flight_sources: list[str]
    destination_cities: list[str]


def load_datasets(data_dir: str = "datasets") -> DatasetStore:
    """Load and clean Swiggy, HotelData, and Flight datasets."""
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

    flight_sources = sorted(
        {str(c).strip() for c in flight_df["Source"].dropna().unique() if str(c).strip()}
    )
    all_cities = (
        set(hotel_df["City"].dropna().astype(str).str.strip())
        | set(swiggy_df["city_clean"].dropna().astype(str).str.strip())
        | set(flight_df["Destination"].dropna().astype(str).str.strip())
    )
    destination_cities = sorted(c for c in all_cities if len(c) > 1)

    return DatasetStore(
        swiggy_df=swiggy_df,
        hotel_df=hotel_df,
        flight_df=flight_df,
        flight_sources=flight_sources,
        destination_cities=destination_cities,
    )


class TravelPDF(FPDF):
    def __init__(self, destination_city: str, accent_color: tuple[int, int, int]):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.destination_city = destination_city
        self.accent_color = accent_color

    def header(self) -> None:
        pass

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*PDF_COLORS["midgrey"])
        self.cell(
            0,
            8,
            safe_latin1(f"Travel Planner PRO  |  {self.destination_city}  |  Page {self.page_no()}"),
            align="C",
        )


def _filled_rect(pdf: FPDF, x: float, y: float, w: float, h: float, rgb: tuple[int, int, int]) -> None:
    pdf.set_fill_color(*rgb)
    pdf.rect(x, y, w, h, "F")


def _section_header(pdf: TravelPDF, title: str, icon: str = "", color: tuple[int, int, int] | None = None) -> None:
    color = color or pdf.accent_color
    pdf.ln(3)
    _filled_rect(pdf, 10, pdf.get_y(), 190, 9, color)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(*PDF_COLORS["white"])
    pdf.set_xy(13, pdf.get_y() + 1.5)
    pdf.cell(0, 6, safe_latin1(f"{icon}  {title}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(*PDF_COLORS["dark"])
    pdf.ln(2)


def _info_card(pdf: TravelPDF, label: str, value: str, accent_color: tuple[int, int, int] | None = None) -> None:
    accent_color = accent_color or pdf.accent_color
    _filled_rect(pdf, 10, pdf.get_y(), 190, 7, PDF_COLORS["ltgrey"])
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*accent_color)
    pdf.set_x(13)
    pdf.cell(45, 7, safe_latin1(label), ln=False)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*PDF_COLORS["dark"])
    pdf.cell(0, 7, safe_latin1(value), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)


class TravelPlannerEngine:
    """Orchestrates dataset queries, live API calls, LLM generation, and PDF export."""

    def __init__(self, store: DatasetStore) -> None:
        load_dotenv()
        self.store = store
        self.groq_key = os.getenv("GROQ_API_KEY", "").strip()
        self.otm_key = os.getenv("OPENTRIPMAP_API_KEY", "").strip()
        self.client = Groq(api_key=self.groq_key) if self.groq_key else None
        self.fast_model = "openai/gpt-oss-20b"
        self.large_model = "openai/gpt-oss-120b"
        if self.client:
            self._resolve_models()

    def _resolve_models(self) -> None:
        try:
            available = {m.id for m in self.client.models.list().data if getattr(m, "active", True)}
            fast_order = ["llama-3.1-8b-instant", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
            large_order = ["llama3-70b-8192", "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
            self.fast_model = next((m for m in fast_order if m in available), self.fast_model)
            self.large_model = next((m for m in large_order if m in available), self.large_model)
        except Exception:
            pass

    def get_weather(self, city: str) -> dict[str, str]:
        try:
            r = requests.get(f"https://wttr.in/{enc(city)}?format=j1", timeout=6).json()
            d = r["weather"][0]
            return {
                "temp_c": str(d["avgtempC"]),
                "desc": str(d["hourly"][4]["weatherDesc"][0]["value"]),
                "humidity": str(d["hourly"][4]["humidity"]),
                "wind": str(d["hourly"][4]["windspeedKmph"]),
            }
        except Exception:
            return {"temp_c": "N/A", "desc": "Unavailable", "humidity": "N/A", "wind": "N/A"}

    def wiki_snippet(self, name: str) -> str:
        try:
            title = name.split("(")[0].strip()
            r = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{enc(title)}",
                timeout=3,
            ).json()
            return str(r.get("extract", ""))[:180]
        except Exception:
            return ""

    def geocode_city(self, city: str) -> tuple[float | None, float | None]:
        try:
            url = (
                f"https://nominatim.openstreetmap.org/search"
                f"?q={enc(city)}+India&countrycodes=IN&limit=1&format=json"
            )
            r = requests.get(url, headers={"User-Agent": "TravelPlannerPro/2.0"}, timeout=6).json()
            if r:
                return float(r[0]["lat"]), float(r[0]["lon"])
        except Exception:
            pass

        if self.otm_key:
            try:
                geo = requests.get(
                    f"https://api.opentripmap.com/0.1/en/places/geoname"
                    f"?name={enc(city)}&country=IN&apikey={self.otm_key}",
                    timeout=6,
                ).json()
                if geo.get("lat") and geo.get("lon"):
                    return float(geo["lat"]), float(geo["lon"])
            except Exception:
                pass
        return None, None

    def get_places(self, city: str, preference: str, limit: int = 12) -> tuple[list[dict[str, str]], str]:
        places_out: list[dict[str, str]] = []
        seen: set[str] = set()
        otm_success = False

        if self.otm_key:
            lat, lon = self.geocode_city(city)
            if lat and lon:
                kinds = OTM_KINDS.get(preference, "historic,cultural,architecture")
                for kind_group in [k.strip() for k in kinds.split(",") if k.strip()]:
                    try:
                        url = (
                            f"https://api.opentripmap.com/0.1/en/places/radius"
                            f"?radius=8000&lon={lon}&lat={lat}&kinds={kind_group}"
                            f"&rate=1&format=json&limit=20&apikey={self.otm_key}"
                        )
                        raw = requests.get(url, timeout=7).json()
                        if not isinstance(raw, list):
                            continue
                        for item in raw:
                            nm = str(item.get("name", "")).strip()
                            if nm and nm not in seen and is_valid_place(nm):
                                seen.add(nm)
                                places_out.append({
                                    "name": nm,
                                    "gmaps": gmaps_url(nm, city),
                                    "wiki": self.wiki_snippet(nm) if len(places_out) < 8 else "",
                                    "source": "OpenTripMap",
                                })
                    except Exception:
                        continue
                if len(places_out) >= 3:
                    otm_success = True

        if not otm_success and self.client:
            llm_places = self._get_places_llm(city, preference)
            for p in llm_places:
                if p["name"] not in seen:
                    seen.add(p["name"])
                    places_out.append(p)

        if not places_out:
            places_out.append({
                "name": f"{city} City Centre",
                "gmaps": gmaps_url(city, city),
                "wiki": f"The historic and cultural core of {city}, India.",
                "source": "Fallback",
            })

        source_label = "OpenTripMap" if otm_success else "LLM Curated"
        return places_out[:limit], source_label

    def _get_places_llm(self, city: str, preference: str) -> list[dict[str, str]]:
        pref_desc = {
            "cultural": "historical monuments, temples, museums, heritage sites",
            "adventure": "trekking trails, nature spots, waterfalls, adventure parks",
            "foodie": "famous food streets, local markets, iconic eateries",
            "relaxation": "scenic viewpoints, gardens, lakes, peaceful retreats",
        }.get(preference, "popular tourist spots")
        try:
            res = self.client.chat.completions.create(
                model=self.large_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict travel data assistant. Output ONLY a valid Python list of strings. "
                            "Every place must be physically located inside the exact city named."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"List exactly 10 real, verifiable tourist attractions in {city}, India "
                            f"for a {preference} traveller ({pref_desc}). "
                            f'Output ONLY: ["Place1","Place2",...]'
                        ),
                    },
                ],
                temperature=0,
            )
            raw = res.choices[0].message.content.strip()
            lst = ast.literal_eval(raw[raw.find("[") : raw.rfind("]") + 1])
            return [
                {
                    "name": str(n).strip(),
                    "gmaps": gmaps_url(str(n).strip(), city),
                    "wiki": self.wiki_snippet(str(n).strip()),
                    "source": "LLM Curated",
                }
                for n in lst
                if is_valid_place(str(n))
            ]
        except Exception:
            return []

    def _get_restaurants_llm(self, city: str, preference: str, n: int = 8) -> list[dict[str, Any]]:
        if not self.client:
            return []
        pref_food = {
            "foodie": "famous local delicacies, street food, must-try restaurants",
            "cultural": "traditional authentic local cuisine restaurants",
            "adventure": "casual cafes, dhaba-style, energizing food spots",
            "relaxation": "rooftop restaurants, scenic dining, peaceful cafes",
        }.get(preference, "popular local restaurants")
        try:
            res = self.client.chat.completions.create(
                model=self.fast_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a food travel expert. Output ONLY a valid Python list of dicts: "
                            '[{"name":"X","cuisine":"Y","specialty":"Z"},...]. List ONLY real restaurants.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"List {n} real well-known restaurants in {city}, India focusing on {pref_food}.",
                    },
                ],
                temperature=0,
            )
            raw = res.choices[0].message.content.strip()
            lst = ast.literal_eval(raw[raw.find("[") : raw.rfind("]") + 1])
            return [
                {
                    "name": str(r.get("name", "")).strip(),
                    "cuisine": str(r.get("cuisine", "")).strip(),
                    "rating": None,
                    "cost": None,
                    "gmaps": gmaps_url(str(r.get("name", "")).strip(), city),
                    "source": "LLM Suggested",
                }
                for r in lst
                if str(r.get("name", "")).strip()
            ]
        except Exception:
            return []

    def generate_plan(
        self,
        payload: dict[str, Any],
        progress_cb: Callable[[str, int], None] | None = None,
    ) -> dict[str, Any]:
        """Execute full travel planning pipeline and return structured JSON + PDF path."""
        t0 = time.perf_counter()

        def notify(msg: str, pct: int) -> None:
            if progress_cb:
                progress_cb(msg, pct)

        departure = str(payload.get("departure", "Mumbai")).strip() or "Mumbai"
        destination = str(payload.get("destination", "Mysore")).strip() or "Mysore"
        travelers = max(1, int(payload.get("travelers", 2)))
        budget = max(1000.0, float(payload.get("budget", 60000)))
        preference = cln(payload.get("preference", "cultural"))
        if preference not in OTM_KINDS:
            preference = "cultural"

        start_date = str(payload.get("start_date", "")).strip()
        end_date = str(payload.get("end_date", "")).strip()
        days = self._compute_days(start_date, end_date)
        profiles = self._normalize_profiles(payload.get("traveler_profiles", []), travelers)

        notify("Filtering 170,951 hospitality and flight records...", 15)
        hotels_df = self.store.hotel_df[
            self.store.hotel_df["City"].apply(cln).str.contains(cln(destination), na=False)
        ]
        foods_df = self.store.swiggy_df[
            self.store.swiggy_df["city_clean"].apply(cln).str.contains(cln(destination), na=False)
        ]
        flights_df = self.store.flight_df[
            self.store.flight_df["Source"].apply(cln).str.contains(cln(departure), na=False)
            & self.store.flight_df["Destination"].apply(cln).str.contains(cln(destination), na=False)
        ]

        # Flights
        flight_options = []
        total_flight = None
        if not flights_df.empty:
            cheapest = int(flights_df["Price"].min())
            total_flight = cheapest * travelers
            for _, r in flights_df.nsmallest(3, "Price").iterrows():
                flight_options.append({
                    "airline": str(r["Airline"]),
                    "stops": str(r["Total_Stops"]),
                    "price_per_person": int(r["Price"]),
                    "total_price": int(r["Price"]) * travelers,
                })

        # Hotels
        hotel_options = []
        hotel_cost_val = None
        if not hotels_df.empty:
            top_h = hotels_df.sort_values("Rating", ascending=False, na_position="last").head(3)
            for _, row in top_h.iterrows():
                nm = str(row["hotel_name"])
                price = float(row["Price"])
                rat = float(row["Rating"]) if pd.notna(row["Rating"]) else None
                hotel_options.append({
                    "name": nm,
                    "rating": round(rat, 1) if rat is not None else None,
                    "price_per_night_pax": round(price, 0),
                    "total_price": round(price * days * travelers, 0),
                    "gmaps": gmaps_url(nm, destination),
                    "source": "Dataset",
                })
            hotel_cost_val = round(float(hotels_df["Price"].mean()) * days * travelers, 2)

        # Restaurants
        restaurant_data = []
        food_cost_val = None
        if not foods_df.empty:
            top_f = foods_df.sort_values("rating_clean", ascending=False, na_position="last").head(8)
            for _, row in top_f.iterrows():
                restaurant_data.append({
                    "name": str(row["name"]),
                    "cuisine": str(row.get("cuisine", "")) if pd.notna(row.get("cuisine")) else "",
                    "rating": round(float(row["rating_clean"]), 1) if pd.notna(row["rating_clean"]) else None,
                    "cost": round(float(row["cost_numeric"]), 0) if pd.notna(row["cost_numeric"]) else None,
                    "gmaps": gmaps_url(str(row["name"]), destination),
                    "source": "Dataset",
                })
            avg_cost = foods_df["cost_numeric"].dropna()
            if not avg_cost.empty:
                food_cost_val = round(float(avg_cost.mean()) * 3 * days * travelers, 2)
        else:
            restaurant_data = self._get_restaurants_llm(destination, preference)

        notify(f"Fetching live weather for {destination}...", 35)
        weather = self.get_weather(destination)

        notify(f"Geocoding {destination} & harvesting real attractions...", 50)
        places, places_source = self.get_places(destination, preference, limit=12)

        budget_per_day = budget / max(1, days)
        budget_per_pax_day = budget_per_day / travelers
        if budget_per_pax_day < 2000:
            budget_tier = "Budget/Backpacker"
            budget_tier_desc = "Focus on free sights, street food, and public transport"
        elif budget_per_pax_day < 7000:
            budget_tier = "Mid-Range"
            budget_tier_desc = "Mix of paid attractions, cafes, and comfortable transport"
        else:
            budget_tier = "Luxury/Premium"
            budget_tier_desc = "High-end dining, private tours, and premium experiences"

        notify("Generating budget-aligned itinerary & weather outfits...", 70)
        itinerary_text = self._generate_itinerary(
            destination=destination,
            days=days,
            start_date=start_date,
            end_date=end_date,
            travelers=travelers,
            budget=budget,
            budget_tier=f"{budget_tier} ({budget_tier_desc})",
            weather=weather,
            places=[p["name"] for p in places],
            restaurants=[r["name"] for r in restaurant_data] or list(foods_df["name"].head(15)),
            profiles=profiles,
        )
        parsed_days = self._parse_itinerary(itinerary_text)

        notify("Computing deterministic budget breakdown & compiling PDF...", 88)
        budget_rows, budget_summary = self._build_budget_breakdown(
            departure=departure,
            destination=destination,
            days=days,
            travelers=travelers,
            budget=budget,
            preference=preference,
            flight_total=total_flight,
            hotel_total=hotel_cost_val,
            food_total=food_cost_val,
            flight_airline=flight_options[0]["airline"] if flight_options else None,
        )

        plan_id = uuid.uuid4().hex[:10]
        pdf_path = self._build_pdf(
            plan_id=plan_id,
            departure=departure,
            destination=destination,
            start_date=start_date,
            end_date=end_date,
            days=days,
            travelers=travelers,
            budget=budget,
            preference=preference,
            profiles=profiles,
            weather=weather,
            flight_options=flight_options,
            flight_total=total_flight,
            hotel_options=hotel_options,
            places=places,
            restaurant_data=restaurant_data,
            itinerary_text=itinerary_text,
            budget_rows=budget_rows,
            budget_summary=budget_summary,
        )

        elapsed = round(time.perf_counter() - t0, 2)
        notify("Travel plan ready!", 100)

        return {
            "plan_id": plan_id,
            "elapsed_sec": elapsed,
            "trip": {
                "departure": departure,
                "destination": destination,
                "start_date": start_date,
                "end_date": end_date,
                "days": days,
                "travelers": travelers,
                "budget": budget,
                "preference": preference,
                "budget_tier": budget_tier,
                "budget_tier_desc": budget_tier_desc,
                "profiles": profiles,
            },
            "dataset_counts": {
                "hotels": int(len(hotels_df)),
                "restaurants": int(len(foods_df)),
                "flights": int(len(flights_df)),
            },
            "weather": weather,
            "flights": {
                "options": flight_options,
                "cheapest_total": total_flight,
                "booking_links": {
                    "Google Flights": "https://www.google.com/travel/flights",
                    "MakeMyTrip": "https://www.makemytrip.com/flights/",
                    "Skyscanner": "https://www.skyscanner.co.in/",
                    "IRCTC Trains": "https://www.irctc.co.in/nget/train-search",
                    "RedBus": "https://www.redbus.in/",
                },
            },
            "hotels": {
                "options": hotel_options,
                "avg_total": hotel_cost_val,
                "booking_links": {
                    "Booking.com": f"https://www.booking.com/search.html?ss={enc(destination)}",
                    "MakeMyTrip": "https://www.makemytrip.com/hotels/",
                    "OYO": "https://www.oyorooms.com/",
                },
            },
            "places": {"source": places_source, "items": places},
            "restaurants": restaurant_data,
            "itinerary": {"raw_text": itinerary_text, "days": parsed_days},
            "budget": {"rows": budget_rows, "summary": budget_summary},
            "pdf_path": pdf_path,
        }

    def _compute_days(self, start_str: str, end_str: str) -> int:
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
            try:
                sd = datetime.strptime(start_str, fmt).date()
                ed = datetime.strptime(end_str, fmt).date()
                return max((ed - sd).days, 1)
            except ValueError:
                continue
        return 3

    def _normalize_profiles(self, raw_profiles: list[dict[str, Any]], travelers: int) -> list[dict[str, str]]:
        profiles = []
        for idx in range(travelers):
            src = raw_profiles[idx] if idx < len(raw_profiles) else {}
            profiles.append({
                "age": str(src.get("age") or "24").strip(),
                "gender": str(src.get("gender") or "Other").strip(),
                "style": str(src.get("style") or "Casual").strip(),
            })
        return profiles

    def _generate_itinerary(
        self,
        *,
        destination: str,
        days: int,
        start_date: str,
        end_date: str,
        travelers: int,
        budget: float,
        budget_tier: str,
        weather: dict[str, str],
        places: list[str],
        restaurants: list[str],
        profiles: list[dict[str, str]],
    ) -> str:
        if not self.client:
            return "Groq API key not configured. Add GROQ_API_KEY to .env to generate AI itineraries."

        outfit_rules = "\n".join(
            f"  - Traveler {i+1}: Age {p['age']}, Gender {p['gender']}, Style {p['style']}."
            for i, p in enumerate(profiles)
        )
        outfit_fmt = "\n".join(
            f"- Traveler {i+1} ({p['gender']}, {p['age']}, {p['style']}): Top: [Item] | Bottom: [Item] | Shoes: [Item]"
            for i, p in enumerate(profiles)
        )

        prompt = f"""<task>Generate a professional {days}-day travel itinerary in {destination} for {travelers} travelers.</task>

<rules>
- START EXACTLY WITH "DAY 1". No preamble.
- Generate exactly {days} day sections (DAY 1 through DAY {days}).
- BUDGET ALIGNMENT: Total budget is Rs.{budget:.0f}. Fit {budget_tier}.
- OUTFITS: Specific outfit for EACH of the {travelers} traveler(s) based on:
{outfit_rules}
  - Live weather: {weather['temp_c']}C, {weather['desc']}.
- DATA USE: Prioritize ONLY the Places and Restaurants lists provided below.
- Label cost sources strictly as (Dataset) or (Estimated).
- ALL costs shown must be the TOTAL for {travelers} pax.
</rules>

<format>
DAY N - DD-MM-YYYY
--------------------------------------------------
09:00 AM | Visit    : PLACE_NAME      | Rs.COST ({travelers} pax) | (Source)
01:00 PM | Lunch    : RESTAURANT      | Rs.COST ({travelers} pax) | (Source)
03:00 PM | Visit    : PLACE_NAME      | Rs.COST ({travelers} pax) | (Source)
07:00 PM | Dinner   : RESTAURANT      | Rs.COST ({travelers} pax) | (Source)

OUTFITS FOR {travelers} TRAVELERS:
{outfit_fmt}
--------------------------------------------------
DAY TOTAL: Rs.COST
</format>

<data>
Places: {places[:12]}
Restaurants: {restaurants[:15]}
Dates: {start_date} to {end_date}
Weather: {weather['desc']}, {weather['temp_c']}C
</data>"""

        res = self.client.chat.completions.create(
            model=self.fast_model,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert Indian travel planner aligning suggestions strictly to dataset data, budget tier, and live weather.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return res.choices[0].message.content.strip()

    def _parse_itinerary(self, text: str) -> list[dict[str, Any]]:
        """Parse LLM itinerary text into structured days, slots, outfits, and deterministic totals."""
        day_blocks = re.split(r"(?=^DAY\s+\d+)", text.strip(), flags=re.MULTILINE | re.IGNORECASE)
        parsed: list[dict[str, Any]] = []
        for block in day_blocks:
            block = block.strip()
            if not block.upper().startswith("DAY"):
                continue
            lines = [l.strip() for l in block.splitlines() if l.strip()]
            title = lines[0]
            slots = []
            outfits = []
            day_total = 0

            for line in lines[1:]:
                slot_match = re.match(
                    r"^(\d{1,2}:\d{2}\s*(?:AM|PM)?)\s*\|\s*(Visit|Lunch|Dinner|Activity)\s*:\s*([^|]+)\|\s*([^|]+)\|?\s*(.*)$",
                    line,
                    flags=re.IGNORECASE,
                )
                if slot_match:
                    cost_nums = re.findall(r"[\d,]+", slot_match.group(4))
                    cost_val = int(cost_nums[0].replace(",", "")) if cost_nums else 0
                    day_total += cost_val
                    src_raw = slot_match.group(5).strip("() ")
                    slots.append({
                        "time": slot_match.group(1).strip(),
                        "type": slot_match.group(2).strip().title(),
                        "name": slot_match.group(3).strip(),
                        "cost_label": slot_match.group(4).strip(),
                        "cost": cost_val,
                        "source": "Dataset" if "dataset" in src_raw.lower() else "Estimated",
                    })
                elif line.startswith("- Traveler"):
                    outfits.append(line.lstrip("- ").strip())

            parsed.append({
                "title": title,
                "slots": slots,
                "outfits": outfits,
                "day_total": day_total,
            })
        return parsed

    def _build_budget_breakdown(
        self,
        *,
        departure: str,
        destination: str,
        days: int,
        travelers: int,
        budget: float,
        preference: str,
        flight_total: int | None,
        hotel_total: float | None,
        food_total: float | None,
        flight_airline: str | None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Combine exact dataset costs with LLM-estimated missing categories, then sum deterministically."""
        # Baseline reasonable Indian market estimates if LLM is unavailable
        est_map = {
            "Flights": int(4000 * travelers),
            "Hotels": int(2500 * days * travelers),
            "Food": int(800 * days * travelers),
            "Attractions": int(500 * days * travelers),
            "Local Transport": int(400 * days * travelers),
            "Shopping/Misc": int(500 * days * travelers),
        }

        if self.client:
            try:
                res = self.client.chat.completions.create(
                    model=self.fast_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Return ONLY a valid Python dict with integer INR estimates for missing Indian travel costs: "
                                '{"Flights": int, "Hotels": int, "Food": int, "Attractions": int, '
                                '"Local Transport": int, "Shopping/Misc": int}'
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Trip: {departure} to {destination}, {days} days, {travelers} travelers, "
                                f"preference={preference}, target budget=Rs.{budget:.0f}. "
                                f"All amounts = TOTAL for {travelers} travelers."
                            ),
                        },
                    ],
                    temperature=0,
                )
                raw = res.choices[0].message.content.strip()
                parsed = ast.literal_eval(raw[raw.find("{") : raw.rfind("}") + 1])
                if isinstance(parsed, dict):
                    for k in est_map:
                        if k in parsed and isinstance(parsed[k], (int, float)) and parsed[k] > 0:
                            est_map[k] = int(round(parsed[k]))
            except Exception:
                pass

        rows = [
            {
                "index": 1,
                "category": "Flights / Transit",
                "details": f"{departure} → {destination} × {travelers} pax"
                + (f" ({flight_airline})" if flight_airline else ""),
                "cost": int(flight_total) if flight_total is not None else est_map["Flights"],
                "source": "Dataset" if flight_total is not None else "Estimated",
            },
            {
                "index": 2,
                "category": "Hotels",
                "details": f"{days} nights × {travelers} pax",
                "cost": int(round(hotel_total)) if hotel_total is not None else est_map["Hotels"],
                "source": "Dataset" if hotel_total is not None else "Estimated",
            },
            {
                "index": 3,
                "category": "Food & Dining",
                "details": f"{days} days × {travelers} pax × 3 meals",
                "cost": int(round(food_total)) if food_total is not None else est_map["Food"],
                "source": "Dataset" if food_total is not None else "Estimated",
            },
            {
                "index": 4,
                "category": "Attractions",
                "details": f"{preference.title()} activities × {travelers} pax",
                "cost": est_map["Attractions"],
                "source": "Estimated",
            },
            {
                "index": 5,
                "category": "Local Transport",
                "details": f"{days} days × {travelers} pax",
                "cost": est_map["Local Transport"],
                "source": "Estimated",
            },
            {
                "index": 6,
                "category": "Shopping & Misc",
                "details": f"{days} days × {travelers} pax",
                "cost": est_map["Shopping/Misc"],
                "source": "Estimated",
            },
        ]

        grand_total = sum(r["cost"] for r in rows)
        remaining = int(round(budget - grand_total))
        summary = {
            "total": grand_total,
            "budget": int(round(budget)),
            "remaining": remaining,
            "within_budget": remaining >= 0,
        }
        return rows, summary

    def _build_pdf(
        self,
        *,
        plan_id: str,
        departure: str,
        destination: str,
        start_date: str,
        end_date: str,
        days: int,
        travelers: int,
        budget: float,
        preference: str,
        profiles: list[dict[str, str]],
        weather: dict[str, str],
        flight_options: list[dict[str, Any]],
        flight_total: int | None,
        hotel_options: list[dict[str, Any]],
        places: list[dict[str, str]],
        restaurant_data: list[dict[str, Any]],
        itinerary_text: str,
        budget_rows: list[dict[str, Any]],
        budget_summary: dict[str, Any],
    ) -> str:
        os.makedirs("/tmp/travel_pdfs", exist_ok=True)
        accent = PREF_COLOR.get(preference, PDF_COLORS["teal"])
        pdf = TravelPDF(destination_city=destination, accent_color=accent)
        pdf.set_auto_page_break(True, margin=18)

        # Page 1: Cover & Overview
        pdf.add_page()
        _filled_rect(pdf, 0, 0, 210, 60, PDF_COLORS["navy"])
        pdf.set_font("Helvetica", "B", 24)
        pdf.set_text_color(*PDF_COLORS["white"])
        pdf.set_xy(0, 12)
        pdf.cell(210, 12, safe_latin1("TRAVEL PLANNER PRO"), align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 13)
        pdf.set_text_color(*PDF_COLORS["gold"])
        pdf.cell(210, 8, safe_latin1(f"{departure}  ->  {destination}"), align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(*PDF_COLORS["cream"])
        pdf.cell(
            210,
            7,
            safe_latin1(f"{start_date} to {end_date}  |  {travelers} Traveler(s)  |  Budget Rs.{budget:,.0f}"),
            align="C",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        _filled_rect(pdf, 70, 52, 70, 12, accent)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(*PDF_COLORS["white"])
        pdf.set_xy(70, 54)
        pdf.cell(70, 8, safe_latin1(f"Trip Style: {preference.upper()}"), align="C")
        pdf.ln(18)

        _section_header(pdf, "TRIP OVERVIEW", "[Globe]", PDF_COLORS["navy"])
        _info_card(pdf, "From", departure)
        _info_card(pdf, "To", destination)
        _info_card(pdf, "Dates", f"{start_date} to {end_date} ({days} days)")
        _info_card(pdf, "Travelers", str(travelers))
        _info_card(pdf, "Budget", f"Rs.{budget:,.0f}")
        _info_card(pdf, "Preference", preference.title())

        _section_header(pdf, "TRAVELER PROFILES", "[Person]", PDF_COLORS["teal"])
        for i, p in enumerate(profiles):
            _info_card(pdf, f"Traveler {i+1}", f"Age {p['age']} | {p['gender']} | Style: {p['style']}")

        _section_header(pdf, f"LIVE WEATHER -- {destination.upper()}", "[Weather]", PDF_COLORS["teal"])
        _info_card(pdf, "Conditions", weather["desc"])
        _info_card(pdf, "Temperature", f"{weather['temp_c']} C")
        _info_card(pdf, "Humidity", f"{weather['humidity']}%")
        _info_card(pdf, "Wind", f"{weather['wind']} km/h")

        _section_header(pdf, "FLIGHTS", "[Plane]", PDF_COLORS["navy"])
        if flight_options:
            for opt in flight_options:
                _info_card(
                    pdf,
                    opt["airline"],
                    f"{opt['stops']} | Rs.{opt['price_per_person']:,}/person [Dataset]",
                )
            if flight_total:
                _info_card(pdf, "Total (cheapest)", f"Rs.{flight_total:,} for {travelers} pax")
        else:
            _info_card(pdf, "Status", "No flights in dataset — see MakeMyTrip / Google Flights / IRCTC")

        _section_header(pdf, "HOTELS", "[Hotel]", PDF_COLORS["gold"])
        if hotel_options:
            for h in hotel_options:
                rat = f"  Rated {h['rating']}" if h["rating"] else ""
                _info_card(
                    pdf,
                    h["name"],
                    f"Rs.{h['price_per_night_pax']:.0f}/night/pax{rat} | Total Rs.{h['total_price']:,.0f} [Dataset]",
                )
        else:
            _info_card(pdf, "Status", "No hotels in dataset — see Booking.com / MakeMyTrip / OYO")

        # Page 2: Places & Restaurants
        pdf.add_page()
        _section_header(pdf, f"PLACES TO VISIT ({preference.upper()})", "[Pin]", accent)
        for p in places:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(*accent)
            pdf.set_x(13)
            pdf.cell(0, 6, safe_latin1(p["name"]), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            if p.get("wiki"):
                pdf.set_font("Helvetica", "", 8)
                pdf.set_text_color(*PDF_COLORS["dark"])
                pdf.set_x(16)
                pdf.multi_cell(175, 5, safe_latin1(p["wiki"][:160]))
            pdf.set_font("Helvetica", "I", 8)
            pdf.set_text_color(*PDF_COLORS["teal"])
            pdf.set_x(16)
            pdf.cell(0, 5, safe_latin1(f"Maps: {p['gmaps']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        _section_header(pdf, "RESTAURANTS", "[Fork]", PDF_COLORS["coral"])
        for r in restaurant_data:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(*PDF_COLORS["coral"])
            pdf.set_x(13)
            pdf.cell(0, 6, safe_latin1(f"{r['name']} [{r['source']}]"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            meta = []
            if r.get("cuisine"):
                meta.append(f"Cuisine: {r['cuisine']}")
            if r.get("rating"):
                meta.append(f"Rating: {r['rating']}")
            if r.get("cost"):
                meta.append(f"~Rs.{r['cost']:.0f}/person")
            if meta:
                pdf.set_font("Helvetica", "", 8)
                pdf.set_text_color(*PDF_COLORS["dark"])
                pdf.set_x(16)
                pdf.cell(0, 5, safe_latin1(" | ".join(meta)), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # Page 3: Itinerary & Budget
        pdf.add_page()
        _section_header(pdf, "DAY-WISE ITINERARY + OUTFIT GUIDE", "[Date]", PDF_COLORS["navy"])
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*PDF_COLORS["dark"])
        for line in itinerary_text.splitlines():
            pdf.set_x(13)
            pdf.multi_cell(184, 5, safe_latin1(line))

        _section_header(pdf, "BUDGET BREAKDOWN", "[Budget]", PDF_COLORS["navy"])
        col_widths = [12, 42, 74, 34, 28]
        headers = ["#", "Category", "Details", "Cost (Rs.)", "Source"]
        _filled_rect(pdf, 10, pdf.get_y(), 190, 8, PDF_COLORS["navy"])
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*PDF_COLORS["white"])
        pdf.set_x(10)
        for idx, (w, h) in enumerate(zip(col_widths, headers)):
            pdf.cell(w, 8, safe_latin1(h), align="R" if idx >= 3 else "L", ln=False)
        pdf.ln()

        for row in budget_rows:
            _filled_rect(
                pdf,
                10,
                pdf.get_y(),
                190,
                8,
                PDF_COLORS["ltgrey"] if row["index"] % 2 == 1 else PDF_COLORS["white"],
            )
            pdf.set_font("Helvetica", "", 8)
            pdf.set_text_color(*PDF_COLORS["dark"])
            pdf.set_x(10)
            vals = [str(row["index"]), row["category"], row["details"], f"{row['cost']:,}", row["source"]]
            for idx, (w, val) in enumerate(zip(col_widths, vals)):
                pdf.cell(w, 8, safe_latin1(val[:36]), align="R" if idx >= 3 else "L", ln=False)
            pdf.ln()

        _filled_rect(pdf, 10, pdf.get_y(), 190, 9, PDF_COLORS["navy"])
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*PDF_COLORS["white"])
        pdf.set_x(10)
        tot_vals = ["TOTAL", "-", f"For {travelers} traveler(s)", f"Rs.{budget_summary['total']:,}", "-"]
        for idx, (w, val) in enumerate(zip(col_widths, tot_vals)):
            pdf.cell(w, 9, safe_latin1(val), align="R" if idx >= 3 else "L", ln=False)
        pdf.ln()

        safe_dest = re.sub(r"[^A-Za-z0-9_-]", "", destination) or "Trip"
        fname = f"/tmp/travel_pdfs/TravelPlan_{safe_dest}_{travelers}pax_{preference}_{plan_id}.pdf"
        pdf.output(fname)
        return fname
