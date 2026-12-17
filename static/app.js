const STYLES = [
  "Casual",
  "Streetwear",
  "Formal",
  "Bohemian",
  "Minimalist",
  "Sporty",
  "Traditional",
];

const GENDERS = ["Female", "Male", "Other"];

let selectedPreference = "cultural";
let profiles = [
  { age: "21", gender: "Female", style: "Traditional" },
  { age: "21", gender: "Male", style: "Casual" },
];

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatInr(num) {
  const n = Number(num);
  if (Number.isNaN(n)) return String(num);
  return `Rs.${Math.round(n).toLocaleString("en-IN")}`;
}

function computeDays() {
  const s = new Date($("startDateInput").value);
  const e = new Date($("endDateInput").value);
  if (Number.isNaN(s.getTime()) || Number.isNaN(e.getTime())) return 3;
  return Math.max(Math.round((e - s) / 86400000), 1);
}

function updateDurationAndTier() {
  const days = computeDays();
  $("durationBadge").textContent = `${days} night${days > 1 ? "s" : ""} • ${days + 1} days`;

  const pax = Math.max(1, parseInt($("travelersInput").value || "1", 10));
  const budget = Math.max(0, parseFloat($("budgetInput").value || "0"));
  const perPaxDay = budget / days / pax;

  let tier = "Mid-Range";
  let desc = "Mix of paid attractions, cafes, and comfortable transport";
  if (perPaxDay < 2000) {
    tier = "Budget/Backpacker";
    desc = "Focus on free sights, street food, and public transport";
  } else if (perPaxDay >= 7000) {
    tier = "Luxury/Premium";
    desc = "High-end dining, private tours, and premium experiences";
  }

  $("tierName").textContent = tier;
  $("tierBreakdown").textContent = `Rs.${Math.round(perPaxDay).toLocaleString("en-IN")} / person / day — ${desc}`;
}

function syncProfilesCount(targetCount) {
  const count = Math.max(1, Math.min(15, targetCount));
  while (profiles.length < count) {
    profiles.push({ age: "24", gender: "Other", style: "Casual" });
  }
  if (profiles.length > count) {
    profiles = profiles.slice(0, count);
  }
  renderProfilesTable();
}

function renderProfilesTable() {
  const tbody = $("profilesBody");
  tbody.innerHTML = profiles
    .map(
      (p, idx) => `
      <tr data-idx="${idx}">
        <td>${idx + 1}</td>
        <td><input type="number" min="1" max="100" class="prof-age" value="${escapeHtml(p.age)}" /></td>
        <td>
          <select class="prof-gender">
            ${GENDERS.map((g) => `<option value="${g}" ${p.gender === g ? "selected" : ""}>${g}</option>`).join("")}
          </select>
        </td>
        <td>
          <select class="prof-style">
            ${STYLES.map((s) => `<option value="${s}" ${p.style === s ? "selected" : ""}>${s}</option>`).join("")}
          </select>
        </td>
        <td>
          ${
            profiles.length > 1
              ? `<button type="button" class="row-del-btn" title="Remove guest" aria-label="Remove guest">✕</button>`
              : ""
          }
        </td>
      </tr>
    `
    )
    .join("");
}

function readProfilesFromDom() {
  const rows = [...$("profilesBody").querySelectorAll("tr")];
  profiles = rows.map((tr) => ({
    age: tr.querySelector(".prof-age").value || "24",
    gender: tr.querySelector(".prof-gender").value,
    style: tr.querySelector(".prof-style").value,
  }));
  return profiles;
}

async function loadMetadata() {
  try {
    const res = await fetch("/api/metadata");
    if (!res.ok) return;
    const data = await res.json();
    const { counts, flight_sources, destination_cities } = data;
    $("datasetBadge").textContent =
      `${counts.cities} Cities • ${(counts.restaurants + counts.hotels + counts.flights).toLocaleString("en-IN")} Records`;

    $("originCities").innerHTML = flight_sources
      .map((c) => `<option value="${escapeHtml(c)}"></option>`)
      .join("");
    $("destCities").innerHTML = destination_cities
      .map((c) => `<option value="${escapeHtml(c)}"></option>`)
      .join("");
  } catch {
    $("datasetBadge").textContent = "Offline metadata";
  }
}

function setProgress(msg, pct) {
  $("statusDrawer").classList.remove("hidden");
  $("statusText").textContent = msg;
  $("statusPct").textContent = `${pct}%`;
  $("progressFill").style.width = `${pct}%`;
}

function renderPlan(data) {
  $("emptyState").classList.add("hidden");
  $("resultsSection").classList.remove("hidden");

  const { trip, dataset_counts, weather, flights, hotels, places, restaurants, itinerary, budget, pdf_url, elapsed_sec } =
    data;

  document.body.setAttribute("data-pref", trip.preference);

  $("resPrefBadge").textContent = `TRIP STYLE: ${trip.preference.toUpperCase()} • ${trip.budget_tier.toUpperCase()}`;
  $("resRouteTitle").textContent = `${trip.departure} → ${trip.destination}`;
  $("resTripMeta").textContent =
    `${trip.start_date} to ${trip.end_date} (${trip.days} nights) • ${trip.travelers} Traveler(s) • Budget ${formatInr(trip.budget)}`;

  $("resWeatherTemp").textContent = weather.temp_c !== "N/A" ? `${weather.temp_c}°C` : "N/A";
  $("resWeatherDesc").textContent = weather.desc;
  $("resWeatherExtra").textContent = `Humidity ${weather.humidity}% • Wind ${weather.wind} km/h`;

  $("downloadPdfBtn").href = pdf_url;
  $("headerPdfBtn").href = pdf_url;
  $("headerPdfBtn").classList.remove("hidden");
  $("resElapsedMeta").textContent = `Generated in ${elapsed_sec}s`;

  // Flights
  $("flightsMatchBadge").textContent = `${dataset_counts.flights} dataset matches`;
  if (flights.options.length > 0) {
    $("flightsBody").innerHTML = flights.options
      .map(
        (f) => `
      <div class="list-row">
        <div>
          <div class="row-title">${escapeHtml(f.airline)}</div>
          <div class="row-sub">${escapeHtml(f.stops)} • Dataset</div>
        </div>
        <div class="row-price">
          ${formatInr(f.price_per_person)}/pax
          <div class="row-sub">${formatInr(f.total_price)} total</div>
        </div>
      </div>`
      )
      .join("");
  } else {
    const links = Object.entries(flights.booking_links)
      .map(([name, url]) => `<a class="ext-pill" href="${escapeHtml(url)}" target="_blank" rel="noopener">${escapeHtml(name)}</a>`)
      .join("");
    $("flightsBody").innerHTML = `
      <p class="row-sub">No direct route in Data_Train.xlsx for ${escapeHtml(trip.departure)} → ${escapeHtml(trip.destination)}. Check live fares:</p>
      <div class="fallback-links">${links}</div>`;
  }

  // Hotels
  $("hotelsMatchBadge").textContent = `${dataset_counts.hotels} dataset matches`;
  if (hotels.options.length > 0) {
    $("hotelsBody").innerHTML = hotels.options
      .map(
        (h) => `
      <div class="list-row">
        <div>
          <div class="row-title">${escapeHtml(h.name)} ${h.rating ? `★ ${h.rating}` : ""}</div>
          <div class="row-sub">${formatInr(h.price_per_night_pax)}/night/pax • Dataset</div>
          <a class="maps-link" href="${escapeHtml(h.gmaps)}" target="_blank" rel="noopener">Open in Google Maps ↗</a>
        </div>
        <div class="row-price">
          ${formatInr(h.total_price)}
          <div class="row-sub">${trip.days}n × ${trip.travelers}pax</div>
        </div>
      </div>`
      )
      .join("");
  } else {
    const links = Object.entries(hotels.booking_links)
      .map(([name, url]) => `<a class="ext-pill" href="${escapeHtml(url)}" target="_blank" rel="noopener">${escapeHtml(name)}</a>`)
      .join("");
    $("hotelsBody").innerHTML = `
      <p class="row-sub">No dataset hotels found for ${escapeHtml(trip.destination)}. Explore live stays:</p>
      <div class="fallback-links">${links}</div>`;
  }

  // Places & Restaurants
  $("placesCountPill").textContent = places.items.length;
  $("placesPanel").innerHTML = places.items
    .map(
      (p) => `
    <article class="discovery-item">
      <div>
        <div class="item-top">
          <h4 class="item-name">${escapeHtml(p.name)}</h4>
          <span class="source-tag ${p.source === "OpenTripMap" ? "tag-dataset" : "tag-llm"}">${escapeHtml(p.source)}</span>
        </div>
        ${p.wiki ? `<p class="item-desc">${escapeHtml(p.wiki)}</p>` : ""}
      </div>
      <a class="maps-link" href="${escapeHtml(p.gmaps)}" target="_blank" rel="noopener">View on Google Maps ↗</a>
    </article>`
    )
    .join("");

  $("restsCountPill").textContent = restaurants.length;
  $("restaurantsPanel").innerHTML = restaurants
    .map(
      (r) => `
    <article class="discovery-item">
      <div>
        <div class="item-top">
          <h4 class="item-name">${escapeHtml(r.name)}</h4>
          <span class="source-tag ${r.source === "Dataset" ? "tag-dataset" : "tag-llm"}">${escapeHtml(r.source)}</span>
        </div>
        <p class="item-desc">
          ${r.cuisine ? `${escapeHtml(r.cuisine)} • ` : ""}
          ${r.rating ? `★ ${r.rating} • ` : ""}
          ${r.cost ? `~Rs.${r.cost}/person` : "Local favorite"}
        </p>
      </div>
      <a class="maps-link" href="${escapeHtml(r.gmaps)}" target="_blank" rel="noopener">View on Google Maps ↗</a>
    </article>`
    )
    .join("");

  // Day-wise Itinerary
  $("itineraryRawPre").textContent = itinerary.raw_text;
  if (itinerary.days && itinerary.days.length > 0) {
    $("itineraryDaysContainer").innerHTML = itinerary.days
      .map(
        (day) => `
      <article class="day-card">
        <div class="day-header">
          <h4>${escapeHtml(day.title)}</h4>
          <span class="day-total-pill">DAY TOTAL: ${formatInr(day.day_total)}</span>
        </div>
        <div class="day-slots">
          ${day.slots
            .map(
              (s) => `
            <div class="slot-row">
              <span class="slot-time">${escapeHtml(s.time)}</span>
              <span class="slot-type">${escapeHtml(s.type)}</span>
              <span class="slot-name">
                ${escapeHtml(s.name)}
                <span class="source-tag ${s.source === "Dataset" ? "tag-dataset" : "tag-llm"}">${escapeHtml(s.source)}</span>
              </span>
              <span class="slot-cost">${escapeHtml(s.cost_label)}</span>
            </div>`
            )
            .join("")}
        </div>
        ${
          day.outfits.length > 0
            ? `<div class="outfits-box">
                <p class="outfits-heading">WEATHER-AWARE OUTFITS</p>
                ${day.outfits.map((o) => `<p class="outfit-line">• ${escapeHtml(o)}</p>`).join("")}
              </div>`
            : ""
        }
      </article>`
      )
      .join("");
  } else {
    $("itineraryDaysContainer").innerHTML = `<pre class="raw-itinerary">${escapeHtml(itinerary.raw_text)}</pre>`;
  }

  // Budget Table
  const { rows, summary } = budget;
  $("budgetTableBody").innerHTML = rows
    .map(
      (r) => `
    <tr>
      <td>${r.index}</td>
      <td><strong>${escapeHtml(r.category)}</strong></td>
      <td>${escapeHtml(r.details)}</td>
      <td class="num">${Number(r.cost).toLocaleString("en-IN")}</td>
      <td><span class="source-tag ${r.source === "Dataset" ? "tag-dataset" : "tag-llm"}">${escapeHtml(r.source)}</span></td>
    </tr>`
    )
    .join("");

  $("budgetTableFoot").innerHTML = `
    <tr>
      <td>TOTAL</td>
      <td>Estimated Trip Cost</td>
      <td>For ${trip.travelers} traveler(s)</td>
      <td class="num">${formatInr(summary.total)}</td>
      <td>${summary.within_budget ? `${formatInr(summary.remaining)} left` : `${formatInr(Math.abs(summary.remaining))} over`}</td>
    </tr>`;

  const pill = $("budgetStatusPill");
  if (summary.within_budget) {
    pill.textContent = `Within Budget (${formatInr(summary.remaining)} remaining)`;
    pill.className = "budget-status-pill status-ok";
  } else {
    pill.textContent = `Over Budget by ${formatInr(Math.abs(summary.remaining))}`;
    pill.className = "budget-status-pill status-over";
  }

  $("resultsSection").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function handleGenerate(event) {
  event.preventDefault();
  readProfilesFromDom();

  const payload = {
    departure: $("departureInput").value.trim(),
    destination: $("destinationInput").value.trim(),
    travelers: parseInt($("travelersInput").value || "2", 10),
    start_date: $("startDateInput").value,
    end_date: $("endDateInput").value,
    budget: parseFloat($("budgetInput").value || "60000"),
    preference: selectedPreference,
    traveler_profiles: profiles,
  };

  if (!payload.departure || !payload.destination) {
    setProgress("Please enter both departure and destination cities.", 0);
    return;
  }

  $("generateBtn").disabled = true;
  setProgress("Starting travel planner pipeline...", 5);

  try {
    const response = await fetch("/api/plan/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok || !response.body) {
      throw new Error(`Request failed (${response.status})`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const chunks = buffer.split("\n\n");
      buffer = chunks.pop() || "";

      for (const chunk of chunks) {
        const eventMatch = chunk.match(/^event:\s*(.+)$/m);
        const dataMatch = chunk.match(/^data:\s*(.+)$/m);
        if (!eventMatch || !dataMatch) continue;

        const evType = eventMatch[1].trim();
        const evData = JSON.parse(dataMatch[1]);

        if (evType === "progress") {
          setProgress(evData.message, evData.percent);
        } else if (evType === "complete") {
          setProgress("Success! Itinerary and PDF guide are ready.", 100);
          renderPlan(evData);
        } else if (evType === "error") {
          throw new Error(evData.message || "Planner error");
        }
      }
    }
  } catch (err) {
    setProgress(`Error: ${err.message}`, 0);
  } finally {
    $("generateBtn").disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  loadMetadata();
  renderProfilesTable();
  updateDurationAndTier();

  $("swapCitiesBtn").addEventListener("click", () => {
    const dep = $("departureInput").value;
    $("departureInput").value = $("destinationInput").value;
    $("destinationInput").value = dep;
  });

  ["startDateInput", "endDateInput", "budgetInput"].forEach((id) =>
    $(id).addEventListener("input", updateDurationAndTier)
  );

  $("travelersInput").addEventListener("input", () => {
    const count = parseInt($("travelersInput").value || "1", 10);
    if (!Number.isNaN(count)) {
      syncProfilesCount(count);
      updateDurationAndTier();
    }
  });

  $("addTravelerBtn").addEventListener("click", () => {
    readProfilesFromDom();
    profiles.push({ age: "24", gender: "Other", style: "Casual" });
    $("travelersInput").value = profiles.length;
    renderProfilesTable();
    updateDurationAndTier();
  });

  $("profilesBody").addEventListener("click", (e) => {
    if (!e.target.classList.contains("row-del-btn")) return;
    readProfilesFromDom();
    const idx = parseInt(e.target.closest("tr").dataset.idx, 10);
    if (profiles.length > 1) {
      profiles.splice(idx, 1);
      $("travelersInput").value = profiles.length;
      renderProfilesTable();
      updateDurationAndTier();
    }
  });

  document.querySelectorAll(".pref-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".pref-chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      selectedPreference = btn.dataset.value;
      document.body.setAttribute("data-pref", selectedPreference);
    });
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      const showPlaces = btn.dataset.tab === "places";
      $("placesPanel").classList.toggle("hidden", !showPlaces);
      $("restaurantsPanel").classList.toggle("hidden", showPlaces);
    });
  });

  $("toggleRawBtn").addEventListener("click", () => {
    const rawPre = $("itineraryRawPre");
    const daysWrap = $("itineraryDaysContainer");
    const showingRaw = !rawPre.classList.contains("hidden");
    rawPre.classList.toggle("hidden", showingRaw);
    daysWrap.classList.toggle("hidden", !showingRaw);
    $("toggleRawBtn").textContent = showingRaw ? "View Raw Text" : "View Structured Cards";
  });

  $("plannerForm").addEventListener("submit", handleGenerate);
});
