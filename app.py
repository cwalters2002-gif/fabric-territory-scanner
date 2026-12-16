import time
import xml.etree.ElementTree as ET
import pandas as pd
import requests
import simplekml
import streamlit as st

st.set_page_config(
    page_title="Fabric Building Territory Scanner",
    page_icon="🏗️",
    layout="wide",
)

USER_AGENT = "BritespanTerritoryScanner/1.1 (dealer-prospecting-tool)"

OVERPASS_SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

# --- CACHED API HELPERS (Protects rate limits across multiple users) ---

@st.cache_data(ttl=86400, show_spinner=False)
def geocode_location(query: str):
    """Convert a City/State or ZIP code into (lat, lon, display_name)."""
    resp = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": query, "format": "jsonv2", "limit": 1, "countrycodes": "us,ca"},
        headers={"User-Agent": USER_AGENT},
        timeout=15,
    )
    resp.raise_for_status()
    results = resp.json()
    if not results:
        return None
    top = results[0]
    return float(top["lat"]), float(top["lon"]), top.get("display_name", query)


@st.cache_data(ttl=43200, show_spinner=False)
def query_overpass_zones(lat: float, lon: float, radius_miles: int, categories: tuple):
    """Query OpenStreetMap Overpass API for high-probability commercial/ag zones."""
    radius_meters = int(radius_miles * 1609.34)
    clauses = []

    if "industrial" in categories:
        clauses.append(f'way["landuse"="industrial"](around:{radius_meters},{lat},{lon});')
        clauses.append(f'relation["landuse"="industrial"](around:{radius_meters},{lat},{lon});')
    if "quarry" in categories:
        clauses.append(f'way["landuse"="quarry"](around:{radius_meters},{lat},{lon});')
    if "farmyard" in categories:
        clauses.append(f'way["landuse"="farmyard"](around:{radius_meters},{lat},{lon});')
    if "works" in categories:
        clauses.append(f'way["man_made"="works"](around:{radius_meters},{lat},{lon});')
        clauses.append(f'node["man_made"="works"](around:{radius_meters},{lat},{lon});')

    if not clauses:
        return []

    overpass_query = f"[out:json][timeout:45];\n(\n  " + "\n  ".join(clauses) + "\n);\nout center tags;"
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    diagnostics = []
    for server in OVERPASS_SERVERS:
        for attempt in range(2):
            try:
                resp = requests.post(
                    server,
                    data={"data": overpass_query},
                    headers=headers,
                    timeout=50,
                )
                body_text = (resp.text or "").strip()
                if resp.status_code != 200:
                    diagnostics.append(f"{server} -> HTTP {resp.status_code}")
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if not body_text or not body_text.lstrip().startswith("{"):
                    snippet = body_text[:80].replace("\n", " ") if body_text else "empty body"
                    diagnostics.append(f"{server} -> non-JSON response ({snippet})")
                    time.sleep(1.5 * (attempt + 1))
                    continue

                payload = resp.json()
                if "elements" not in payload:
                    diagnostics.append(f"{server} -> missing 'elements' key")
                    continue

                return payload.get("elements", [])
            except Exception as exc:
                diagnostics.append(f"{server} -> {type(exc).__name__}: {exc}")
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(
        "Map data servers returned busy or empty responses after retries. "
        "Try a smaller search radius (e.g., 10–15 miles) or fewer categories at once. "
        f"Details: {' | '.join(diagnostics[-3:])}"
    )


@st.cache_data(ttl=86400, show_spinner=False)
def reverse_geocode_point(lat: float, lon: float):
    """Look up street address from GPS coordinates (cached to respect Nominatim limits)."""
    resp = requests.get(
        "https://nominatim.openstreetmap.org/reverse",
        params={"lat": lat, "lon": lon, "format": "jsonv2", "addressdetails": 1},
        headers={"User-Agent": USER_AGENT},
        timeout=15,
    )
    if resp.status_code != 200:
        return "", "", "", "", ""
    data = resp.json()
    addr = data.get("address", {})
    house = addr.get("house_number", "")
    road = addr.get("road", "")
    street = f"{house} {road}".strip()
    city = addr.get("city") or addr.get("town") or addr.get("village") or addr.get("hamlet") or ""
    state = addr.get("state", "")
    zipcode = addr.get("postcode", "")
    full_address = data.get("display_name", "")
    return street, city, state, zipcode, full_address


def build_territory_kml(territory_name: str, elements: list) -> tuple[str, int]:
    """Convert Overpass elements into a categorized KML string."""
    kml = simplekml.Kml()
    folders = {
        "industrial": kml.newfolder(name="Industrial Parks & Yards"),
        "quarry": kml.newfolder(name="Quarries & Aggregate"),
        "farmyard": kml.newfolder(name="Farmyards & Ag Hubs"),
        "works": kml.newfolder(name="Works & Depots"),
    }
    kml.newfolder(name="Fabric Building Hits")

    count = 0
    for el in elements:
        tags = el.get("tags", {})
        elat = el.get("lat") or el.get("center", {}).get("lat")
        elon = el.get("lon") or el.get("center", {}).get("lon")
        if not elat or not elon:
            continue

        if tags.get("landuse") == "industrial":
            folder, default_name = folders["industrial"], "Industrial Zone"
        elif tags.get("landuse") == "quarry":
            folder, default_name = folders["quarry"], "Quarry / Aggregate Site"
        elif tags.get("landuse") == "farmyard":
            folder, default_name = folders["farmyard"], "Farmyard / Ag Site"
        else:
            folder, default_name = folders["works"], "Works / Depot"

        name = tags.get("name", default_name)
        pnt = folder.newpoint(name=name, coords=[(elon, elat)])
        pnt.description = f"Category: {default_name}\nLat/Lon: {elat}, {elon}"
        count += 1

    return kml.kml(), count


def parse_confirmed_pins(kml_bytes: bytes) -> list[dict]:
    """Extract unique confirmed fabric building placemarks from an uploaded KML."""
    root = ET.fromstring(kml_bytes)
    ns = {"kml": "http://www.opengis.net/kml/2.2"}
    hits = []
    seen = set()

    def extract(pm):
        name_el = pm.find("kml:name", ns)
        desc_el = pm.find("kml:description", ns)
        coord_el = pm.find(".//kml:Point/kml:coordinates", ns)
        if coord_el is None or not coord_el.text:
            return None

        name = name_el.text.strip() if (name_el is not None and name_el.text) else "Fabric Building"
        desc = desc_el.text.strip() if (desc_el is not None and desc_el.text) else ""
        parts = coord_el.text.strip().split(",")
        lon, lat = float(parts[0]), float(parts[1])

        key = (round(lat, 6), round(lon, 6))
        if key in seen:
            return None
        seen.add(key)
        return {"name": name, "notes": desc, "lat": lat, "lon": lon}

    for folder in root.findall(".//kml:Folder", ns):
        fname = folder.find("kml:name", ns)
        if fname is not None and fname.text and "fabric" in fname.text.lower():
            for pm in folder.findall(".//kml:Placemark", ns):
                item = extract(pm)
                if item:
                    hits.append(item)

    for pm in root.findall(".//kml:Placemark", ns):
        name_el = pm.find("kml:name", ns)
        if name_el is not None and name_el.text and "fabric" in name_el.text.lower():
            item = extract(pm)
            if item:
                hits.append(item)

    return hits


# --- UI LAYOUT ---

st.title("🏗️ Fabric Building Territory Scanner")
st.caption("Identify existing tensioned fabric structures for recover opportunities, add-on sales, and dealer territory mapping.")

tab1, tab2 = st.tabs(["1️⃣ Generate Territory KML", "2️⃣ Flagged Pins → Prospect CSV"])

with tab1:
    st.subheader("Step 1: Build a Target Zone Map for Google Earth")
    col1, col2 = st.columns([2, 1])

    with col1:
        location_input = st.text_input(
            "Territory Center (City, State or ZIP Code)",
            value="Wausau, WI",
            placeholder="e.g., Springfield, MO or 65802",
        )
        territory_label = st.text_input(
            "Export File Label",
            value="Wausau_WI_Territory",
            placeholder="e.g., Springfield_MO_Dealer",
        )

    with col2:
        radius_miles = st.slider("Search Radius (Miles)", min_value=5, max_value=35, value=15, step=5)
        st.markdown("**Target Site Categories**")
        inc_industrial = st.checkbox("Industrial Parks & Yards", value=True)
        inc_quarry = st.checkbox("Quarries & Aggregate Sites", value=True)
        inc_farmyard = st.checkbox("Farmyards & Ag Hubs", value=True)
        inc_works = st.checkbox("Public Works & Depots", value=True)

    if st.button("Scan Territory & Build KML", type="primary"):
        selected_cats = tuple(
            cat
            for cat, enabled in [
                ("industrial", inc_industrial),
                ("quarry", inc_quarry),
                ("farmyard", inc_farmyard),
                ("works", inc_works),
            ]
            if enabled
        )

        if not location_input.strip():
            st.warning("Please enter a City/State or ZIP code.")
        elif not selected_cats:
            st.warning("Select at least one site category to scan.")
        else:
            with st.spinner(f"Locating '{location_input}' and scanning {radius_miles}-mile radius..."):
                geo = geocode_location(location_input.strip())
                if not geo:
                    st.error(f"Could not find location '{location_input}'. Try adding a state or ZIP code.")
                else:
                    lat, lon, resolved_name = geo
                    try:
                        elements = query_overpass_zones(lat, lon, radius_miles, selected_cats)
                        kml_data, total_zones = build_territory_kml(territory_label, elements)
                        safe_name = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in territory_label).strip("_") or "Territory_Scan"

                        st.success(f"Found **{total_zones}** target zones around **{resolved_name}**.")
                        st.download_button(
                            label=f"⬇️ Download {safe_name}.kml for Google Earth",
                            data=kml_data,
                            file_name=f"{safe_name}.kml",
                            mime="application/vnd.google-earth.kml+xml",
                        )
                        with st.expander("How to use this file in Google Earth"):
                            st.markdown(
                                """
                                1. Open **Google Earth** (Web at `earth.google.com` or Google Earth Pro desktop).
                                2. Import the downloaded `.kml` file.
                                3. Click through the folders to inspect target zones and drop pins on confirmed fabric roofs (keep `Fabric` in the pin name or place them in the `Fabric Building Hits` folder).
                                4. Export your updated project/folder as a `.kml` file and upload it in **Tab 2**.
                                """
                            )
                    except Exception as err:
                        st.error(str(err))

with tab2:
    st.subheader("Step 2: Convert Flagged Google Earth Pins into a Prospect Spreadsheet")
    st.write("Upload your exported `.kml` file to automatically look up street addresses and generate a route-ready CSV.")

    uploaded_kml = st.file_uploader("Upload Flagged KML File", type=["kml"])

    if uploaded_kml is not None:
        raw_bytes = uploaded_kml.read()
        try:
            pins = parse_confirmed_pins(raw_bytes)
        except Exception as err:
            st.error(f"Could not read KML file: {err}")
            pins = []

        if not pins:
            st.warning("No confirmed fabric building pins found. Make sure pins are inside a folder with 'Fabric' in its name or have 'Fabric' in the pin name.")
        else:
            st.info(f"Detected **{len(pins)}** unique confirmed fabric building pins.")

            if st.button("Look Up Street Addresses & Build CSV", type="primary"):
                progress = st.progress(0, text="Starting address lookups...")
                rows = []

                for i, pin in enumerate(pins, 1):
                    street, city, state, zipcode, full_addr = reverse_geocode_point(
                        round(pin["lat"], 6), round(pin["lon"], 6)
                    )
                    rows.append({
                        "Pin #": i,
                        "Pin Name": pin["name"],
                        "Street Address": street,
                        "City": city,
                        "State": state,
                        "Zip": zipcode,
                        "Notes": pin["notes"],
                        "Latitude": pin["lat"],
                        "Longitude": pin["lon"],
                        "Google Maps Link": f"https://www.google.com/maps/search/?api=1&query={pin['lat']},{pin['lon']}",
                        "Full OSM Address": full_addr,
                    })
                    progress.progress(i / len(pins), text=f"Processed {i}/{len(pins)} pins...")
                    time.sleep(1.1)

                progress.empty()
                df = pd.DataFrame(rows)
                st.success(f"Completed address lookup for **{len(df)}** buildings.")
                st.dataframe(df[["Pin #", "Pin Name", "Street Address", "City", "State", "Zip", "Notes", "Google Maps Link"]], use_container_width=True)

                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Prospect List (.csv)",
                    data=csv_bytes,
                    file_name="Fabric_Buildings_Prospects.csv",
                    mime="text/csv",
                )

st.divider()
st.caption("Map & address data © OpenStreetMap contributors.")
