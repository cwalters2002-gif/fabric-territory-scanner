import math
import os
import time
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from rasterio.transform import xy
from rasterio.warp import transform
from rasterio.windows import from_bounds
import requests
import simplekml
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Britespan Fabric Building Scanner (v2)",
    page_icon="🏗️",
    layout="wide",
)

USER_AGENT = "BritespanTerritoryScanner/2.1 (fabric-building-detector)"
WEIGHT_DEFAULTS = ["models/best_v2.pt", "models/best.pt", "best_v2.pt", "best.pt"]

OVERPASS_SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]


def resolve_default_weights() -> str | None:
    for path in WEIGHT_DEFAULTS:
        if os.path.exists(path):
            return path
    return None


@st.cache_resource(show_spinner="Loading fabric building model weights...")
def load_detector(weights_path: str):
    return YOLO(weights_path)


@st.cache_resource(show_spinner="Connecting to USDA NAIP STAC catalog...")
def get_naip_catalog():
    return pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )


@st.cache_data(ttl=86400, show_spinner=False)
def geocode_location(query: str):
    resp = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": query, "format": "jsonv2", "limit": 1, "countrycodes": "us"},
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
def query_candidate_centers(lat: float, lon: float, radius_miles: int, categories: tuple, max_sites: int = 50):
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

    if not clauses:
        return []

    query = f"[out:json][timeout:45];(\n  " + "\n  ".join(clauses) + "\n);out center tags;"
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    for server in OVERPASS_SERVERS:
        try:
            resp = requests.post(server, data={"data": query}, headers=headers, timeout=50)
            text = (resp.text or "").strip()
            if resp.status_code == 200 and text.startswith("{"):
                elements = resp.json().get("elements", [])
                centers = []
                for el in elements:
                    clat = el.get("lat") or el.get("center", {}).get("lat")
                    clon = el.get("lon") or el.get("center", {}).get("lon")
                    if clat is not None and clon is not None:
                        tags = el.get("tags", {})
                        zone_type = (
                            "Industrial Zone" if tags.get("landuse") == "industrial"
                            else "Quarry / Aggregate" if tags.get("landuse") == "quarry"
                            else "Farmyard / Ag" if tags.get("landuse") == "farmyard"
                            else "Works / Depot"
                        )
                        centers.append({
                            "zone_name": tags.get("name", zone_type),
                            "zone_type": zone_type,
                            "lat": float(clat),
                            "lon": float(clon),
                        })
                return centers[:max_sites]
        except Exception:
            continue

    raise RuntimeError("Candidate zone servers were busy. Try a smaller radius or fewer categories.")


def fetch_naip_cutout(catalog, lat: float, lon: float, half_size_m: int = 75):
    search = catalog.search(
        collections=["naip"],
        intersects={"type": "Point", "coordinates": [lon, lat]},
        max_items=5,
    )
    items = sorted(list(search.items()), key=lambda x: x.datetime, reverse=True)
    if not items:
        return None, None, None, None

    item = items[0]
    year = item.datetime.year
    href = item.assets["image"].href

    with rasterio.Env(
        GDAL_HTTP_TIMEOUT=10,
        GDAL_HTTP_MAX_RETRY=1,
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    ):
        with rasterio.open(href) as src:
            xs, ys = transform("EPSG:4326", src.crs, [lon], [lat])
            cx, cy = xs[0], ys[0]
            window = from_bounds(
                cx - half_size_m, cy - half_size_m,
                cx + half_size_m, cy + half_size_m,
                src.transform,
            )
            win_transform = src.window_transform(window)
            rgb = src.read([1, 2, 3], window=window, boundless=True, fill_value=0)
            img = np.moveaxis(rgb, 0, -1).astype(np.uint8)
            return img, win_transform, src.crs, year


def detections_to_coords(boxes_xyxy, win_transform, src_crs):
    coords = []
    for box in boxes_xyxy:
        x1, y1, x2, y2 = box
        px = (x1 + x2) / 2.0
        py = (y1 + y2) / 2.0
        mx, my = xy(win_transform, py, px, offset="center")
        lons, lats = transform(src_crs, "EPSG:4326", [mx], [my])
        coords.append((float(lats[0]), float(lons[0])))
    return coords


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def deduplicate_detections(detections: list[dict], min_dist_m: float = 25.0) -> list[dict]:
    kept = []
    for det in sorted(detections, key=lambda d: d["confidence"], reverse=True):
        if all(haversine_meters(det["lat"], det["lon"], k["lat"], k["lon"]) >= min_dist_m for k in kept):
            kept.append(det)
    return kept


def build_hits_kml(detections: list[dict]) -> str:
    kml = simplekml.Kml()
    folder = kml.newfolder(name="Fabric Building Hits (v2)")
    for idx, det in enumerate(detections, 1):
        pnt = folder.newpoint(
            name=f"Fabric Building #{idx} ({det['confidence']:.0%})",
            coords=[(det["lon"], det["lat"])],
        )
        pnt.description = (
            f"Detected via best_v2.pt on NAIP (conf: {det['confidence']:.2f}, year: {det['naip_year']})\n"
            f"Candidate Zone: {det['zone_name']} ({det['zone_type']})\n"
            f"Lat/Lon: {det['lat']:.6f}, {det['lon']:.6f}"
        )
    return kml.kml()


@st.cache_data(ttl=86400, show_spinner=False)
def reverse_geocode_point(lat: float, lon: float):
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
    full_addr = data.get("display_name", "")
    return street, city, state, zipcode, full_addr


def parse_confirmed_pins(kml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(kml_bytes)
    ns = {"kml": "http://www.opengis.net/kml/2.2"}
    hits = []
    seen = set()

    for pm in root.findall(".//kml:Placemark", ns):
        name_el = pm.find("kml:name", ns)
        desc_el = pm.find("kml:description", ns)
        coord_el = pm.find(".//kml:Point/kml:coordinates", ns)
        if coord_el is None or not coord_el.text:
            continue
        name = name_el.text.strip() if (name_el is not None and name_el.text) else "Fabric Building"
        if "fabric" not in name.lower():
            continue
        desc = desc_el.text.strip() if (desc_el is not None and desc_el.text) else ""
        parts = coord_el.text.strip().split(",")
        lon, lat = float(parts[0]), float(parts[1])
        key = (round(lat, 6), round(lon, 6))
        if key not in seen:
            seen.add(key)
            hits.append({"name": name, "notes": desc, "lat": lat, "lon": lon})
    return hits


# --- SIDEBAR: MODEL & SCAN GUARDRAILS ---
st.sidebar.header("Model Configuration")
weights_override = st.sidebar.file_uploader("Upload Custom Weights (.pt)", type=["pt"])
dedup_meters = st.sidebar.slider("Duplicate Pin Distance Filter (m)", min_value=10, max_value=75, value=25, step=5)

default_weights = resolve_default_weights()
active_weights = None
if weights_override is not None:
    upload_path = "/tmp/active_fabric_weights.pt"
    with open(upload_path, "wb") as f:
        f.write(weights_override.read())
    active_weights = upload_path
elif default_weights:
    active_weights = default_weights

if active_weights:
    st.sidebar.success(f"Active weights: `{active_weights}`")
else:
    st.sidebar.warning("No `.pt` weights found at `models/best_v2.pt` or `models/best.pt`.")

st.title("🏗️ Fabric Building Scanner")
st.caption("Detect existing fabric buildings on USDA NAIP imagery using `best_v2.pt`, then export KMLs and route-ready prospect CSVs.")

tab1, tab2 = st.tabs(["1️⃣ Detect Fabric Buildings", "2️⃣ KML → Prospect CSV"])

with tab1:
    if not active_weights:
        st.warning(
            "Upload `best_v2.pt` to `models/best_v2.pt` in your GitHub repository (or upload a `.pt` file in the sidebar) to run territory detection."
        )
    else:
        col1, col2 = st.columns([2, 1])
        with col1:
            location_input = st.text_input("Territory Center (City, State or ZIP)", value="Wausau, WI")
            export_prefix = st.text_input("Export File Name", value="Fabric_Hits_v2")
        with col2:
            radius_miles = st.slider("Search Radius (Miles)", min_value=5, max_value=25, value=10, step=5)
            conf_threshold = st.slider("Confidence Threshold", min_value=0.15, max_value=0.85, value=0.35, step=0.05)
            max_sites = st.slider("Max Candidate Zones to Scan", min_value=15, max_value=100, value=50, step=15)

        c1, c2, c3, c4 = st.columns(4)
        inc_ind = c1.checkbox("Industrial Zones", value=True)
        inc_quarry = c2.checkbox("Quarries / Aggregate", value=True)
        inc_farm = c3.checkbox("Farmyards / Ag", value=False)
        inc_works = c4.checkbox("Works / Depots", value=True)

        if st.button("Scan Territory for Fabric Buildings", type="primary"):
            cats = tuple(
                k for k, v in [
                    ("industrial", inc_ind),
                    ("quarry", inc_quarry),
                    ("farmyard", inc_farm),
                    ("works", inc_works),
                ] if v
            )
            geo = geocode_location(location_input.strip())
            if not geo:
                st.error("Could not find that location. Try a City, State or ZIP code.")
            elif not cats:
                st.warning("Select at least one candidate zone type.")
            else:
                lat, lon, resolved = geo
                model = load_detector(active_weights)
                catalog = get_naip_catalog()

                with st.spinner(f"Querying candidate zones around {resolved}..."):
                    centers = query_candidate_centers(lat, lon, radius_miles, cats, max_sites=max_sites)

                if not centers:
                    st.info("No candidate zones found for that radius and category selection.")
                else:
                    prog = st.progress(0, text="Running best_v2.pt on NAIP cutouts...")
                    raw_hits = []
                    preview_images = []

                    for idx, site in enumerate(centers, 1):
                        prog.progress(idx / len(centers), text=f"Scanning {idx}/{len(centers)}: {site['zone_name']}")
                        try:
                            img, win_tf, src_crs, year = fetch_naip_cutout(catalog, site["lat"], site["lon"])
                            if img is None or img.size == 0:
                                continue

                            preds = model.predict(img, conf=conf_threshold, imgsz=640, verbose=False)
                            res = preds[0]
                            if res.boxes is not None and len(res.boxes) > 0:
                                boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                                confs = res.boxes.conf.cpu().numpy()
                                coords = detections_to_coords(boxes_xyxy, win_tf, src_crs)

                                for (dlat, dlon), conf in zip(coords, confs):
                                    raw_hits.append({
                                        "zone_name": site["zone_name"],
                                        "zone_type": site["zone_type"],
                                        "lat": round(dlat, 6),
                                        "lon": round(dlon, 6),
                                        "confidence": float(conf),
                                        "naip_year": year,
                                    })

                                if len(preview_images) < 8:
                                    annotated = res.plot()[:, :, ::-1]
                                    preview_images.append((f"{site['zone_name']} ({year})", annotated))
                        except Exception:
                            continue

                    prog.empty()
                    final_hits = deduplicate_detections(raw_hits, min_dist_m=float(dedup_meters))

                    if not final_hits:
                        st.warning(
                            f"Scanned {len(centers)} candidate zones around {resolved}—no fabric buildings met {conf_threshold:.0%} confidence."
                        )
                    else:
                        df_hits = pd.DataFrame(final_hits)
                        df_hits["Google Maps Link"] = df_hits.apply(
                            lambda r: f"https://www.google.com/maps/search/?api=1&query={r['lat']},{r['lon']}", axis=1
                        )
                        st.success(
                            f"Found **{len(df_hits)}** unique fabric building detections around **{resolved}** (filtered from {len(raw_hits)} raw boxes)."
                        )

                        safe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in export_prefix).strip("_") or "Fabric_Hits_v2"
                        st.download_button(
                            label=f"⬇️ Download {safe}.kml for Google Earth",
                            data=build_hits_kml(final_hits),
                            file_name=f"{safe}.kml",
                            mime="application/vnd.google-earth.kml+xml",
                        )
                        st.download_button(
                            label=f"⬇️ Download {safe}.csv",
                            data=df_hits.to_csv(index=False).encode("utf-8"),
                            file_name=f"{safe}.csv",
                            mime="text/csv",
                        )

                        st.dataframe(df_hits, use_container_width=True)

                        if preview_images:
                            st.subheader("Sample Model Detections")
                            cols = st.columns(4)
                            for i, (caption, arr) in enumerate(preview_images):
                                with cols[i % 4]:
                                    st.image(arr, caption=caption, use_container_width=True)

with tab2:
    st.subheader("Convert Confirmed KML Pins into a Route-Ready CSV")
    uploaded_kml = st.file_uploader("Upload KML File", type=["kml"])
    if uploaded_kml is not None:
        pins = parse_confirmed_pins(uploaded_kml.read())
        st.info(f"Found **{len(pins)}** fabric building pins.")
        if pins and st.button("Look Up Street Addresses & Export CSV", type="primary"):
            prog = st.progress(0, text="Looking up street addresses...")
            rows = []
            for i, p in enumerate(pins, 1):
                street, city, state, zipcode, full_addr = reverse_geocode_point(round(p["lat"], 6), round(p["lon"], 6))
                rows.append({
                    "Pin #": i,
                    "Pin Name": p["name"],
                    "Street Address": street,
                    "City": city,
                    "State": state,
                    "Zip": zipcode,
                    "Notes": p["notes"],
                    "Latitude": p["lat"],
                    "Longitude": p["lon"],
                    "Google Maps Link": f"https://www.google.com/maps/search/?api=1&query={p['lat']},{p['lon']}",
                    "Full OSM Address": full_addr,
                })
                prog.progress(i / len(pins), text=f"Geocoded {i}/{len(pins)}...")
                time.sleep(1.1)
            prog.empty()
            out_df = pd.DataFrame(rows)
            st.dataframe(out_df, use_container_width=True)
            st.download_button(
                label="⬇️ Download Prospect CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="Fabric_Buildings_Prospects.csv",
                mime="text/csv",
            )

st.divider()
st.caption("Aerial imagery: USDA NAIP via Microsoft Planetary Computer | Map & address data © OpenStreetMap contributors.")
