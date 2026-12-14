
"""
Scrapes passenger car listings from ss.com (Cars category).

How it works:
1. Fetches the list of brands from /en/transport/cars/ (English version of the site:

     field names and values are directly in English)
  2. For each brand, iterates through all listing pages and collects ad URLs
  3. For each ad, opens the card and extracts the parameters
  4. Thread 1 (parser) writes raw data to cars_raw.csv and pushes rows to a queue
  5. Thread 2 (cleaner) cleans brand, model, color, engine -> cars_clean.csv
  (resumable: can be interrupted via Ctrl+C and restarted)

Phone numbers, VINs, and license plate numbers are not collected.

Usage:
    pip install requests beautifulsoup4 lxml pandas
    python scrape_ss_cars.py                    # everything
    python scrape_ss_cars.py --brands audi bmw  # selected brands only
    python scrape_ss_cars.py --limit 50         # test mode: max 50 ads per brand
"""
import argparse
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import collections
import itertools
import queue
import threading

import requests
from bs4 import BeautifulSoup

try:  # lxml is faster; if not installed, falls back to built-in html.parser
    import lxml  # noqa: F401
    PARSER = "lxml"
except ImportError:
    PARSER = "html.parser"

try:  # optional: mimics a real Chrome browser at the TLS level (pip install curl_cffi)
    from curl_cffi import requests as cffi_requests
except ImportError:
    cffi_requests = None
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://www.ss.com"
LANG = "en"  # site language in URLs: 'en' provides English field names and values
CARS_ROOT = f"{BASE}/{LANG}/transport/cars/"
RAW_CSV = Path("cars_raw.csv")      # raw data (Thread 1)
CLEAN_CSV = Path("cars_clean.csv")  # cleaned data (Thread 2)
URLS_CACHE = Path("urls_cache.json")

# All values are saved AS IS (as text), cleaning is done later, for example in R
FIELDS = [
    "ad_id", "url", "brand", "model", "price", "year", "engine",
    "transmission", "mileage", "color", "body_type", "tech_inspection",
    "region", "posted_at", "n_photos", "equipment", "is_sell",
]

# Service sections that look like brands in URLs
NOT_BRANDS = {
    "new", "search", "filter", "other", "sell", "buy", "exchange", "rss",
    "sell-parts", "wanted", "rent", "today", "today-5", "today-2", "page",
}

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
})
session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=4, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504))))

DELAY = (2.0, 5.0)  # delay between requests in seconds (to avoid overloading the site)
MAX_ATTEMPTS = 5

# Optional proxies: proxies.txt file, one per line, e.g.:
#   http://user:pass@1.2.3.4:8080
# If the file does not exist, requests go directly. Proxies are used in rotation.
PROXIES_FILE = Path("proxies.txt")
PROXIES = [p.strip() for p in PROXIES_FILE.read_text().splitlines()
           if p.strip() and not p.startswith("#")] if PROXIES_FILE.exists() else []
_proxy_cycle = itertools.cycle(PROXIES) if PROXIES else None


def _request(url):
    proxy = next(_proxy_cycle) if _proxy_cycle else None
    proxies = {"http": proxy, "https": proxy} if proxy else None
    if cffi_requests:
        return cffi_requests.get(url, impersonate="chrome", proxies=proxies,
                                 headers={"Accept-Language": "en-US,en;q=0.9"}, timeout=30)
    return session.get(url, proxies=proxies, timeout=30)


def get(url):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        time.sleep(random.uniform(*DELAY))
        try:
            r = _request(url)
        except Exception as e:  # network error / dead proxy: try the next one
            print(f"  ! network error ({e.__class__.__name__}), attempt {attempt}", file=sys.stderr)
            # time.sleep(5 * attempt) # Original commented typo fix kept intact or cleaned

            continue
        if r.status_code == 404:
            return None
        if r.status_code in (403, 429) or r.status_code >= 500:
            wait = 30 * attempt  # asked to slow down: wait longer with each attempt
            print(f"  ! HTTP {r.status_code}, waiting {wait} s (attempt {attempt})", file=sys.stderr)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return BeautifulSoup(r.text, PARSER)
    raise RuntimeError(f"failed to load {url}")


# ---------- 1. Brands and listing collection ----------

def get_brands():
    soup = get(CARS_ROOT)
    brands = []
    for a in soup.select("a[href]"):
        m = re.fullmatch(rf"/{LANG}/transport/cars/([a-z0-9\-]+)/", a["href"])
        if m and m.group(1) not in NOT_BRANDS and m.group(1) not in brands:
            brands.append(m.group(1))
    if not brands:
        raise RuntimeError("No brands found: the site changed its markup or blocked the request")
    return brands


def collect_ad_urls(brand, limit=None):
    """Iterates through brand listing pages as long as new ads appear."""
    seen, urls = set(), []
    page = 1
    while True:
        url = f"{BASE}/{LANG}/transport/cars/{brand}/" if page == 1 \
            else f"{BASE}/{LANG}/transport/cars/{brand}/page{page}.html"
        soup = get(url)
        if soup is None:
            break
        new = 0
        for tr in soup.select('tr[id^="tr_"]'):
            a = tr.select_one('a[href*="/msg/"]')
            if not a:
                continue
            href = a["href"]
            if href not in seen:
                seen.add(href)
                urls.append(BASE + href if href.startswith("/") else href)
                new += 1
        if new == 0:
            break
        if limit and len(urls) >= limit:
            return urls[:limit]
        page += 1
    if not urls:
        print(f"  ! [{brand}] ad list is empty (no ads or the markup changed)",
              file=sys.stderr)
    return urls


# ---------- 2. Ad card parsing ----------

def parse_ad(url):
    soup = get(url)
    if soup is None:
        return None

    # Extract "name: value" pairs from the specifications table
    kv = {}
    for tr in soup.select("tr"):
        tds = tr.find_all("td", recursive=False)
        if len(tds) == 2:
            key = tds[0].get_text(" ", strip=True).rstrip(":").strip()
            val = tds[1].get_text(" ", strip=True)
            if key and key not in kv:
                kv[key] = val

    # Extract brand and model from URL: /msg/en/transport/cars/<brand>/<model>/<id>.html
    m = re.search(r"/cars/([^/]+)/([^/]+)/([^/.]+)\.html", url)
    brand, model, ad_id = (m.group(1), m.group(2), m.group(3)) if m else (None, None, None)

    page_text = soup.get_text(" ", strip=True)
    crumbs = " ".join(h.get_text(" ", strip=True) for h in soup.select("h2"))
    date = re.search(r"Date:\s*(\d{2}\.\d{2}\.\d{4}(?:\s+\d{2}:\d{2})?)", page_text)
    place = re.search(r"Place:\s*(.+?)(?:\s+Company:|\s+Print\s+Date:|\s+Date:|$)", page_text)

    # Equipment: checked items are marked with a kv.gif image before the name
    equipment = []
    for img in soup.find_all("img", src=re.compile(r"kv\.gif")):
        label = img.find_next(string=lambda t: t and t.strip())
        if label:
            equipment.append(label.strip())
    equipment = list(dict.fromkeys(equipment))  # remove duplicates while preserving order
    photos = {a["href"] for a in soup.find_all("a", href=re.compile(r"\.800\.jpg$"))}

    # Values are not processed yet: "14 490 €", "2012 march", "3.0 diesel", etc.
    return {
        "ad_id": ad_id, "url": url, "brand": brand, "model": model,
        "price": kv.get("Price"),
        "year": kv.get("Year of issue"),
        "engine": kv.get("Engine"),
        "transmission": kv.get("Gearbox"),
        "mileage": kv.get("Run, km"),
        "color": kv.get("Color"),
        "body_type": kv.get("Body type"),
        "tech_inspection": kv.get("Checkup"),
        "region": place.group(1) if place else None,
        "posted_at": date.group(1) if date else None,
        "n_photos": len(photos),
        "equipment": "|".join(equipment),
        "is_sell": bool(re.search(r"/\s*Sell\b", crumbs)),
    }


# ---------- 3. Data cleaning (executed in the second thread) ----------

# Abbreviations and special spellings that cannot simply be Title Cased
BRAND_FIX = {
    "bmw": "BMW", "vw": "VW", "mg": "MG", "ds": "DS", "gmc": "GMC", "byd": "BYD",
    "gaz": "GAZ", "uaz": "UAZ", "vaz": "VAZ", "zaz": "ZAZ", "seat": "SEAT",
    "mercedes": "Mercedes-Benz", "mercedes-benz": "Mercedes-Benz",
    "rolls-royce": "Rolls-Royce", "ssangyong": "SsangYong",
}

COLOR_FIX = {"gray": "grey"}  # Add custom color groupings here
FUEL_FIX = {"electro": "electric"}  # Normalize fuel values here

# Equipment flag indicators 0/1: search for substring in lowercase checked item labels
EQUIP_FLAGS = {
    "awd": ["four-wheel drive"],
    "leather": ["leather interior"],
    "sunroof": ["luke", "sunroof"],     # site uses "Luke" instead of "Sunroof", including "Panoramic luke"
    "air_suspension": ["air suspension"],
    "climate": ["climate control"],
    "navigation": ["navigation", "навигация"],  # some site items might remain in Russian
    "rear_camera": ["rear view camera"],
    "adaptive_cruise": ["adaptive cruise"],
    "keyless": ["keyless"],
    "service_book": ["service book"],
    "tow_bar": ["hitch"],
    "alloy_wheels": ["alloy wheels"],
    "xenon": ["xenon"],                 # covers both "Xenon" and "Bi-xenon"
}

CLEAN_FIELDS = [
    "ad_id", "url", "brand", "model", "color", "color_metallic",
    "engine_volume", "fuel", "n_photos", "n_equipment", *EQUIP_FLAGS, "led",
    "year", "month", "tech_inspection", "posted_at",
    # price, mileage and others are left as is, cleaned separately (e.g. in R)
    "price", "mileage", "transmission", "body_type", "region",
]


def clean_brand(slug):
    """'land-rover' -> 'Land Rover', 'bmw' -> 'BMW'."""
    s = (slug or "").strip().lower()
    if not s:
        return None
    return BRAND_FIX.get(s) or s.replace("-", " ").replace("_", " ").title()


def clean_model(slug):
    """'a7' -> 'A7', 'land-cruiser' -> 'Land Cruiser', 'e-tron' -> 'E Tron'."""
    s = (slug or "").strip().lower()
    if not s:
        return None
    tokens = [t for t in re.split(r"[-_\s]+", s) if t]
    out = [t.upper() if (len(t) <= 3 or any(c.isdigit() for c in t)) else t.capitalize()
           for t in tokens]
    return " ".join(out)


def clean_color(raw):
    """'Silver metalic' -> ('silver', True). Note: 'metalic' is misspelled on the site."""
    text = (raw or "").lower().strip()
    if not text:
        return None, False
    metallic = "metal" in text
    words = [w for w in text.split() if not w.startswith("metal")]
    color = " ".join(words) or None
    return COLOR_FIX.get(color, color), metallic


def clean_engine(raw):
    """'3.0 diesel' -> (3.0, 'diesel'); 'Electro' -> (None, 'electric')."""
    text = (raw or "").strip().lower()
    if not text:
        return None, None
    m = re.search(r"(\d+[.,]\d+)", text)
    volume = float(m.group(1).replace(",", ".")) if m else None
    fuel = re.sub(r"[\d.,]+", " ", text)
    fuel = re.sub(r"\s+", " ", fuel).strip()
    return volume, (FUEL_FIX.get(fuel, fuel) or None)


MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def clean_year(raw):
    """'2012 march' -> (2012, 3). Returns (year, None) if month is missing."""
    text = (raw or "").lower()
    m = re.search(r"(19|20)\d{2}", text)
    year = int(m.group(0)) if m else None
    month = next((i for i, name in enumerate(MONTHS, 1) if re.search(rf"\b{name}", text)), None)
    return year, month


def iso_datetime(raw):
    """'14.08.2026 00:06' -> '2026-08-14 00:06'."""
    m = re.fullmatch(r"\s*(\d{2})\.(\d{2})\.(\d{4})(?:\s+(\d{2}:\d{2}))?\s*", raw or "")
    if not m:
        return None
    d, mo, y, t = m.groups()
    return f"{y}-{mo}-{d}" + (f" {t}" if t else "")


def iso_month(raw):
    """'06.2027' -> '2027-06'. Leaves text as is if not a date format."""
    m = re.search(r"(\d{2})\.(\d{4})", raw or "")
    return f"{m.group(2)}-{m.group(1)}" if m else ((raw or "").strip() or None)


def clean_row(raw):
    color, metallic = clean_color(raw.get("color"))
    year, month = clean_year(raw.get("year"))
    volume, fuel = clean_engine(raw.get("engine"))
    labels = [x.strip().lower() for x in (raw.get("equipment") or "").split("|") if x.strip()]
    flags = {name: int(any(n in lab for lab in labels for n in needles))
             for name, needles in EQUIP_FLAGS.items()}
    return {
        "ad_id": raw.get("ad_id"), "url": raw.get("url"),
        "brand": clean_brand(raw.get("brand")),
        "model": clean_model(raw.get("model")),
        "color": color, "color_metallic": metallic,
        "engine_volume": volume, "fuel": fuel,
        "n_photos": raw.get("n_photos"), "n_equipment": len(labels),
        **flags, "led": int("led" in labels),  # "LED" exact match, not "LED brake light"
        "year": year, "month": month,
        "tech_inspection": iso_month(raw.get("tech_inspection")),
        "posted_at": iso_datetime(raw.get("posted_at")),
        "price": raw.get("price"), "mileage": raw.get("mileage"),
        "transmission": (raw.get("transmission") or "").strip().lower() or None,
        "body_type": (raw.get("body_type") or "").strip().lower() or None,
        "region": (raw.get("region") or "").strip() or None,
    }


def clean_worker(q):
    """Thread 2: takes raw rows from the queue, cleans them, and writes to CLEAN_CSV."""
    new_file = not CLEAN_CSV.exists()
    cleaned = 0
    with CLEAN_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CLEAN_FIELDS)
        if new_file:
            w.writeheader()
        while True:
            raw = q.get()
            if raw is None:  # "parser finished" signal
                break
            try:
                w.writerow(clean_row(raw))
                f.flush()
                cleaned += 1
            except Exception as e:  # a single bad row should not crash the thread
                print(f"  ! cleaning {raw.get('url')}: {e}", file=sys.stderr)
    print(f"[cleaner] done, rows processed: {cleaned}", flush=True)


# ---------- 4. Scraping (First Thread) ----------

def read_csv_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def model_of(url):
    """Extracts model from URL: /msg/en/transport/cars/<brand>/<model>/<id>.html"""
    m = re.search(r"/cars/[^/]+/([^/]+)/[^/]+\.html", url)
    return m.group(1) if m else "?"


def pick_urls(urls, done, per_brand, per_model, rng):
    """
    Selects which ads to download. Models are cycled through (one ad per model
    per pass), preventing popular models from overwhelming the sample and ensuring
    broader coverage of different models.
    """
    todo = [u for u in urls if u not in done]
    if not per_brand and not per_model:
        return todo

    have_total = sum(1 for u in urls if u in done)
    have_model = {}
    for u in urls:
        if u in done:
            have_model[model_of(u)] = have_model.get(model_of(u), 0) + 1

    groups = {}
    for u in todo:
        groups.setdefault(model_of(u), []).append(u)
    for g in groups.values():
        rng.shuffle(g)
    models = list(groups)
    rng.shuffle(models)

    need = (per_brand - have_total) if per_brand else len(todo)
    picked = []
    while models and len(picked) < need:
        for m in list(models):
            if len(picked) >= need:
                break
            if not groups[m] or (per_model and have_model.get(m, 0) >= per_model):
                models.remove(m)
                continue
            picked.append(groups[m].pop())
            have_model[m] = have_model.get(m, 0) + 1
    return picked


CHECK_WINDOW = 40      # number of recent rows to check
MAX_BAD_SHARE = 0.30   # if this share lacks price or year, assume something broke


def scrape_worker(args, brands, q, stop):
    """Thread 1: downloads ads, writes raw data to RAW_CSV, and pushes rows to the queue."""
    try:
        cache = json.loads(URLS_CACHE.read_text()) if URLS_CACHE.exists() else {}
        done = {r["url"] for r in read_csv_rows(RAW_CSV)}
        written = len(done)  # raw rows already present in the file
        new_file = not RAW_CSV.exists()
        rng = random.Random(42)
        recent = collections.deque(maxlen=CHECK_WINDOW)  # True = row missing price or year

        brands = list(brands)
        if args.total:
            rng.shuffle(brands)  # otherwise, limit cuts off at the beginning of the alphabet

        with RAW_CSV.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()

            for brand in brands:
                if stop.is_set() or (args.total and written >= args.total):
                    break

                if args.limit:  # test mode: short list, do NOT write to cache
                    urls = collect_ad_urls(brand, args.limit)
                else:
                    if brand not in cache:
                        print(f"[{brand}] collecting the ad list...", flush=True)
                        cache[brand] = collect_ad_urls(brand)
                        URLS_CACHE.write_text(json.dumps(cache))
                    urls = cache[brand]

                todo = pick_urls(urls, done, args.per_brand, args.per_model, rng)
                n_models = len({model_of(u) for u in urls})
                print(f"[{brand}] {len(urls)} in list ({n_models} models), taking {len(todo)}",
                      flush=True)

                for i, url in enumerate(todo, 1):
                    if stop.is_set() or (args.total and written >= args.total):
                        break
                    try:
                        row = parse_ad(url)
                    except Exception as e:  # network/markup error: skip and proceed
                        print(f"  ! {url}: {e}", file=sys.stderr)
                        continue
                    if row and row["is_sell"]:
                        w.writerow(row)
                        f.flush()
                        written += 1
                        q.put(row)  # pass to the second thread

                        # Protection against "silent break": price and year must be present almost always
                        recent.append(not (row.get("price") and row.get("year")))
                        if len(recent) == CHECK_WINDOW and sum(recent) / CHECK_WINDOW > MAX_BAD_SHARE:
                            print("\n!!! STOPPED: a large share of the latest ads have no price "
                                  "or year. ss.com probably changed its markup or is showing a "
                                  "captcha/block page. Everything collected so far is saved; "
                                  "check the last rows of cars_raw.csv.", file=sys.stderr, flush=True)
                            stop.set()
                            break
                    done.add(url)
                    if i % 10 == 0:
                        print(f"  {brand}: {i}/{len(todo)}  (raw rows total: {written})",
                              flush=True)
        print(f"[scraper] done, raw rows: {written}", flush=True)
    finally:
        q.put(None)  # signal the second thread to finish regardless of how we exit


# ---------- 5. Starting both threads ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brands", nargs="*", help="brand slugs from the URL (default: all brands)")
    ap.add_argument("--limit", type=int, help="test mode: only the first N ads per brand (cache is not written)")
    ap.add_argument("--per-brand", type=int,
                    help="at most N ads per brand, balanced across models")
    ap.add_argument("--per-model", type=int,
                    help="at most N ads per model (more even sampling across models)")
    ap.add_argument("--total", type=int, help="stop when cars_raw.csv has N rows")
    args = ap.parse_args()

    brands = args.brands or get_brands()
    print(f"Brands: {len(brands)}")

    q = queue.Queue()
    stop = threading.Event()

    # If the run was interrupted previously: push downloaded raw rows
    # that haven't made it to the clean file yet back into the queue.
    clean_ids = {r["ad_id"] for r in read_csv_rows(CLEAN_CSV)}
    backlog = [r for r in read_csv_rows(RAW_CSV) if r["ad_id"] not in clean_ids]
    for r in backlog:
        q.put(r)
    if backlog:
        print(f"[cleaner] rows waiting to be cleaned: {len(backlog)}")

    t_clean = threading.Thread(target=clean_worker, args=(q,), name="cleaner")
    t_scrape = threading.Thread(target=scrape_worker, args=(args, brands, q, stop), name="scraper")
    t_clean.start()
    t_scrape.start()

    try:
        while t_scrape.is_alive():
            t_scrape.join(0.5)
    except KeyboardInterrupt:
        print("\nStopping: finishing the current ad...", flush=True)
        stop.set()
        t_scrape.join()
    t_clean.join()
    print(f"Done: raw data -> {RAW_CSV}, clean data -> {CLEAN_CSV}")


if __name__ == "__main__":
    main()