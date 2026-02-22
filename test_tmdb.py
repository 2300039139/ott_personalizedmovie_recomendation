"""
Quick TMDB API health-check (SSL-relaxed for corporate/restricted networks).
"""
import sys
import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

API_KEY = "e15eef78c949f27ba4e50f0215f161ec"
BASE    = "https://api.themoviedb.org/3"

print("=" * 60)
print("  TMDB API Health Check")
print("=" * 60)

def get(url, params):
    """Try HTTPS first, fall back with SSL verify=False."""
    try:
        return requests.get(url, params=params, timeout=15, verify=True)
    except requests.exceptions.SSLError:
        print("    [SSL fallback: verify=False]")
        return requests.get(url, params=params, timeout=15, verify=False)

# -- Test 1: Auth -------------------------------------------------
r1 = get(f"{BASE}/configuration", {"api_key": API_KEY})
tag = "[PASS]" if r1.ok else "[FAIL]"
print(f"\n[1] Auth / Config      {tag}  HTTP {r1.status_code}")
if not r1.ok:
    print("    ERROR:", r1.text[:300])
    raise SystemExit("API key invalid or network error.")

# -- Test 2: Search -----------------------------------------------
r2 = get(f"{BASE}/search/movie", {"api_key": API_KEY, "query": "Inception"})
results = r2.json().get("results", []) if r2.ok else []
tag2 = "[PASS]" if (r2.ok and results) else "[FAIL]"
print(f"[2] Movie Search       {tag2}  HTTP {r2.status_code}  ({len(results)} results)")
if not results:
    raise SystemExit("No search results returned.")

top = results[0]
mid = top["id"]
print(f"    Best match : \"{top['title']}\"  tmdb_id={mid}")

# -- Test 3: Movie details + poster --------------------------------
r3 = get(f"{BASE}/movie/{mid}", {"api_key": API_KEY})
tag3 = "[PASS]" if r3.ok else "[FAIL]"
genres = [g["name"] for g in r3.json().get("genres", [])] if r3.ok else []
poster = r3.json().get("poster_path", "") if r3.ok else ""
print(f"[3] Movie Details      {tag3}  HTTP {r3.status_code}")
print(f"    Genres  : {genres}")
print(f"    Poster  : https://image.tmdb.org/t/p/w500{poster}" if poster else "    Poster  : None")

# -- Test 4: Keywords ----------------------------------------------
r4 = get(f"{BASE}/movie/{mid}/keywords", {"api_key": API_KEY})
kws = [k["name"] for k in r4.json().get("keywords", [])][:6] if r4.ok else []
tag4 = "[PASS]" if r4.ok else "[FAIL]"
print(f"[4] Keywords           {tag4}  HTTP {r4.status_code}")
print(f"    Sample  : {kws}")

# -- Test 5: Certification -----------------------------------------
r5 = get(f"{BASE}/movie/{mid}/release_dates", {"api_key": API_KEY})
cert_map = {}
if r5.ok:
    for country in r5.json().get("results", []):
        iso = country["iso_3166_1"]
        for rel in country.get("release_dates", []):
            c = (rel.get("certification") or "").strip()
            if c and iso not in cert_map:
                cert_map[iso] = c
tag5 = "[PASS]" if r5.ok else "[FAIL]"
print(f"[5] Certifications     {tag5}  HTTP {r5.status_code}")
print(f"    India (IN) : \"{cert_map.get('IN', 'N/A')}\"")
print(f"    US         : \"{cert_map.get('US', 'N/A')}\"")
print(f"    All certs  : {dict(list(cert_map.items())[:8])}")

# -- Summary -------------------------------------------------------
print("\n" + "=" * 60)
all_ok = r1.ok and r2.ok and results and r3.ok and r4.ok and r5.ok
if all_ok:
    print("  ALL TESTS PASSED - API key is valid and working!")
else:
    print("  SOME TESTS FAILED - review results above.")
print("=" * 60)
