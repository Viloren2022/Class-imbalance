"""Сверка списка источников с Crossref и DataCite по DOI. Только стандартная библиотека.
Запуск: python tools/check_refs.py tools/references.txt  ->  references_check.csv"""
import csv, json, re, sys, time, urllib.parse, urllib.request
from difflib import SequenceMatcher

norm = lambda s: re.sub(r"[^\w]+", " ", re.sub(r"<[^>]+>", "", s or "")).lower().strip()

def get(u):
    q = urllib.request.Request(u, headers={"User-Agent": "refs-check/1.0"}); return json.load(urllib.request.urlopen(q, timeout=30))

def record(doi):
    try:
        m = get("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe=""))["message"]
        y = {str(m[k]["date-parts"][0][0]) for k in ("published", "published-print", "published-online", "issued") if m.get(k) and m[k]["date-parts"][0][0]}
        return dict(title=" ".join(m.get("title") or [""]), authors=[a.get("family", a.get("name", "")) for a in m.get("author", [])], year=y, volume=m.get("volume", ""), issue=m.get("issue", ""), page=m.get("page", "") or m.get("article-number", ""))
    except urllib.error.HTTPError as e:
        if e.code != 404: raise
    m = get("https://api.datacite.org/dois/" + urllib.parse.quote(doi, safe=""))["data"]["attributes"]
    return dict(title=m["titles"][0]["title"], authors=[a.get("familyName") or a["name"] for a in m["creators"]], year={str(m["publicationYear"])}, volume="", issue="", page="")

def compare(ref, r):
    t = norm(ref); n = norm(r["title"]); p = []
    if n not in t and SequenceMatcher(None, n, t).find_longest_match(0, len(n), 0, len(t)).size < 0.7 * len(n): p.append("название")
    miss = [a for a in r["authors"] if a and norm(a) not in t]
    if miss: p.append("авторы: нет " + ", ".join(miss[:4]))
    if not any(re.search(rf"\b{y}\b", ref) for y in r["year"]): p.append("год: " + "/".join(sorted(r["year"])))
    if r["volume"] and not re.search(rf"(Vol\.|Systems|volume)\s*{re.escape(r['volume'])}\b", ref): p.append("том: " + r["volume"])
    if r["issue"] and re.search(r"No\.\s*\d", ref) and not re.search(rf"No\.\s*{re.escape(r['issue'])}\b", ref): p.append("номер: " + r["issue"])
    f = r["page"].split("-")[0]
    if f and not re.search(rf"(P|Art)\.\s*{re.escape(f)}\b", ref): p.append("страницы: " + r["page"])
    return p

def main(path, out="references_check.csv"):
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line: continue
        num, ref = line.split(". ", 1); d = re.search(r"DOI:\s*(10\.\S+?)\.?(?:\s|$)", ref); ax = re.search(r"arXiv:(\d{4}\.\d{5})", ref)
        doi = d[1] if d else (f"10.48550/arXiv.{ax[1]}" if ax else None)
        if not doi: rows.append([num, "", "нет DOI, проверить вручную", "", ref]); continue
        try: r = record(doi); p = compare(ref, r); rows.append([num, doi, "расхождение" if p else "совпадает", "; ".join(p), ref])
        except Exception as e: rows.append([num, doi, "запись не получена", str(e), ref])
        print(*rows[-1][:4], sep=" | "); time.sleep(0.3)
    with open(out, "w", newline="", encoding="utf-8-sig") as f: csv.writer(f, delimiter=";").writerows([["№", "DOI", "Итог", "Что проверить", "Описание"], *rows])
    print("Расхождений:", sum(r[2] != "совпадает" for r in rows), "из", len(rows))

if __name__ == "__main__": main(*sys.argv[1:])
