#!/usr/bin/env python3
"""Build refs.bib from Crossref/DataCite metadata (every DOI resolved at build time) + a few manual entries.
Writes refs.bib and refs_report.md (DOI, resolved title, year, journal)."""
import json, re, ssl, urllib.request, certifi, time
from pathlib import Path
ctx = ssl.create_default_context(cafile=certifi.where())
D = Path(__file__).parent
DOIS = {
 "vangelder2024": "10.1093/eurheartj/ehae176", "hindricks2021": "10.1093/eurheartj/ehaa612",
 "healey2012": "10.1056/NEJMoa1105575", "kirchhof2023": "10.1056/NEJMoa2303062", "healey2024": "10.1056/NEJMoa2310234",
 "svennberg2021": "10.1016/s0140-6736(21)01637-8", "steinhubl2018": "10.1001/jama.2018.8102",
 "perez2019": "10.1056/NEJMoa1901183", "lubitz2022": "10.1161/CIRCULATIONAHA.122.060291",
 "purerfellner2014": "10.1016/j.hrthm.2014.06.006", "sarkar2008": "10.1109/tbme.2007.903707",
 "chen2018burden": "10.1161/CIR.0000000000000568", "drew2014": "10.1371/journal.pone.0110274", "sendelbach2013": "10.4037/nci.0b013e3182a903f9",
 "hannun2019": "10.1038/s41591-018-0268-3", "attia2019": "10.1016/S0140-6736(19)31721-0", "li2025ecgfounder": "10.1056/AIoa2401033",
 "mckeen2025": "10.1093/jamiaopen/ooaf122", "ko2026": "10.1016/j.landig.2026.101092", "lunelli2026": "10.1038/s41746-026-03196-y",
 "ongly2024": "10.1038/s41746-024-01118-4", "ribeiro2020": "10.1038/s41467-020-15432-4", "lin2024": "10.1038/s41591-024-02961-4",
 "benmoshe2024": "10.1109/jbhi.2024.3404877", "saeb2017": "10.1093/gigascience/gix019", "kapoor2023": "10.1016/j.patter.2023.100804",
 "roberts2021": "10.1038/s42256-021-00307-0", "zech2018": "10.1371/journal.pmed.1002683", "wong2021": "10.1001/jamainternmed.2021.2626",
 "vancalster2019": "10.1186/s12916-019-1466-7", "bates2021": "10.1145/3478535",
 "angelopoulos2025ltt": "10.1214/24-AOAS1998", "romano2020": "10.1162/99608f92.03f00592", "dunn2023": "10.1080/01621459.2022.2060112",
 "kladny2026": "10.1016/j.artmed.2026.103462", "abbasi2026": "10.1016/j.hrthm.2026.10.064", "rockafellar2000": "10.21314/JOR.2000.038",
 "gilon2023": "10.1038/s41597-023-02621-1", "iridiadata": "10.5281/zenodo.8405941", "petrutiu2007": "10.1093/europace/eum096",
 "ltafdbdata": "10.13026/C2QG6Q", "afdbdata": "10.13026/C2MW2D", "tsutsui2025": "10.1038/s41597-025-04777-4",
 "shdbdata": "10.13026/n6yq-fq90", "cpscdata": "10.13026/ksya-qw89", "icentiadata": "10.13026/kk0v-r952",
 "goldberger2000": "10.1161/01.CIR.101.23.e215", "petrenas2015": "10.1016/j.compbiomed.2015.01.019",
 "collins2024": "10.1136/bmj.q902",
 "hu2023": "10.3390/jpm13050820", "rahman2025": "10.1016/j.jelectrocard.2025.153876", "krasteva2025": "10.3390/diagnostics15070865",
 "wang2025afdetr": "10.3390/bioengineering12101104", "rahman2026": "10.1016/j.bspc.2025.109032", "karimizadeh2026": "10.1016/j.hroo.2026.02.025",
 "li2026": "10.1038/s41598-026-64715-1",
 "wiens2019": "10.1038/s41591-019-0548-6", "finlayson2021": "10.1056/NEJMc2104626", "subbaswamy2020": "10.1093/biostatistics/kxz041",
 "vasey2022": "10.1038/s41591-022-01772-9", "angelopoulos2023": "10.1561/2200000101", "kelly2019": "10.1186/s12916-019-1426-2", "strodthoff2021": "10.1109/jbhi.2020.3022989",
}
MANUAL = {
 "vovk2005": "@book{vovk2005,\n author = {Vovk, Vladimir and Gammerman, Alexander and Shafer, Glenn},\n title = {Algorithmic Learning in a Random World},\n publisher = {Springer},\n address = {New York},\n year = {2005},\n doi = {10.1007/b106715}\n}",
 "angelopoulos2024crc": "@inproceedings{angelopoulos2024crc,\n author = {Angelopoulos, Anastasios N. and Bates, Stephen and Fisch, Adam and Lei, Lihua and Schuster, Tal},\n title = {Conformal risk control},\n booktitle = {Proceedings of the Twelfth International Conference on Learning Representations (ICLR)},\n year = {2024},\n url = {https://openreview.net/forum?id=33XGfHLtZg}\n}",
 "moody1983": "@inproceedings{moody1983,\n author = {Moody, George B. and Mark, Roger G.},\n title = {A new method for detecting atrial fibrillation using {R-R} intervals},\n booktitle = {Computers in Cardiology},\n volume = {10},\n pages = {227--230},\n year = {1983}\n}",
 "fda2025pccp": "@misc{fda2025pccp,\n author = {{U.S. Food and Drug Administration}},\n title = {Marketing submission recommendations for a predetermined change control plan for artificial intelligence-enabled device software functions: guidance for industry and {Food and Drug Administration} staff},\n howpublished = {Final guidance, issued 4 December 2024, revised 18 August 2025},\n year = {2025},\n url = {https://www.fda.gov/media/166704/download}\n}",
 "apple2020": "@misc{apple2020,\n author = {{Apple Inc.}},\n title = {Using {Apple Watch} for arrhythmia detection},\n howpublished = {White paper},\n year = {2020},\n month = dec,\n url = {https://www.apple.com/healthcare/docs/site/Apple_Watch_Arrhythmia_Detection.pdf}\n}",
}
PROTECT = ["Holter", "Japanese", "China", "Chinese", "Apple", "Watch", "Fitbit", "PhysioNet", "PhysioBank", "PhysioToolkit", "ECG", "AF", "COVID-19",
           "Markov", "Bayesian", "European", "ESC", "EACTS", "STROKESTOP", "IRIDIA-AF", "SHDB-AF", "Icentia11k", "AI", "CT", "R-R", "RR"]


def get(doi):
    for api in ("crossref", "datacite"):
        try:
            if api == "crossref":
                r = urllib.request.urlopen(urllib.request.Request("https://api.crossref.org/works/" + doi, headers={"User-Agent": "refcheck/1.0"}), context=ctx, timeout=40)
                return api, json.load(r)["message"]
            r = urllib.request.urlopen(urllib.request.Request("https://api.datacite.org/dois/" + doi, headers={"User-Agent": "refcheck/1.0"}), context=ctx, timeout=40)
            return api, json.load(r)["data"]["attributes"]
        except Exception:
            continue
    return None, None


def protect(t):
    t = re.sub(r"<[^>]+>", "", t).replace("&amp;", "\\&").replace("&", "\\&")
    out = []
    for w in t.split(" "):
        core = re.sub(r"^[\W_]+|[\W_]+$", "", w)
        if core and (core in PROTECT or re.search(r"[A-Z].*[A-Z]|\d[A-Z]|[a-z][A-Z]", core)):
            w = w.replace(core, "{" + core + "}")
        out.append(w)
    return " ".join(out)


def bib(key, doi):
    api, m = get(doi)
    if m is None:
        raise SystemExit(f"UNRESOLVED {key} {doi}")
    if api == "crossref":
        au = m.get("author", [])
        names = " and ".join(f"{a.get('family','')}, {a.get('given','')}".strip(", ") if a.get("family") else "{" + a.get("name", "") + "}" for a in au) or "{Anonymous}"
        title = (m.get("title") or [""])[0]; yr = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
        jour = (m.get("container-title") or [""])[0]; typ = m.get("type")
        f = dict(author=names, title=protect(title), year=yr, doi=doi)
        if typ == "book":
            f["publisher"] = m.get("publisher"); kind = "book"
        else:
            kind = "article"; f.update(journal=jour, volume=m.get("volume"), number=m.get("issue"),
                                        pages=(m.get("page") or m.get("article-number") or "").replace("-", "--"))
    else:
        names = " and ".join(c.get("name") if "," in c.get("name", "") else "{" + c.get("name", "") + "}" for c in m["creators"])
        title = m["titles"][0]["title"]; yr = m.get("publicationYear")
        f = dict(author=names, title=protect(title) + (f" (version {m['version']})" if m.get("version") else ""), year=yr,
                 publisher=m.get("publisher"), doi=doi, howpublished=m.get("publisher")); kind = "misc"
    body = ",\n".join(f" {k} = {{{v}}}" for k, v in f.items() if v)
    return f"@{kind}{{{key},\n{body}\n}}", f"| {key} | {doi} | {title[:90]} | {yr} | {f.get('journal') or f.get('publisher') or ''} |"


if __name__ == "__main__":
    entries, rep = [], ["| key | DOI | resolved title | year | venue |", "|---|---|---|---|---|"]
    for k, d in DOIS.items():
        e, r = bib(k, d); entries.append(e); rep.append(r); time.sleep(0.15)
    entries += list(MANUAL.values()); rep += [f"| {k} | (no DOI; manual) | | | |" for k in MANUAL]
    (D / "refs.bib").write_text(("\n\n".join(entries) + "\n").replace("®", ""))
    (D / "refs_report.md").write_text("\n".join(rep) + "\n")
    print(len(entries), "entries")
