"""Download helpers for PubMed (NCBI E-utilities) and ClinicalTrials.gov (API v2).

Rate limits respected:
  * NCBI E-utilities: <=3 requests/s without an API key, <=10/s with NCBI_API_KEY set.
    https://www.ncbi.nlm.nih.gov/books/NBK25497/
  * ClinicalTrials.gov API v2: we pause ~1.2 s between pages (well under the documented
    ~50 requests/minute guidance). https://clinicaltrials.gov/data-api/api

Only ID lists are committed to the repo; abstracts/records are stored under data/raw/ (git-ignored).
"""

from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
CTGOV = "https://clinicaltrials.gov/api/v2/studies"
TOOL = "lung-cancer-llm-demo"
HEADERS = {"User-Agent": f"{TOOL}/0.1 (education demo)"}


class RateLimiter:
    def __init__(self, per_second: float):
        self.min_interval = 1.0 / per_second
        self._last = 0.0

    def wait(self) -> None:
        dt = time.monotonic() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.monotonic()


def _ncbi_params(extra: dict) -> dict:
    p = {"tool": TOOL, **extra}
    if os.environ.get("NCBI_API_KEY"):
        p["api_key"] = os.environ["NCBI_API_KEY"]
    if os.environ.get("NCBI_EMAIL"):  # optional, supplied by the user; never hard-coded
        p["email"] = os.environ["NCBI_EMAIL"]
    return p


def ncbi_limiter() -> RateLimiter:
    return RateLimiter(9.0 if os.environ.get("NCBI_API_KEY") else 2.5)


def _get(url: str, params: dict, limiter: RateLimiter, retries: int = 4) -> requests.Response:
    for attempt in range(retries):
        limiter.wait()
        r = requests.get(url, params=params, headers=HEADERS, timeout=60)
        if r.status_code == 200:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2**attempt)
            continue
        r.raise_for_status()
    r.raise_for_status()
    return r


# ---------------------------------------------------------------------------- PubMed
def pubmed_search(query: str, retmax: int, limiter: RateLimiter) -> list[str]:
    r = _get(f"{EUTILS}/esearch.fcgi",
             _ncbi_params({"db": "pubmed", "term": query, "retmax": retmax, "retmode": "json", "sort": "relevance"}),
             limiter)
    return r.json()["esearchresult"]["idlist"]


def parse_pubmed_xml(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    out = []
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID")
        title = "".join(art.find(".//ArticleTitle").itertext()).strip() if art.find(".//ArticleTitle") is not None else ""
        parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = ab.get("Label")
            text = " ".join("".join(ab.itertext()).split())
            parts.append(f"{label}: {text}" if label else text)
        year = art.findtext(".//JournalIssue/PubDate/Year") or (art.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4]
        journal = art.findtext(".//Journal/ISOAbbreviation") or art.findtext(".//Journal/Title") or ""
        pubtypes = [p.text for p in art.findall(".//PublicationTypeList/PublicationType") if p.text]
        if pmid and parts:
            out.append({"pmid": pmid, "title": title, "abstract": " ".join(parts), "year": year,
                        "journal": journal, "pub_types": pubtypes})
    return out


def pubmed_fetch(pmids: list[str], limiter: RateLimiter, batch: int = 200) -> list[dict]:
    out = []
    for i in range(0, len(pmids), batch):
        chunk = pmids[i : i + batch]
        r = _get(f"{EUTILS}/efetch.fcgi",
                 _ncbi_params({"db": "pubmed", "id": ",".join(chunk), "retmode": "xml"}), limiter)
        out.extend(parse_pubmed_xml(r.text))
    return out


# ---------------------------------------------------------------------------- ClinicalTrials.gov
CT_FIELDS = ",".join([
    "NCTId", "BriefTitle", "OfficialTitle", "BriefSummary", "Condition", "InterventionName", "Phase",
    "OverallStatus", "StartDate", "EnrollmentCount", "PrimaryOutcomeMeasure", "EligibilityCriteria",
])


def parse_ct_study(study: dict) -> dict:
    ps = study.get("protocolSection", {})
    ident = ps.get("identificationModule", {})
    desc = ps.get("descriptionModule", {})
    cond = ps.get("conditionsModule", {})
    arms = ps.get("armsInterventionsModule", {})
    design = ps.get("designModule", {})
    status = ps.get("statusModule", {})
    outcomes = ps.get("outcomesModule", {})
    elig = ps.get("eligibilityModule", {})
    return {
        "nct_id": ident.get("nctId"),
        "title": ident.get("briefTitle") or ident.get("officialTitle") or "",
        "summary": " ".join((desc.get("briefSummary") or "").split()),
        "conditions": cond.get("conditions", []),
        "interventions": [i.get("name") for i in arms.get("interventions", []) if i.get("name")],
        "phases": design.get("phases", []),
        "status": status.get("overallStatus"),
        "start_date": (status.get("startDateStruct") or {}).get("date"),
        "enrollment": (design.get("enrollmentInfo") or {}).get("count"),
        "primary_outcomes": [o.get("measure") for o in outcomes.get("primaryOutcomes", []) if o.get("measure")],
        "eligibility": " ".join((elig.get("eligibilityCriteria") or "").split())[:2000],
    }


def ct_search(condition: str, max_records: int, limiter: RateLimiter, extra: dict | None = None) -> list[dict]:
    out: list[dict] = []
    token = None
    while len(out) < max_records:
        params = {"query.cond": condition, "pageSize": min(100, max_records - len(out)), "format": "json",
                  "fields": CT_FIELDS, **(extra or {})}
        if token:
            params["pageToken"] = token
        data = _get(CTGOV, params, limiter).json()
        out.extend(parse_ct_study(s) for s in data.get("studies", []))
        token = data.get("nextPageToken")
        if not token:
            break
    return out[:max_records]


def ct_fetch_ids(nct_ids: Iterable[str], limiter: RateLimiter, batch: int = 50) -> list[dict]:
    ids = list(nct_ids)
    out = []
    for i in range(0, len(ids), batch):
        chunk = ids[i : i + batch]
        params = {"filter.ids": ",".join(chunk), "pageSize": len(chunk), "format": "json", "fields": CT_FIELDS}
        out.extend(parse_ct_study(s) for s in _get(CTGOV, params, limiter).json().get("studies", []))
    return out
