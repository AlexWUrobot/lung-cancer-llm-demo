import json
from pathlib import Path

from src.data.fetch import RateLimiter, parse_ct_study, parse_pubmed_xml

FIX = Path(__file__).parent / "fixtures"


def test_parse_pubmed_xml():
    recs = parse_pubmed_xml((FIX / "pubmed_sample.xml").read_text())
    assert len(recs) == 1  # article without abstract is dropped
    r = recs[0]
    assert r["pmid"] == "99999901"
    assert r["title"] == "A fictional trial of drug X in NSCLC."
    assert r["abstract"] == "BACKGROUND: Drug X is fictional. RESULTS: Median PFS was 10 months."
    assert r["year"] == "2024" and r["journal"] == "Fict J Tests"
    assert r["pub_types"] == ["Randomized Controlled Trial"]


def test_parse_ct_study():
    r = parse_ct_study(json.loads((FIX / "ct_sample.json").read_text()))
    assert r["nct_id"] == "NCT99999999"
    assert r["summary"] == "A fictional phase 3 study."
    assert r["interventions"] == ["Drug Y", "Placebo"]
    assert r["phases"] == ["PHASE3"] and r["enrollment"] == 600
    assert r["primary_outcomes"] == ["Progression-free survival"]


def test_rate_limiter_spacing():
    import time

    lim = RateLimiter(20)
    t0 = time.monotonic()
    for _ in range(4):
        lim.wait()
    assert time.monotonic() - t0 >= 3 / 20 - 1e-3


def test_committed_id_lists_look_valid():
    ids = Path(__file__).parents[1] / "data" / "ids"
    pm = (ids / "pmids.txt").read_text().split()
    nct = (ids / "nct_ids.txt").read_text().split()
    assert 400 <= len(pm) <= 500 and all(p.isdigit() for p in pm)
    assert 150 <= len(nct) <= 200 and all(n.startswith("NCT") and len(n) == 11 for n in nct)
    assert len(set(pm)) == len(pm) and len(set(nct)) == len(nct)
