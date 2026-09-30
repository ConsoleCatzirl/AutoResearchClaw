"""PubMed / PubMed Central client via NCBI E-utilities.

Uses stdlib ``urllib`` + ``xml.etree.ElementTree`` — zero extra
dependencies.

PubMed indexes ~36M citations in biomedical and life sciences
(including cognitive neuroscience). PubMed Central (``db=pmc``) is the
subset with full open-access text (~10M records). This client
defaults to ``db=pubmed`` because it has broader coverage and
returns abstracts; pass ``db="pmc"`` for the open-access subset.

Public API
----------
- ``search_pubmed(query, limit, year_min, db)`` → ``list[Paper]``

Rate limits:
  - Without API key: 3 req/sec/IP
  - With NCBI API key: 10 req/sec/IP
The ``tool`` and ``email`` query parameters identify the client
to NCBI per their E-utilities usage guidelines.
"""

from __future__ import annotations

import logging
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from xml.etree.ElementTree import Element

from researchclaw.literature.models import Author, Paper

logger = logging.getLogger(__name__)

_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
_TOOL_NAME = "ResearchClaw"
_POLITE_EMAIL = "researchclaw@users.noreply.github.com"
_MAX_PER_REQUEST = 100
_MAX_RETRIES = 3
_MAX_WAIT_SEC = 60
_TIMEOUT_SEC = 30
_RATE_LIMIT_SEC = 0.34  # 3 req/sec ceiling without API key (per NCBI policy)

_last_request_time: float = 0.0
_rate_lock = threading.Lock()


def search_pubmed(
    query: str,
    *,
    limit: int = 20,
    year_min: int = 0,
    db: str = "pubmed",
    email: str = _POLITE_EMAIL,
    api_key: str = "",
) -> list[Paper]:
    """Search PubMed (or PubMed Central) for citations matching *query*.

    Parameters
    ----------
    query:
        Free-text search query. PubMed accepts boolean operators
        (``term1 AND term2``) and field tags (``term[ti]``) but plain
        text is fine — esearch handles the keyword expansion.
    limit:
        Maximum number of results (capped at 100 per request).
    year_min:
        If >0, restrict to citations published in this year or later.
    db:
        ``"pubmed"`` (default; ~36M citations with abstracts) or
        ``"pmc"`` (~10M open-access full-text articles).
    email:
        Polite-pool contact email per NCBI E-utilities policy.
    api_key:
        Optional NCBI API key for the higher 10 req/sec tier.

    Returns
    -------
    list[Paper]
        Parsed citations. Empty list on network failure or no hits.
    """
    if db not in ("pubmed", "pmc"):
        logger.warning("pubmed_client: unsupported db %r, defaulting to pubmed", db)
        db = "pubmed"

    limit = min(limit, _MAX_PER_REQUEST)

    # Step 1: esearch returns a list of UIDs matching the query.
    uids = _esearch(query, limit=limit, year_min=year_min, db=db,
                    email=email, api_key=api_key)
    if not uids:
        return []

    # Step 2: efetch returns metadata + abstracts for those UIDs.
    return _efetch(uids, db=db, email=email, api_key=api_key)


# ------------------------------------------------------------------
# E-utilities calls
# ------------------------------------------------------------------


def _esearch(
    query: str,
    *,
    limit: int,
    year_min: int,
    db: str,
    email: str,
    api_key: str,
) -> list[str]:
    """Return UIDs matching *query* (date-filtered via mindate/datetype)."""
    params: dict[str, str] = {
        "db": db,
        "term": query,
        "retmax": str(limit),
        "retmode": "json",
        "tool": _TOOL_NAME,
        "email": email,
    }
    if year_min > 0:
        params["mindate"] = str(year_min)
        params["maxdate"] = "3000"
        params["datetype"] = "pdat"
    if api_key:
        params["api_key"] = api_key

    body = _request_with_retry(_ESEARCH_URL, params)
    if body is None:
        return []
    try:
        import json
        data = json.loads(body)
    except (ValueError, TypeError):
        return []
    result = data.get("esearchresult") if isinstance(data, dict) else {}
    if not isinstance(result, dict):
        return []
    uids = result.get("idlist") or []
    if not isinstance(uids, list):
        return []
    return [str(u) for u in uids if str(u).strip()]


def _efetch(
    uids: list[str],
    *,
    db: str,
    email: str,
    api_key: str,
) -> list[Paper]:
    """Fetch citation metadata + abstracts for *uids* and parse to Paper."""
    if not uids:
        return []
    params: dict[str, str] = {
        "db": db,
        "id": ",".join(uids),
        "retmode": "xml",
        "rettype": "abstract",
        "tool": _TOOL_NAME,
        "email": email,
    }
    if api_key:
        params["api_key"] = api_key

    body = _request_with_retry(_EFETCH_URL, params)
    if body is None:
        return []
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        logger.warning("PubMed efetch XML parse failed: %s", exc)
        return []

    parser = _parse_pmc_article if db == "pmc" else _parse_pubmed_article
    papers: list[Paper] = []
    # Both db types use a list-of-articles wrapper; structure differs.
    article_xpath = ".//PubmedArticle" if db == "pubmed" else ".//article"
    for article_el in root.findall(article_xpath):
        try:
            paper = parser(article_el)
            if paper is not None:
                papers.append(paper)
        except Exception:  # noqa: BLE001
            logger.debug("PubMed article parse failed", exc_info=True)
    return papers


# ------------------------------------------------------------------
# HTTP helpers
# ------------------------------------------------------------------


def _request_with_retry(url: str, params: dict[str, str]) -> str | None:
    """POST-style GET (params in querystring) with retries. Returns body text."""
    global _last_request_time  # noqa: PLW0603

    with _rate_lock:
        now = time.monotonic()
        elapsed = now - _last_request_time
        if elapsed < _RATE_LIMIT_SEC:
            time.sleep(_RATE_LIMIT_SEC - elapsed)
        _last_request_time = time.monotonic()

    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    for attempt in range(_MAX_RETRIES):
        try:
            req = urllib.request.Request(
                full_url,
                headers={
                    "Accept": "application/xml, application/json",
                    "User-Agent": f"{_TOOL_NAME}/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=_TIMEOUT_SEC) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                wait = min(2 ** (attempt + 1), _MAX_WAIT_SEC)
                jitter = random.uniform(0, wait * 0.2)
                logger.warning(
                    "[rate-limit] NCBI 429. Waiting %.1fs (attempt %d/%d)...",
                    wait + jitter, attempt + 1, _MAX_RETRIES,
                )
                time.sleep(wait + jitter)
                continue
            if exc.code in (500, 502, 503, 504):
                wait = min(2 ** attempt, _MAX_WAIT_SEC)
                jitter = random.uniform(0, wait * 0.2)
                logger.warning(
                    "NCBI HTTP %d. Retry %d/%d in %.0fs...",
                    exc.code, attempt + 1, _MAX_RETRIES, wait + jitter,
                )
                time.sleep(wait + jitter)
                continue
            logger.warning("NCBI HTTP %d for %s", exc.code, full_url)
            return None
        except (urllib.error.URLError, OSError) as exc:
            wait = min(2 ** attempt, _MAX_WAIT_SEC)
            jitter = random.uniform(0, wait * 0.2)
            logger.warning(
                "NCBI request failed (%s). Retry %d/%d in %ds...",
                exc, attempt + 1, _MAX_RETRIES, wait,
            )
            time.sleep(wait + jitter)
    logger.error("NCBI request exhausted retries for: %s", full_url)
    return None


# ------------------------------------------------------------------
# PubMed XML → Paper
# ------------------------------------------------------------------


_WHITESPACE_RE = re.compile(r"\s+")


def _text(el: Element | None, default: str = "") -> str:
    if el is None:
        return default
    # itertext() concatenates all descendant text (e.g. <abstract><sec>X</sec></abstract>)
    return _WHITESPACE_RE.sub(" ", "".join(el.itertext())).strip() or default


def _parse_pubmed_article(art: Element) -> Paper | None:
    """Convert a <PubmedArticle> element to a Paper."""
    citation = art.find(".//MedlineCitation")
    if citation is None:
        return None
    article = citation.find("Article")
    if article is None:
        return None

    pmid = _text(citation.find("PMID"))
    title = _text(article.find("ArticleTitle"))

    # Authors
    authors: list[Author] = []
    for a in article.findall(".//AuthorList/Author"):
        last = _text(a.find("LastName"))
        fore = _text(a.find("ForeName")) or _text(a.find("Initials"))
        name = f"{fore} {last}".strip() or _text(a.find("CollectiveName"))
        if not name:
            continue
        affil_el = a.find(".//AffiliationInfo/Affiliation")
        authors.append(Author(name=name, affiliation=_text(affil_el)))

    # Year — PubDate.Year > MedlineDate (parse first 4 digits)
    year = 0
    pub_year_el = article.find(".//Journal/JournalIssue/PubDate/Year")
    if pub_year_el is not None:
        try:
            year = int(_text(pub_year_el))
        except ValueError:
            year = 0
    if not year:
        medline_date_el = article.find(".//Journal/JournalIssue/PubDate/MedlineDate")
        if medline_date_el is not None:
            m = re.search(r"(\d{4})", _text(medline_date_el))
            if m:
                year = int(m.group(1))

    # Abstract — may have multiple <AbstractText Label="..."> sections.
    abstract_parts: list[str] = []
    for at in article.findall(".//Abstract/AbstractText"):
        label = at.get("Label")
        text = _text(at)
        if not text:
            continue
        abstract_parts.append(f"{label}: {text}" if label else text)
    abstract = " ".join(abstract_parts).strip()

    # Venue — full journal name preferred, fall back to ISO abbreviation.
    venue = (
        _text(article.find(".//Journal/Title"))
        or _text(article.find(".//Journal/ISOAbbreviation"))
        or _text(article.find(".//MedlineJournalInfo/MedlineTA"))
    )

    # DOI from ArticleIdList.
    doi = ""
    for aid in art.findall(".//ArticleIdList/ArticleId"):
        if (aid.get("IdType") or "").lower() == "doi":
            doi = _text(aid)
            break

    # PubMed itself doesn't report cited-by counts.
    citation_count = 0

    # MeSH headings as categories (broad biomedical subject terms).
    mesh_terms: list[str] = []
    for mh in citation.findall(".//MeshHeadingList/MeshHeading/DescriptorName"):
        t = _text(mh)
        if t:
            mesh_terms.append(t)
    categories = tuple(mesh_terms)

    url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else (
        f"https://doi.org/{doi}" if doi else ""
    )
    paper_id = f"pubmed-{pmid}" if pmid else f"pubmed-{title[:30]}"

    return Paper(
        paper_id=paper_id,
        title=title,
        authors=tuple(authors),
        year=year,
        abstract=abstract,
        venue=venue,
        citation_count=citation_count,
        doi=doi,
        url=url,
        source="pubmed",
        categories=categories,
    )


def _parse_pmc_article(art: Element) -> Paper | None:
    """Convert a PMC <article> element (JATS NLM) to a Paper.

    PMC efetch returns articles in NLM JATS format. The structure is
    different from PubMed: front/article-meta carries identifiers,
    title, abstract; back/contrib-group carries authors.
    """
    front = art.find("front")
    if front is None:
        return None
    meta = front.find("article-meta")
    if meta is None:
        return None

    # Identifiers
    pmcid = ""
    pmid = ""
    doi = ""
    for aid in meta.findall("article-id"):
        kind = (aid.get("pub-id-type") or "").lower()
        if kind == "pmcid":
            pmcid = _text(aid)
        elif kind == "pmid":
            pmid = _text(aid)
        elif kind == "doi":
            doi = _text(aid)

    title = _text(meta.find("title-group/article-title"))

    # Authors
    authors: list[Author] = []
    for contrib in meta.findall(".//contrib-group/contrib"):
        if (contrib.get("contrib-type") or "author") != "author":
            continue
        sur = _text(contrib.find("name/surname"))
        given = _text(contrib.find("name/given-names"))
        name = f"{given} {sur}".strip() or _text(contrib.find("collab"))
        if not name:
            continue
        # Affiliation by xref → aff lookup is non-trivial in JATS; take the
        # first <aff> in the article-meta as a best-effort default.
        affiliation = _text(meta.find(".//aff/institution"))
        authors.append(Author(name=name, affiliation=affiliation))

    # Year
    year = 0
    for pubdate in meta.findall("pub-date"):
        y = _text(pubdate.find("year"))
        if y:
            try:
                year = int(y)
                break
            except ValueError:
                continue

    # Abstract — may contain nested <sec><p>… elements.
    abstract = _text(meta.find("abstract"))

    # Venue
    venue = (
        _text(art.find(".//journal-meta/journal-title-group/journal-title"))
        or _text(art.find(".//journal-meta/journal-title"))
    )

    url = (
        f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/" if pmcid else
        f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else
        f"https://doi.org/{doi}" if doi else ""
    )
    paper_id = f"pmc-{pmcid}" if pmcid else f"pmc-{title[:30]}"

    # Subject groups (broad classifications attached to PMC articles).
    categories: tuple[str, ...] = tuple(
        _text(s).strip()
        for s in meta.findall(".//article-categories/subj-group/subject")
        if _text(s).strip()
    )

    return Paper(
        paper_id=paper_id,
        title=title,
        authors=tuple(authors),
        year=year,
        abstract=abstract,
        venue=venue,
        citation_count=0,
        doi=doi,
        url=url,
        source="pmc",
        categories=categories,
    )


