"""Fetch public oncology literature from PubMed Central Open Access & NCI PDQ."""

import hashlib
import os
import re
import time
from email.utils import parsedate_to_datetime
from typing import Optional

import defusedxml.ElementTree as ET
import httpx
from bs4 import BeautifulSoup
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .models import OncologyDocument, OncologySection

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DEFAULT_PMC_QUERY = "(neoplasms[MeSH Terms] OR oncology[Title/Abstract]) AND open access[filter]"
DEFAULT_NCI_PDQ_RSS = "https://www.cancer.gov/syndication/rss/cancer-news.xml"
SECTION_JOIN = "\n\n"
_USER_AGENT = "biomed-rag-oncology-research-prototype/0.1"


def _elem_text(elem) -> str:
    if elem is None:
        return ""
    return re.sub(r"\s+", " ", "".join(elem.itertext())).strip()


def _assemble_sections(raw_sections: list[tuple[str, str]]) -> tuple[str, list[OncologySection]]:
    """Build flat text and offset-tracked OncologySection list."""
    sections: list[OncologySection] = []
    parts: list[str] = []
    cursor = 0
    for heading, body in raw_sections:
        clean = re.sub(r"\s+", " ", body or "").strip()
        if not clean:
            continue
        start = cursor
        parts.append(clean)
        cursor += len(clean) + len(SECTION_JOIN)
        sections.append(
            OncologySection(
                section_heading=heading.strip() or "Body",
                text=clean,
                char_start=start,
                char_end=start + len(clean),
            )
        )
    return SECTION_JOIN.join(parts), sections


def _extract_pmc_pub_date(article) -> str:
    for pub_date in article.findall(".//front//article-meta//pub-date"):
        year = _elem_text(pub_date.find("year"))
        month = _elem_text(pub_date.find("month"))
        day = _elem_text(pub_date.find("day"))
        if year:
            parts = [year]
            if month.isdigit():
                parts.append(month.zfill(2))
                if day.isdigit():
                    parts.append(day.zfill(2))
            return "-".join(parts)
    return ""


def parse_pmc_jats_xml(xml_text: str) -> list[OncologyDocument]:
    """Parse NCBI efetch JATS XML into normalized OncologyDocument objects."""
    root = ET.fromstring(xml_text)
    docs: list[OncologyDocument] = []
    for article in root.findall(".//article"):
        pmcid = ""
        for aid in article.findall(".//front//article-meta//article-id"):
            if aid.attrib.get("pub-id-type") in ("pmc", "pmcid", "pmcaid"):
                val = _elem_text(aid)
                pmcid = val if val.upper().startswith("PMC") else f"PMC{val}"
                break
        if not pmcid:
            continue

        title = _elem_text(article.find(".//front//article-meta//title-group//article-title"))
        if not title:
            title = f"PubMed Central Article {pmcid}"
        pub_date = _extract_pmc_pub_date(article)
        url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"

        raw_sections: list[tuple[str, str]] = []
        abstract_el = article.find(".//front//article-meta//abstract")
        if abstract_el is not None:
            abs_secs = abstract_el.findall("./sec")
            if abs_secs:
                for sec in abs_secs:
                    h = _elem_text(sec.find("title")) or "Abstract"
                    body = " ".join(_elem_text(p) for p in sec.findall("./p")) or _elem_text(sec)
                    raw_sections.append((f"Abstract - {h}", body))
            else:
                raw_sections.append(("Abstract", _elem_text(abstract_el)))

        body_el = article.find(".//body")
        if body_el is not None:
            top_secs = body_el.findall("./sec")
            if top_secs:
                for sec in top_secs:
                    h = _elem_text(sec.find("title")) or "Section"
                    paragraphs = [_elem_text(p) for p in sec.findall(".//p")]
                    text = " ".join(p for p in paragraphs if p) or _elem_text(sec)
                    raw_sections.append((h, text))
            else:
                raw_sections.append(("Body", _elem_text(body_el)))

        flat_text, sections = _assemble_sections(raw_sections)
        if not flat_text:
            continue
        docs.append(
            OncologyDocument(
                doc_id=pmcid,
                source="pmc_oa",
                title=title,
                url=url,
                pub_date=pub_date,
                sections=sections,
                text=flat_text,
            )
        )
    return docs


def fetch_pmc_oa_papers(
    query: str = DEFAULT_PMC_QUERY,
    max_docs: int = 30,
    api_key: Optional[str] = None,
    session: Optional[httpx.Client] = None,
) -> list[OncologyDocument]:
    """Search and fetch open-access oncology papers from PubMed Central via NCBI E-utilities."""
    sess = session or httpx.Client(timeout=30.0, follow_redirects=True)
    api_key = api_key or os.environ.get("NCBI_API_KEY")
    delay = 0.12 if api_key else 0.35

    search_params = {
        "db": "pmc",
        "term": query,
        "retmax": max_docs,
        "retmode": "json",
        "sort": "relevance",
    }
    if api_key:
        search_params["api_key"] = api_key

    headers = {"User-Agent": _USER_AGENT}
    @retry(
        retry=retry_if_exception_type(httpx.HTTPError),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _get(url: str, params: dict, timeout: float):
        r = sess.get(url, params=params, headers=headers, timeout=timeout)
        r.raise_for_status()
        return r

    sr = _get(f"{EUTILS_BASE}/esearch.fcgi", search_params, 30.0)
    id_list = sr.json().get("esearchresult", {}).get("idlist", [])
    if not id_list:
        return []

    docs: list[OncologyDocument] = []
    batch_size = 5
    for i in range(0, len(id_list), batch_size):
        batch = id_list[i : i + batch_size]
        time.sleep(delay)
        fetch_params = {"db": "pmc", "id": ",".join(batch), "retmode": "xml"}
        if api_key:
            fetch_params["api_key"] = api_key
        try:
            fr = _get(f"{EUTILS_BASE}/efetch.fcgi", fetch_params, 60.0)
            docs.extend(parse_pmc_jats_xml(fr.text))
        except httpx.HTTPError:
            continue
    return docs[:max_docs]


def _normalize_rss_date(raw_date: str) -> str:
    if not raw_date:
        return ""
    try:
        return parsedate_to_datetime(raw_date).date().isoformat()
    except (TypeError, ValueError):
        return raw_date.strip()


def _extract_html_sections(html: str) -> list[tuple[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    main = soup.find("main") or soup.find("article") or soup.body or soup
    raw_sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    buf: list[str] = []

    for tag in main.find_all(["h1", "h2", "h3", "p"]):
        if tag.name in ("h1", "h2", "h3"):
            if buf:
                raw_sections.append((current_heading, " ".join(buf)))
                buf = []
            current_heading = tag.get_text(" ", strip=True) or current_heading
        else:
            txt = tag.get_text(" ", strip=True)
            if txt:
                buf.append(txt)
    if buf:
        raw_sections.append((current_heading, " ".join(buf)))
    return raw_sections


def parse_nci_pdq_rss(
    rss_xml: str,
    max_docs: int = 20,
    fetch_full_html: bool = False,
    session: Optional[httpx.Client] = None,
) -> list[OncologyDocument]:
    """Parse NCI PDQ / Cancer.gov RSS XML into normalized OncologyDocument objects."""
    root = ET.fromstring(rss_xml)
    sess = session or httpx.Client(timeout=20.0, follow_redirects=True)
    docs: list[OncologyDocument] = []

    for item in root.findall(".//channel/item")[:max_docs]:
        title = _elem_text(item.find("title"))
        url = _elem_text(item.find("link"))
        pub_date = _normalize_rss_date(_elem_text(item.find("pubDate")))
        guid = _elem_text(item.find("guid")) or url or title
        short_hash = hashlib.sha1(guid.encode("utf-8")).hexdigest()[:10]
        doc_id = f"NCI-PDQ-{short_hash}"

        raw_sections: list[tuple[str, str]] = []
        if fetch_full_html and url:
            try:
                resp = sess.get(url, headers={"User-Agent": _USER_AGENT}, timeout=20)
                resp.raise_for_status()
                raw_sections = _extract_html_sections(resp.text)
            except httpx.HTTPError:
                raw_sections = []

        if not raw_sections:
            desc_html = _elem_text(item.find("description"))
            if desc_html:
                clean_desc = BeautifulSoup(desc_html, "html.parser").get_text(" ", strip=True)
                raw_sections = [("Summary", clean_desc)]

        flat_text, sections = _assemble_sections(raw_sections)
        if not flat_text or not title:
            continue
        docs.append(
            OncologyDocument(
                doc_id=doc_id,
                source="nci_pdq",
                title=title,
                url=url,
                pub_date=pub_date,
                sections=sections,
                text=flat_text,
            )
        )
    return docs


def fetch_nci_pdq_rss(
    rss_url: str = DEFAULT_NCI_PDQ_RSS,
    max_docs: int = 20,
    fetch_full_html: bool = False,
    session: Optional[httpx.Client] = None,
) -> list[OncologyDocument]:
    """Fetch NCI PDQ / Cancer.gov RSS feed and return normalized OncologyDocuments."""
    sess = session or httpx.Client(timeout=30.0, follow_redirects=True)
    resp = sess.get(rss_url, headers={"User-Agent": _USER_AGENT}, timeout=30)
    resp.raise_for_status()
    return parse_nci_pdq_rss(
        resp.text,
        max_docs=max_docs,
        fetch_full_html=fetch_full_html,
        session=sess,
    )


def fetch_oncology_corpus(
    max_docs: int = 40,
    sources: Optional[list[str]] = None,
    pmc_query: str = DEFAULT_PMC_QUERY,
    nci_pdq_rss: str = DEFAULT_NCI_PDQ_RSS,
    fetch_pdq_html: bool = False,
    session: Optional[httpx.Client] = None,
) -> list[OncologyDocument]:
    """Fetch 30-50 public oncology documents across PMC OA and/or NCI PDQ."""
    sources = sources or ["pmc_oa", "nci_pdq"]
    docs: list[OncologyDocument] = []
    if "nci_pdq" in sources:
        pdq_target = max_docs if sources == ["nci_pdq"] else max(1, max_docs // 3)
        try:
            docs.extend(
                fetch_nci_pdq_rss(
                    rss_url=nci_pdq_rss,
                    max_docs=pdq_target,
                    fetch_full_html=fetch_pdq_html,
                    session=session,
                )
            )
        except httpx.HTTPError:
            if sources == ["nci_pdq"]:
                raise
    if "pmc_oa" in sources:
        remaining = max(1, max_docs - len(docs))
        docs.extend(
            fetch_pmc_oa_papers(
                query=pmc_query,
                max_docs=remaining,
                session=session,
            )
        )
    return docs[:max_docs]
