"""Phase 1 tests: oncology corpus ingestion, XML/RSS parsing, and metadata-preserving chunking."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ingestion import (
    chunk_oncology_corpus,
    parse_nci_pdq_rss,
    parse_pmc_jats_xml,
)

SAMPLE_PMC_XML = """<?xml version="1.0" encoding="UTF-8"?>
<pmc-articleset>
  <article>
    <front>
      <article-meta>
        <article-id pub-id-type="pmc">10987654</article-id>
        <title-group>
          <article-title>Adjuvant Osimertinib in Resected EGFR-Mutated Non-Small Cell Lung Cancer</article-title>
        </title-group>
        <pub-date pub-type="epub">
          <year>2024</year><month>6</month><day>15</day>
        </pub-date>
        <abstract>
          <sec>
            <title>Background</title>
            <p>EGFR tyrosine kinase inhibitors improve disease-free survival in resected NSCLC.</p>
          </sec>
        </abstract>
      </article-meta>
    </front>
    <body>
      <sec>
        <title>Results</title>
        <p>Osimertinib significantly reduced the risk of disease recurrence or death compared with placebo.</p>
      </sec>
    </body>
  </article>
</pmc-articleset>
"""

SAMPLE_NCI_PDQ_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>NCI Cancer News</title>
    <item>
      <title>Breast Cancer Treatment (PDQ) - Health Professional Version</title>
      <link>https://www.cancer.gov/types/breast/hp/breast-treatment-pdq</link>
      <guid>https://www.cancer.gov/types/breast/hp/breast-treatment-pdq</guid>
      <pubDate>Tue, 10 Sep 2024 12:00:00 GMT</pubDate>
      <description>&lt;p&gt;Endocrine therapy and HER2-targeted agents are standard systemic options.&lt;/p&gt;</description>
    </item>
  </channel>
</rss>
"""


def test_parse_pmc_jats_xml_preserves_fields_and_offsets():
    docs = parse_pmc_jats_xml(SAMPLE_PMC_XML)
    assert len(docs) == 1
    doc = docs[0]
    assert doc.doc_id == "PMC10987654"
    assert doc.url == "https://pmc.ncbi.nlm.nih.gov/articles/PMC10987654/"
    assert doc.pub_date == "2024-06-15"
    assert "Osimertinib" in doc.title
    assert len(doc.sections) == 2
    for sec in doc.sections:
        assert doc.text[sec.char_start : sec.char_end] == sec.text


def test_parse_nci_pdq_rss_preserves_metadata():
    docs = parse_nci_pdq_rss(SAMPLE_NCI_PDQ_RSS, max_docs=5, fetch_full_html=False)
    assert len(docs) == 1
    doc = docs[0]
    assert doc.doc_id.startswith("NCI-PDQ-")
    assert doc.source == "nci_pdq"
    assert doc.pub_date == "2024-09-10"
    assert doc.url == "https://www.cancer.gov/types/breast/hp/breast-treatment-pdq"
    assert "Endocrine therapy" in doc.text


def test_chunk_oncology_corpus_preserves_metadata_and_offsets():
    docs = parse_pmc_jats_xml(SAMPLE_PMC_XML) + parse_nci_pdq_rss(SAMPLE_NCI_PDQ_RSS)
    chunks = chunk_oncology_corpus(docs, max_tokens=12, overlap=3)
    assert len(chunks) >= 2
    by_doc = {d.doc_id: d for d in docs}
    for c in chunks:
        doc = by_doc[c["doc_id"]]
        assert c["chunk_text"] == c["text"]
        assert doc.text[c["char_start"] : c["char_end"]] == c["chunk_text"]
        meta = c["metadata"]
        assert meta["source_title"] == doc.title
        assert meta["url"] == doc.url
        assert meta["publication_date"] == doc.pub_date
        assert meta["section_heading"]
