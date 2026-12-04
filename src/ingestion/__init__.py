"""Phase 1: Public oncology literature ingestion (PMC Open Access & NCI PDQ)."""

from .chunker import chunk_oncology_corpus, chunk_oncology_doc
from .models import ChunkMetadata, OncologyChunk, OncologyDocument, OncologySection
from .oncology_fetcher import (
    DEFAULT_NCI_PDQ_RSS,
    DEFAULT_PMC_QUERY,
    fetch_nci_pdq_rss,
    fetch_oncology_corpus,
    fetch_pmc_oa_papers,
    parse_nci_pdq_rss,
    parse_pmc_jats_xml,
)

__all__ = [
    "ChunkMetadata",
    "DEFAULT_NCI_PDQ_RSS",
    "DEFAULT_PMC_QUERY",
    "OncologyChunk",
    "OncologyDocument",
    "OncologySection",
    "chunk_oncology_corpus",
    "chunk_oncology_doc",
    "fetch_nci_pdq_rss",
    "fetch_oncology_corpus",
    "fetch_pmc_oa_papers",
    "parse_nci_pdq_rss",
    "parse_pmc_jats_xml",
]
