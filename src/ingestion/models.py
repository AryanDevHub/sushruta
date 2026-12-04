"""Pydantic data models for oncology documents and metadata-preserving chunks."""

from pydantic import BaseModel, Field


class OncologySection(BaseModel):
    """A section of an oncology document with character offsets into flat text."""

    section_heading: str = ""
    text: str
    char_start: int = 0
    char_end: int = 0


class OncologyDocument(BaseModel):
    """Normalized oncology document from PMC Open Access or NCI PDQ."""

    doc_id: str
    source: str  # "pmc_oa" | "nci_pdq"
    title: str
    url: str
    pub_date: str = ""
    sections: list[OncologySection] = Field(default_factory=list)
    text: str = ""

    def to_biomed_doc(self) -> dict:
        """Convert to dict format compatible with biomed_rag.chunking and retrieval."""
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "pubid": self.doc_id,
            "title": self.title,
            "source_title": self.title,
            "url": self.url,
            "pub_date": self.pub_date,
            "publication_date": self.pub_date,
            "text": self.text,
            "sections": [
                {
                    "label": s.section_heading,
                    "section_heading": s.section_heading,
                    "text": s.text,
                    "char_start": s.char_start,
                    "char_end": s.char_end,
                }
                for s in self.sections
            ],
        }


class ChunkMetadata(BaseModel):
    """Required provenance metadata preserved on every oncology chunk."""

    source_title: str
    url: str
    publication_date: str
    section_heading: str


class OncologyChunk(BaseModel):
    """A chunk with both biomed_rag-compatible fields and oncology provenance metadata."""

    chunk_id: str
    doc_id: str
    source: str
    title: str
    url: str
    pub_date: str
    section_heading: str
    chunk_text: str
    text: str
    char_start: int
    char_end: int
    labels: list[str] = Field(default_factory=list)
    metadata: ChunkMetadata
