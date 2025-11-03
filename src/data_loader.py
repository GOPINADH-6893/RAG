from pathlib import Path
from typing import List
import logging
import fitz  # PyMuPDF
from langchain.docstore.document import Document
from langchain_community.document_loaders import (
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader,
    JSONLoader
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_pdf_with_pymupdf(pdf_path: str) -> List[Document]:
    """Load PDF using PyMuPDF for clean text extraction."""
    try:
        doc = fitz.open(pdf_path)
        full_text = ""
        for page_num in range(doc.page_count):
            page = doc.load_page(page_num)
            full_text += page.get_text("text")
        doc.close()
        
        if full_text.strip():
            return [Document(
                page_content=full_text.strip(),
                metadata={"source": pdf_path}
            )]
        else:
            logger.warning(f"No text extracted from {pdf_path}")
            return []
    except Exception as e:
        logger.error(f"Error loading PDF {pdf_path}: {e}")
        return []

def load_all_documents(data_dir: str) -> List:
    """
    Load PDFs, DOCX, TXT, CSV, Excel, JSON files into LangChain documents.
    Uses PyMuPDF for PDFs to ensure clean text extraction.
    """
    data_path = Path(data_dir).resolve()
    documents = []

    # Load PDFs with PyMuPDF
    pdf_files = list(data_path.glob("**/*.pdf"))
    for pdf in pdf_files:
        logger.info(f"Loading PDF: {pdf.name}")
        documents.extend(load_pdf_with_pymupdf(str(pdf)))

    # Load DOCX
    docx_files = list(data_path.glob("**/*.docx"))
    for docx in docx_files:
        logger.info(f"Loading DOCX: {docx.name}")
        loader = Docx2txtLoader(str(docx))
        documents.extend(loader.load())

    # Load TXT
    txt_files = list(data_path.glob("**/*.txt"))
    for txt in txt_files:
        logger.info(f"Loading TXT: {txt.name}")
        loader = TextLoader(str(txt))
        documents.extend(loader.load())

    # Load CSV
    csv_files = list(data_path.glob("**/*.csv"))
    for csv in csv_files:
        logger.info(f"Loading CSV: {csv.name}")
        loader = CSVLoader(str(csv))
        documents.extend(loader.load())

    # Load Excel
    xlsx_files = list(data_path.glob("**/*.xlsx"))
    for xlsx in xlsx_files:
        logger.info(f"Loading Excel: {xlsx.name}")
        loader = UnstructuredExcelLoader(str(xlsx))
        documents.extend(loader.load())

    # Load JSON
    json_files = list(data_path.glob("**/*.json"))
    for json_file in json_files:
        logger.info(f"Loading JSON: {json_file.name}")
        loader = JSONLoader(str(json_file), jq_schema=".", text_content=False)
        documents.extend(loader.load())

    logger.info(f"✅ Total documents loaded: {len(documents)}")
    return documents
