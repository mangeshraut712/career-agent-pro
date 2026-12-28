"""Resume parser for extracting text from various file formats."""
import io
from collections.abc import Iterator
from codecs import BOM_UTF16_BE, BOM_UTF16_LE, BOM_UTF32_BE, BOM_UTF32_LE
import logging

try:
    import docx
except ImportError:
    docx = None

try:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError
except ImportError:
    PdfReader = None

    class PdfReadError(Exception):
        """Fallback error class when pypdf is not installed."""

from security_utils import MAX_EXTRACTED_CHARS, MAX_PDF_PAGES, ResumeUploadError, validate_resume_filename

logger = logging.getLogger(__name__)


def _unique_docx_cells(row, seen):
    """Yield each logical Word cell once, sharing seen across rows of one table."""
    for cell in row.cells:
        # python-docx 1.1.2 and 1.2.0 wrap vertical spans in distinct cell
        # objects. Only their underlying XML element identifies the same cell.
        element = cell._tc
        if element not in seen:
            seen.add(element)
            yield cell


def _docx_lines(container) -> Iterator[str]:
    """Visit body and cell paragraphs and tables in document order."""
    for block in container.iter_inner_content():
        if isinstance(block, docx.text.paragraph.Paragraph):
            if block.text.strip():
                yield block.text
        elif isinstance(block, docx.table.Table):
            seen = set()
            for row in block.rows:
                values = []
                for cell in _unique_docx_cells(row, seen):
                    value = ("\n".join(_docx_lines(cell)) if cell.tables else cell.text).strip()
                    if value:
                        values.append(value)
                if values:
                    yield " | ".join(values)
        else:
            logger.debug("Skipping unknown DOCX block type: %s", type(block).__name__)


class ResumeParser:
    """Parser for extracting text from resume files."""
    
    @staticmethod
    def extract_text_from_pdf(file_bytes: bytes) -> str:
        """Extract text from PDF file."""
        if PdfReader is None:
            raise ResumeUploadError("PDF parsing requires pypdf to be installed")
        text = ""
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            page_count = len(reader.pages)
            if page_count == 0:
                logger.warning("PDF file has no pages")
                return text
            if page_count > MAX_PDF_PAGES:
                raise ResumeUploadError(f"Resume PDF exceeds the {MAX_PDF_PAGES} page limit.")
            
            for page_num, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                except Exception as e:
                    logger.warning(f"Error extracting text from page {page_num + 1}: {str(e)}")
                    continue
            
            if not text.strip():
                logger.warning("No text extracted from PDF")
        except ResumeUploadError:
            raise
        except PdfReadError:
            logger.exception("PDF read error")
            raise ResumeUploadError("Could not read file. Supported formats: PDF, DOCX, TXT.")
        except Exception:
            logger.exception("PDF extraction error")
            raise ResumeUploadError("Could not read file. Supported formats: PDF, DOCX, TXT.")
        
        return text.strip()

    @staticmethod
    def extract_text_from_docx(file_bytes: bytes) -> str:
        """Extract text from DOCX file."""
        if docx is None:
            raise ResumeUploadError("DOCX parsing requires python-docx to be installed")
        try:
            doc = docx.Document(io.BytesIO(file_bytes))
            text = "\n".join(_docx_lines(doc))
            if not text.strip():
                logger.warning("No text extracted from DOCX")
        except ResumeUploadError:
            raise
        except Exception:
            logger.exception("DOCX extraction error")
            raise ResumeUploadError("Could not read file. Supported formats: PDF, DOCX, TXT.")
        
        return text.strip()

    @classmethod
    def extract_text(cls, file_bytes: bytes, filename: str) -> str:
        """Extract text from file based on extension."""
        if not filename:
            raise ValueError("Filename is required")
        
        try:
            extension = validate_resume_filename(filename)
            if extension == ".pdf":
                text = cls.extract_text_from_pdf(file_bytes)
            elif extension == ".docx":
                text = cls.extract_text_from_docx(file_bytes)
            elif file_bytes.startswith((BOM_UTF32_LE, BOM_UTF32_BE)):
                # The little-endian UTF-32 marker starts with the UTF-16 marker.
                text = file_bytes.decode("utf-32")
            elif file_bytes.startswith((BOM_UTF16_LE, BOM_UTF16_BE)):
                text = file_bytes.decode("utf-16")
            else:
                try:
                    text = file_bytes.decode("utf-8-sig")
                except UnicodeDecodeError:
                    # Latin-1 would turn Windows smart quotes and bullets into controls.
                    try:
                        text = file_bytes.decode("cp1252")
                    except UnicodeDecodeError:
                        text = file_bytes.decode("latin-1")
        except ResumeUploadError:
            raise
        except ValueError:
            raise ResumeUploadError("Could not read file. Supported formats: PDF, DOCX, TXT.")
        except Exception:
            logger.exception("Unexpected error extracting text")
            raise ResumeUploadError("Could not read file. Supported formats: PDF, DOCX, TXT.")

        if len(text) > MAX_EXTRACTED_CHARS:
            return text[:MAX_EXTRACTED_CHARS]
        return text

