from pathlib import Path
from pypdf import PdfReader

def load_document(path: str) -> str:
    file=Path(path)
    if not file.is_file(): raise FileNotFoundError(path)
    suffix=file.suffix.lower()
    if suffix in {'.txt','.md','.markdown'}: return file.read_text(encoding='utf-8')
    if suffix=='.pdf':
        reader=PdfReader(str(file))
        return '\n'.join(page.extract_text() or '' for page in reader.pages)
    raise ValueError(f'Unsupported file type: {suffix}')
