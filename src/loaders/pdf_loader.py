from .base_loader import BaseLoader
import pypdf

class PdfLoader(BaseLoader):
    def load(self, file_path: str):
        with open(file_path, 'rb') as f:
            reader = pypdf.PdfReader(f)
            text = ""
            for page_num, page in enumerate(reader.pages):
                text += page.extract_text()
                yield {
                    "doc_id": file_path,
                    "source_type": "pdf",
                    "source_path": file_path,
                    "title": file_path.split("/")[-1],
                    "metadata": {"filename": file_path.split("/")[-1], "page": page_num + 1},
                    "text": page.extract_text()
                }