from .base_loader import BaseLoader
import docx

class DocxLoader(BaseLoader):
    def load(self, file_path: str):
        doc = docx.Document(file_path)
        full_text = []
        for para in doc.paragraphs:
            full_text.append(para.text)
        text = '\n'.join(full_text)
        yield {
            "doc_id": file_path,
            "source_type": "docx",
            "source_path": file_path,
            "title": file_path.split("/")[-1],
            "metadata": {"filename": file_path.split("/")[-1]},
            "text": text
        }