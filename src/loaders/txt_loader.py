from .base_loader import BaseLoader

class TxtLoader(BaseLoader):
    def load(self, file_path: str):
        with open(file_path, 'r') as f:
            text = f.read()
            yield {
                "doc_id": file_path,
                "source_type": "txt",
                "source_path": file_path,
                "title": file_path.split("/")[-1],
                "metadata": {"filename": file_path.split("/")[-1]},
                "text": text
            }