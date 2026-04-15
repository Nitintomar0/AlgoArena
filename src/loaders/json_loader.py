from .base_loader import BaseLoader
import json

class JsonLoader(BaseLoader):
    def load(self, file_path: str):
        with open(file_path, 'r') as f:
            data = json.load(f)
            text = json.dumps(data)
            yield {
                "doc_id": file_path,
                "source_type": "json",
                "source_path": file_path,
                "title": file_path.split("/")[-1],
                "metadata": {"filename": file_path.split("/")[-1]},
                "text": text
            }