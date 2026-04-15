from .base_loader import BaseLoader
import pandas as pd

class CsvLoader(BaseLoader):
    def load(self, file_path: str):
        df = pd.read_csv(file_path)
        for index, row in df.iterrows():
            row_text = ", ".join([f'{col}: {val}' for col, val in row.items()])
            yield {
                "doc_id": f'{file_path}_{index}',
                "source_type": "csv",
                "source_path": file_path,
                "title": file_path.split("/")[-1],
                "metadata": {"filename": file_path.split("/")[-1], "row": index},
                "text": row_text
            }