from langchain.text_splitter import RecursiveCharacterTextSplitter
import uuid

def chunk_document(document, chunk_size=800, chunk_overlap=100):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    chunks = text_splitter.split_text(document['text'])
    chunk_objects = []
    for i, chunk_text in enumerate(chunks):
        chunk_objects.append({
            "chunk_id": str(uuid.uuid4()),
            "doc_id": document['doc_id'],
            "text": chunk_text,
            "start_char": document['text'].find(chunk_text),
            "end_char": document['text'].find(chunk_text) + len(chunk_text),
            "page": document['metadata'].get('page'),
            "row_index": document['metadata'].get('row'),
            "source_path": document['source_path']
        })
    return chunk_objects