from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os

class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index_file = "index.faiss"
        self.docs_file = "docs.txt"
        self.docs = []

        if os.path.exists(self.docs_file):
            with open(self.docs_file, "r") as f:
                data = f.read().strip()
                if data:
                    self.docs = data.split("|||")

        if os.path.exists(self.index_file):
            try:
                self.index = faiss.read_index(self.index_file)
            except Exception:
                # fallback to empty index
                self.index = faiss.IndexFlatL2(384)
        else:
            self.index = faiss.IndexFlatL2(384)

    def add_document(self, text):
        self.docs.append(text)
        emb = self.model.encode([text])
        self.index.add(np.array(emb, dtype='float32'))
        self._save()

    def search(self, query, k=3):
        if len(self.docs) == 0:
            return []
        q_emb = np.array(self.model.encode([query]), dtype='float32')
        distances, indices = self.index.search(q_emb, min(k, len(self.docs)))
        results = []
        for i in indices[0]:
            if i < len(self.docs):
                results.append(self.docs[i])
        return results

    def _save(self):
        faiss.write_index(self.index, self.index_file)
        with open(self.docs_file, "w") as f:
            f.write("|||".join(self.docs))
