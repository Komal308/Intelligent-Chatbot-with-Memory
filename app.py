import json, os
import faiss
import numpy as np
from utils import embed_text, generate_answer

# Load memory
memory = []
if os.path.exists("memory.json"):
    with open("memory.json", "r") as f:
        memory = json.load(f)

# Load docs
docs = []
dim = 768
index = faiss.IndexFlatL2(dim)

if os.path.exists("docs.json"):
    with open("docs.json", "r") as f:
        docs = json.load(f)
    if docs:
        vectors = np.array([d["vector"] for d in docs]).astype("float32")
        index.add(vectors)

def add_document(text):
    vec = embed_text(text)
    docs.append({"text": text, "vector": vec.tolist()})
    index.add(np.array([vec], dtype="float32"))
    with open("docs.json", "w") as f:
        json.dump(docs, f)

print("Chatbot Ready (RAG + Memory)")

while True:
    user = input("You: ")
    if user == "exit":
        break
    if user.startswith("add:"):
        add_document(user[4:])
        print("Document added.")
        continue

    qvec = embed_text(user).astype("float32")
    context = ""
    if len(docs) > 0:
        D, I = index.search(np.array([qvec]), 1)
        context = docs[I[0][0]]["text"]

    memory.append({"user": user})
    with open("memory.json", "w") as f:
        json.dump(memory, f)

    print("Bot:", generate_answer(user, context))
