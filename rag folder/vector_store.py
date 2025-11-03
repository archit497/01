import os
import numpy as np
from pymongo import MongoClient
from dotenv import load_dotenv
from embeddings import get_embedding

load_dotenv()

client = MongoClient(os.getenv("MONGO_DB_URI"))
db = client[os.getenv("DB_NAME")]
collection = db["documents"]

def insert_document(text, metadata=None):
    embedding = get_embedding(text).tolist()
    doc = {"text": text, "embedding": embedding, "metadata": metadata or {}}
    collection.insert_one(doc)
    return {"status": "inserted"}

def search_similar(query, top_k=3):
    query_vec = get_embedding(query)
    docs = list(collection.find())
    scored = []
    for doc in docs:
        doc_vec = np.array(doc["embedding"])
        score = np.dot(query_vec, doc_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(doc_vec))
        scored.append((doc, float(score)))
    scored = sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]
    return [{"text": d["text"], "score": s} for d, s in scored]