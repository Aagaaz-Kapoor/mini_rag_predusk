import os
from flask import Flask, request, render_template, jsonify
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Simple in-memory vector DB (for demo)
index = faiss.IndexFlatL2(384)
documents = []

def chunk_text(text, chunk_size=800, overlap=80):
    chunks, n = [], len(text)
    for i in range(0, n, chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    text = request.form.get('text', '')
    chunks = chunk_text(text)
    embeddings = model.encode(chunks)
    index.add(np.array(embeddings))
    for chunk in chunks:
        documents.append({"chunk": chunk})
    return jsonify({"status": "uploaded", "chunks": len(chunks)})

@app.route('/query', methods=['POST'])
def query():
    question = request.form.get('question', '')
    query_emb = model.encode([question])
    D, I = index.search(np.array(query_emb), 5)
    results = []
    for idx in I[0]:  # Note: I[0] since search returns 2D array
        if idx < len(documents):
            results.append(documents[idx]['chunk'])
    answer = " ".join(results) if results else "No answer found."
    citations = [{"chunk": doc['chunk'], "idx": idx} for idx, doc in enumerate(documents)]
    return jsonify({"answer": answer, "citations": citations[:5]})

if __name__ == '__main__':
    app.run(debug=True)