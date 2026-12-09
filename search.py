import faiss
import numpy as np
import json
from sentence_transformers import SentenceTransformer

# Load dữ liệu QA và FAISS index
with open('qa_data.json', 'r', encoding='utf-8') as f:
    qa_data = json.load(f)
    questions = qa_data['questions']
    answers = qa_data['answers']
    contexts = qa_data['contexts']

# Load FAISS index và mô hình
index = faiss.read_index('faiss_index.index')
model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2', device='cpu')

# Hàm tìm kiếm các câu hỏi và câu trả lời liên quan trong FAISS
def search_documents(query, k=5):
    query_embedding = model.encode([query], batch_size=8)
    distances, indices = index.search(query_embedding, k)
    
    results = []
    for idx in indices[0]:
        results.append({
            'question': questions[idx],
            'answer': answers[idx],
            'context': contexts[idx]
        })
    
    return results

from gemini_api import generate


def call_gemini_api(question, api_key):
    return generate(question, api_key=api_key)

# Tích hợp tìm kiếm và sinh câu trả lời với Gemini API
def generate_response_with_rag(query, api_key):
    query_embedding = model.encode(query)
    distances, indices = index.search(np.array([query_embedding]), k=3)

    relevant_questions = [questions[idx] for idx in indices[0]]
    relevant_answers = [answers[idx] for idx in indices[0]]
    relevant_contexts = [contexts[idx] for idx in indices[0]]

    combined_context = "\n\n".join(
        [f"Câu hỏi: {q}\nCâu trả lời: {a}\nNgữ cảnh: {c}" for q, a, c in zip(relevant_questions, relevant_answers, relevant_contexts)]
    )

    # combined_question = f"Với thông tin sau đây:\n{combined_context}\nhãy trả lời câu hỏi: {query}"
    combined_question = f"Với các thông tin sau đây:\n{combined_context}\nHãy trả lời câu hỏi sau đây mà không nhắc lại thông tin ngữ cảnh, có thể suy luận để trả lời\nCâu hỏi: {query}"

    return call_gemini_api(combined_question, api_key)
