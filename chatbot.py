from pypdf import PdfReader
from pptx import Presentation
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("api_key")


def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return text


def load_ppt(path):
    prs = Presentation(path)
    text = ""
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text += shape.text + "\n"
    return text


def chunk_language_text(text):
    paragraphs = [
        p.strip()
        for p in text.split("\n")
        if len(p.strip()) > 40
    ]
    return paragraphs

from openai import OpenAI
import faiss
import numpy as np

client = OpenAI(
    api_key = api_key
)


def embed(texts: list[str]):
    res = client.embeddings.create(
        model = "text-embedding-3-large",
        input = texts
    )
    return [d.embedding for d in res.data]



def build_vector_store(chunks):
    texts = [c["text"] for c in chunks]
    vectors = embed(texts)

    for i, vec in enumerate(vectors):
        chunks[i]["embedding"] = vec

    dim = len(vectors[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(vectors).astype("float32"))

    return chunks, index


def ingest_file(path):
    if path.endswith(".pdf"):
        text = load_pdf(path)
    elif path.endswith(".pptx"):
        text = load_ppt(path)
    else:
        raise ValueError("File type not supported")

    paragraphs = chunk_language_text(text)

    chunks = [
        {
            "text": p,
            "metadata": {
                "file": path
            }
        }
        for p in paragraphs
    ]

    chunks, index = build_vector_store(chunks)
    return chunks, index



def retrieve(question, chunks, index, k = 3):
    q_vector = embed([question])[0]
    q_vector = np.array([q_vector]).astype("float32")

    _, idx = index.search(q_vector, k)
    return [chunks[i] for i in idx[0]]


def french_study_rag(question, contexts):
    context_text = "\n\n".join(
        c["text"] for c in contexts
    )

    prompt = f"""
    Bạn là trợ lý học tiếng Pháp.
    
    QUY TẮC:
    - Chỉ sử dụng nội dung được cung cấp. Nếu không có thông tin, nói rõ là không có.
    - Mỗi ý giải thích PHẢI từ nguyên văn câu trích từ nội dung học. Nếu không trích được, không được trả lời.
    - Giải thích rõ ràng, dễ hiểu
    - Nếu là ngữ pháp: giải thích, ví dụ và bài tập áp dụng
    
    
    NỘI DUNG HỌC:
    {context_text}
    
    CÂU HỎI:
    {question}
"""

    res = client.chat.completions.create(
        model = "gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return res.choices[0].message.content


chunks, index = ingest_file("future_simple.pdf")
question = "Giải thích thì passé simple trong tiếng pháp"
contexts = retrieve(question, chunks, index)

answer = french_study_rag(question, contexts)
print(answer)