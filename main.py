import os
import sys
import glob
from dotenv import load_dotenv
from pypdf import PdfReader
import numpy as np

from google import genai
from google.genai import types

from sentence_transformers import SentenceTransformer

load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    print("Error: GEMINI_API_KEY is missing from your environment or .env file.")
    sys.exit(1)

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

DOCS_DIR = "documents"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
LLM_MODEL = "gemini-2.5-flash"

embedding_client = SentenceTransformer("all-MiniLM-L6-v2")


def load_documents_from_folder(folder_path: str) -> str:
    """Reads all .txt and .pdf files from the specified folder and extracts text."""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Created '{folder_path}' directory. Please drop your .txt or .pdf files there and restart.")
        sys.exit(0)

    combined_text = ""
    file_patterns = [os.path.join(folder_path, "*.txt"), os.path.join(folder_path, "*.pdf")]
    files = []
    for pattern in file_patterns:
        files.extend(glob.glob(pattern))

    if not files:
        print(f"No documents found in '{folder_path}' folder. Please add at least one .txt or .pdf file.")
        sys.exit(0)

    print(f"Processing {len(files)} file(s) found in '{folder_path}'...")

    for file_path in files:
        if file_path.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                combined_text += f.read() + "\n"
        elif file_path.endswith(".pdf"):
            try:
                reader = PdfReader(file_path)
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        combined_text += text + "\n"
            except Exception as e:
                print(f"Warning: Could not parse PDF file {file_path}. Error: {e}")

    return combined_text


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Splits text into smaller overlapping chunks so they fit nicely into embedding limits."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def get_embedding(text: str) -> list[float]:
    """Generates a vector embedding locally without using Google API, bypassing all 404 errors."""
    embedding = embedding_client.encode(text)
    return embedding.tolist()


def cosine_similarity(v1, v2) -> float:
    """Calculates the cosine similarity between two vector lists."""
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return dot_product / (norm_v1 * norm_v2)


def main():
    raw_text = load_documents_from_folder(DOCS_DIR)
    if not raw_text.strip():
        print("Error: No text could be extracted from your documents.")
        return

    chunks = chunk_text(raw_text, CHUNK_SIZE, CHUNK_OVERLAP)

    vector_db = []
    for chunk in chunks:
        if chunk.strip():
            embedding = get_embedding(chunk)
            vector_db.append({"text": chunk, "embedding": embedding})

    # 4. Interactive Chat Loop
    while True:
        query = input("\nAsk something about your docs (or type 'exit' to quit): ").strip()
        if not query:
            continue
        if query.lower() == 'exit':
            break

        print("Searching knowledge base...")
        query_embedding = get_embedding(query)

        results = []
        for item in vector_db:
            similarity = cosine_similarity(query_embedding, item["embedding"])
            results.append((similarity, item["text"]))

        results.sort(key=lambda x: x[0], reverse=True)
        top_k = results[:3]

        context = "\n---\n".join([text for _, text in top_k])

        # 5. Augment Prompt and Generate Response strictly based on context
        system_instruction = (
            "You are a helpful local knowledge assistant. Answer the user's question "
            "STRICTLY using only the provided context. If the answer cannot be found "
            "in the context, politely state that you do not know based on the documents provided."
        )

        prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

        print("Generating answer with Gemini...")
        try:
            # Use the new modern configuration architecture from google-genai
            response = client.models.generate_content(
                model=LLM_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,  # Low temperature keeps answers factual to the context
                )
            )
            print("\n[AI Answer]:")
            print(response.text)
        except Exception as e:
            print(f"\nAn error occurred while calling Gemini: {e}")


if __name__ == "__main__":
    main()
