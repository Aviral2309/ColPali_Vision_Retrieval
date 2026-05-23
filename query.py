# query.py

import io
import os
import pathlib
import sys
import torch

from PIL import Image
from google import genai
from google.genai import types
from dotenv import load_dotenv
from pdf2image import convert_from_path

from rag import load_model, load_index

# Load environment variables
load_dotenv()

# Better CPU stability
torch.set_num_threads(4)


def _get_poppler_path() -> str | None:

    local = pathlib.Path("poppler") / "Library" / "bin"

    if local.exists():
        return str(local)

    return None


def pdf_to_images(
    pdf_path: str,
    dpi: int = 72,  # Reduced for lower RAM usage
) -> list[Image.Image]:

    pages = convert_from_path(
        pdf_path,
        dpi=dpi,
        fmt="RGB",
        poppler_path=_get_poppler_path(),
    )

    resized_pages = []

    for page in pages:
        page.thumbnail((1000, 1000))
        resized_pages.append(page)

    return resized_pages


def pil_to_part(
    img: Image.Image,
) -> types.Part:

    buf = io.BytesIO()

    img.save(buf, format="PNG")

    return types.Part.from_bytes(
        data=buf.getvalue(),
        mime_type="image/png",
    )


def retrieve_pages(
    query: str,
    model,
    processor,
    embeddings: list[torch.Tensor],
    metadata: list[dict],
    top_k: int = 3,
) -> list[dict]:

    # Encode query
    inputs = processor.process_queries([query]).to(model.device)

    with torch.no_grad():
        query_emb = model(**inputs)

    # Compute similarity scores
    scores = processor.score_multi_vector(
        query_emb,
        embeddings,
    )

    scores = scores[0].tolist()

    # Rank pages
    ranked = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        {
            **metadata[idx],
            "score": round(score, 4),
        }
        for idx, score in ranked[:top_k]
    ]


def answer_with_gemini(
    query: str,
    page_image: Image.Image,
) -> str:

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    contents = [
        pil_to_part(page_image),
        (
            "Based on this document page, "
            "answer the following question:\n\n"
            f"{query}"
        ),
    ]

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
    )

    return response.text


def run_query(
    query: str,
    pdf_path: str,
    index_dir: str = "index",
) -> None:

    print(f"\nQuery: {query}\n")

    # Load model and index
    model, processor = load_model()

    embeddings, metadata = load_index(index_dir)

    # Retrieve relevant pages
    print("Retrieving relevant pages...")

    results = retrieve_pages(
        query,
        model,
        processor,
        embeddings,
        metadata,
    )

    print(
        f"Top match: "
        f"Page {results[0]['page_number']} "
        f"(score: {results[0]['score']})"
    )

    # Load PDF pages
    pages = pdf_to_images(pdf_path)

    # Get top page image
    top_page_img = pages[results[0]["page_number"] - 1]

    # Generate answer
    print("Generating answer with Gemini...")

    answer = answer_with_gemini(
        query,
        top_page_img,
    )

    print("\n" + "=" * 60)

    print(f"ANSWER (from page " f"{results[0]['page_number']}):")

    print("=" * 60)

    print(answer)

    print("=" * 60 + "\n")


if __name__ == "__main__":

    if len(sys.argv) < 3:

        print("Usage: python query.py " "'your question' path/to/document.pdf")

        sys.exit(1)

    run_query(
        query=sys.argv[1],
        pdf_path=sys.argv[2],
    )
