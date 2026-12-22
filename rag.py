"""
TicketPilot - Retrieval-Augmented Generation Engine

Week 3 capabilities:
- Loads fictional policy documents from policy_docs/
- Splits documents into overlapping word-based chunks
- Generates Gemini retrieval embeddings
- Caches document embeddings using SHA-256 chunk hashes
- Reuses cached vectors when chunk content is unchanged
- Ranks policy chunks with cosine similarity
- Rejects matches below a calibrated relevance threshold
- Returns source filenames and chunk IDs for citations

The policies are fictional examples for the TicketPilot learning project.
They are not real SkillMe or real-company policies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
POLICY_DIR = PROJECT_DIR / "policy_docs"
CACHE_FILE = PROJECT_DIR / "policy_embeddings.json"

load_dotenv(PROJECT_DIR / ".env")
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

EMBEDDING_MODEL = "gemini-embedding-001"
OUTPUT_DIMENSIONALITY = 768

CHUNK_SIZE_WORDS = 300
CHUNK_OVERLAP_WORDS = 50

# Calibrated against the observed TicketPilot checks:
# - Supported refund-deadline query: best match 0.7262
# - Unsupported price-matching query: best match 0.5733
#
# This is a project-specific starting threshold, not a universal
# confidence score. Validate it against additional policy queries.
MIN_SIMILARITY = 0.60

# Keep the existing schema version so the already-created
# policy_embeddings.json cache remains reusable.
CACHE_SCHEMA_VERSION = 1

# Small batches reduce request size and are sufficient for this project.
MAX_EMBEDDING_BATCH_SIZE = 32

# Explicit topic routing is used only for clear domain signals.
# It changes ranking order, never the MIN_SIMILARITY eligibility threshold.
SHIPPING_POLICY_SOURCE = "shipping_policy.txt"
RETURNS_POLICY_SOURCE = "returns_policy.txt"
BILLING_POLICY_SOURCE = "billing_policy.txt"
REFUND_POLICY_SOURCE = "refund_policy.txt"

# ============================================================
# 2. GEMINI CLIENT
# ============================================================

def create_embedding_client() -> genai.Client:
    """Create a Gemini client using the existing local .env key."""

    if not API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY was not found. Check the local .env file."
        )

    return genai.Client(api_key=API_KEY)

def close_client_if_owned(
    client: genai.Client | None,
    owned_client: bool,
) -> None:
    """Close a client only when this module created it."""

    if not owned_client or client is None:
        return

    close_method = getattr(client, "close", None)
    if callable(close_method):
        close_method()

# ============================================================
# 3. TEXT CHUNKING
# ============================================================

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """
    Split text into word-based chunks with overlap.

    Example:
    With chunk_size=300 and overlap=50, each new chunk starts
    250 words after the previous chunk's start.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise ValueError("Chunk size must be an integer.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if not isinstance(overlap, int) or isinstance(overlap, bool):
        raise ValueError("Overlap must be an integer.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])

        if chunk:
            chunks.append(chunk)

        if end == len(words):
            break

    return chunks

# ============================================================
# 4. SHA-256 CHUNK HASHING
# ============================================================

def get_chunk_hash(text: str) -> str:
    """Return a stable SHA-256 hash of normalized chunk text."""

    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

# ============================================================
# 5. EMBEDDING CACHE MANAGEMENT
# ============================================================

def empty_cache() -> dict[str, Any]:
    """Return a new cache with the current model configuration."""

    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "embedding_model": EMBEDDING_MODEL,
        "output_dimensionality": OUTPUT_DIMENSIONALITY,
        "chunks": {},
    }

def is_valid_vector(vector: Any) -> bool:
    """Check that a cached embedding has the expected valid values."""

    if not isinstance(vector, list):
        return False

    if len(vector) != OUTPUT_DIMENSIONALITY:
        return False

    try:
        return all(
            math.isfinite(float(value))
            for value in vector
        )
    except (TypeError, ValueError):
        return False

def load_embedding_cache() -> dict[str, Any]:
    """Load and validate the JSON cache without silently losing data."""

    if not CACHE_FILE.exists():
        return empty_cache()

    try:
        with CACHE_FILE.open("r", encoding="utf-8") as file:
            cache = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "The embedding cache could not be read. "
            "Back up and inspect policy_embeddings.json before rebuilding it."
        ) from error

    if not isinstance(cache, dict):
        raise ValueError("Embedding cache must be a JSON object.")

    compatible = (
        cache.get("schema_version") == CACHE_SCHEMA_VERSION
        and cache.get("embedding_model") == EMBEDDING_MODEL
        and cache.get("output_dimensionality") == OUTPUT_DIMENSIONALITY
        and isinstance(cache.get("chunks"), dict)
    )

    if not compatible:
        print(
            "[CACHE] Cache configuration is incompatible. "
            "A fresh cache will be generated during indexing."
        )
        return empty_cache()

    for chunk_hash, item in cache["chunks"].items():
        if not isinstance(chunk_hash, str) or not isinstance(item, dict):
            raise ValueError("Embedding cache contains an invalid chunk entry.")

        if not is_valid_vector(item.get("embedding")):
            raise ValueError(
                "Embedding cache contains an invalid vector for "
                f"chunk hash {chunk_hash[:12]}."
            )

    return cache

def save_embedding_cache(cache: dict[str, Any]) -> None:
    """Save the cache atomically to reduce the risk of partial writes."""

    temporary_file = CACHE_FILE.with_suffix(".tmp")

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(
            cache,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temporary_file.replace(CACHE_FILE)

# ============================================================
# 6. GEMINI EMBEDDING GENERATION
# ============================================================

def generate_embeddings(
    client: genai.Client,
    texts: list[str],
    task_type: str,
) -> list[list[float]]:
    """Generate validated embeddings for one batch of text inputs."""

    if not texts:
        return []

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=OUTPUT_DIMENSIONALITY,
        ),
    )

    embeddings = getattr(response, "embeddings", None)

    if embeddings is None or len(embeddings) != len(texts):
        raise RuntimeError(
            "Gemini returned an unexpected number of embeddings."
        )

    vectors: list[list[float]] = []

    for index, embedding in enumerate(embeddings):
        values = getattr(embedding, "values", None)

        if values is None:
            raise RuntimeError(
                f"Gemini returned no vector values for embedding {index}."
            )

        vector = [float(value) for value in values]

        if not is_valid_vector(vector):
            raise RuntimeError(
                f"Embedding {index} must contain exactly "
                f"{OUTPUT_DIMENSIONALITY} finite numeric values."
            )

        vectors.append(vector)

    return vectors

# ============================================================
# 7. LOAD AND CHUNK POLICY DOCUMENTS
# ============================================================

def load_policy_chunks() -> tuple[int, dict[str, dict[str, str]]]:
    """
    Load every .txt document and produce a mapping keyed by SHA-256.

    The mapping stores current source metadata. If identical chunk
    text appears in more than one document, one cached vector is
    reused and the source metadata is retained as a list.
    """

    if not POLICY_DIR.exists():
        raise FileNotFoundError(
            f"Policy directory not found: {POLICY_DIR}"
        )

    policy_files = sorted(POLICY_DIR.glob("*.txt"))
    if not policy_files:
        raise ValueError(
            f"No .txt policy documents were found in {POLICY_DIR}."
        )

    document_count = 0
    current_chunks: dict[str, dict[str, Any]] = {}

    for policy_file in policy_files:
        content = policy_file.read_text(encoding="utf-8").strip()

        if not content:
            print("[SKIPPED] Empty policy:", policy_file.name)
            continue

        document_count += 1
        chunks = chunk_text(content)

        for index, chunk in enumerate(chunks, start=1):
            chunk_hash = get_chunk_hash(chunk)
            chunk_id = f"{policy_file.name}#chunk-{index:03d}"

            if chunk_hash not in current_chunks:
                current_chunks[chunk_hash] = {
                    "text": chunk,
                    "sources": [],
                }

            current_chunks[chunk_hash]["sources"].append({
                "source": policy_file.name,
                "chunk_id": chunk_id,
            })

    if not current_chunks:
        raise ValueError("No usable policy chunks were generated.")

    return document_count, current_chunks

# ============================================================
# 8. INDEX POLICY DOCUMENTS AND REUSE CACHE
# ============================================================

def index_policy_documents(
    client: genai.Client | None = None,
) -> dict[str, Any]:
    """
    Generate embeddings only for missing or invalid chunk hashes.

    Existing vectors are reused when their chunk text hash,
    model name, and output dimensions remain compatible.
    """

    document_count, current_chunks = load_policy_chunks()
    cache = load_embedding_cache()
    old_chunks = cache["chunks"]

    new_cache_chunks: dict[str, dict[str, Any]] = {}
    missing: list[tuple[str, dict[str, Any]]] = []

    for chunk_hash, current_item in current_chunks.items():
        old_item = old_chunks.get(chunk_hash)

        if (
            isinstance(old_item, dict)
            and is_valid_vector(old_item.get("embedding"))
        ):
            # Reuse the vector, but refresh source metadata in case
            # a document was renamed or a chunk position changed.
            new_cache_chunks[chunk_hash] = {
                "text": current_item["text"],
                "sources": current_item["sources"],
                "embedding": old_item["embedding"],
            }
        else:
            missing.append((chunk_hash, current_item))

    reused_count = len(new_cache_chunks)

    print("\nPOLICY INDEXING")
    print("=" * 60)
    print("Policy documents:", document_count)
    print("Current policy chunks:", len(current_chunks))
    print("Cached chunks reused:", reused_count)
    print("New embeddings required:", len(missing))

    owned_client = client is None

    if missing and client is None:
        client = create_embedding_client()

    try:
        for start in range(0, len(missing), MAX_EMBEDDING_BATCH_SIZE):
            batch = missing[start:start + MAX_EMBEDDING_BATCH_SIZE]
            batch_texts = [item["text"] for _, item in batch]

            batch_number = start // MAX_EMBEDDING_BATCH_SIZE + 1
            print(f"\n[EMBEDDING] Processing batch {batch_number}")

            vectors = generate_embeddings(
                client,
                batch_texts,
                task_type="RETRIEVAL_DOCUMENT",
            )

            for (chunk_hash, item), vector in zip(batch, vectors):
                new_cache_chunks[chunk_hash] = {
                    "text": item["text"],
                    "sources": item["sources"],
                    "embedding": vector,
                }

                for source_info in item["sources"]:
                    print(
                        "[INDEXED]",
                        source_info["source"],
                        source_info["chunk_id"],
                    )

        # A successful index contains only chunks present in the
        # current source documents. Deleted chunks are removed.
        cache["chunks"] = new_cache_chunks
        save_embedding_cache(cache)

    finally:
        close_client_if_owned(client, owned_client)

    summary = {
        "documents_indexed": document_count,
        "total_chunks": len(current_chunks),
        "new_embeddings": len(missing),
        "reused_embeddings": reused_count,
        "cache_file": CACHE_FILE.name,
        "embedding_model": EMBEDDING_MODEL,
        "dimensions": OUTPUT_DIMENSIONALITY,
    }

    print("\nINDEXING COMPLETED")
    print("=" * 60)
    print(json.dumps(summary, indent=2))

    return summary

# ============================================================
# 9. COSINE SIMILARITY
# ============================================================

def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    """Calculate cosine similarity between two same-length vectors."""

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have identical dimensions.")

    dot_product = sum(
        a * b
        for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(value * value for value in vector_a))
    magnitude_b = math.sqrt(sum(value * value for value in vector_b))

    if magnitude_a == 0.0 or magnitude_b == 0.0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)

# ============================================================
# 10. RELEVANCE FILTER
# ============================================================

def infer_preferred_policy_sources(query: str) -> list[str]:
    """Infer a narrow policy-source preference from explicit query wording.

    This is a ranking hint, not a policy decision. Semantic similarity and
    the existing MIN_SIMILARITY threshold remain mandatory. Ambiguous queries
    return no preference and retain pure cosine-similarity ranking.
    """
    if not isinstance(query, str) or not query.strip():
        return []

    normalized = re.sub(r"\s+", " ", query.lower()).strip()

    # Damage during shipping/delivery belongs to the shipping workflow.
    damage_terms = r"\b(damag(?:e|ed|ing)|broken|cracked|shattered)\b"
    transit_terms = (
        r"\b(package|parcel|shipment|shipping|delivery|delivered|"
        r"transit|courier|arrival|arrived|received)\b"
    )
    if re.search(damage_terms, normalized) and re.search(transit_terms, normalized):
        return [SHIPPING_POLICY_SOURCE]

    # Explicit billing/payment disputes take precedence over merchandise refunds.
    billing_patterns = (
        r"\bduplicate charge\b",
        r"\bcharged twice\b",
        r"\bpayment dispute\b",
        r"\bunauthorized (?:charge|transaction|payment)\b",
        r"\bpayment transaction\b",
        r"\bbilling policy\b",
    )
    if any(re.search(pattern, normalized) for pattern in billing_patterns):
        return [BILLING_POLICY_SOURCE]

    # Prefer returns only when the customer is explicitly asking to return/send back.
    returns_patterns = (
        r"\breturn policy\b",
        r"\breturn request\b",
        r"\bproduct return\b",
        r"\breturn(?:ing)? (?:the |this |my )?(?:product|item|order)\b",
        r"\bsend (?:the |this |my )?(?:product|item) back\b",
        r"\breturn label\b",
    )
    if any(re.search(pattern, normalized) for pattern in returns_patterns):
        return [RETURNS_POLICY_SOURCE]

    refund_patterns = (
        r"\brefund policy\b",
        r"\brefund request\b",
        r"\brefund eligibility\b",
        r"\bmoney back\b",
        r"\brefund timeline\b",
    )
    if any(re.search(pattern, normalized) for pattern in refund_patterns):
        return [REFUND_POLICY_SOURCE]

    shipping_patterns = (
        r"\bshipping policy\b",
        r"\bdelivery policy\b",
        r"\btracking (?:number|information|status|update)\b",
        r"\b(delayed|late) (?:shipment|delivery|package|parcel)\b",
        r"\bshipment status\b",
        r"\bundelivered parcel\b",
    )
    if any(re.search(pattern, normalized) for pattern in shipping_patterns):
        return [SHIPPING_POLICY_SOURCE]

    return []


def select_relevant_chunks(
    scored_chunks: list[dict[str, Any]],
    top_k: int,
    preferred_sources: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Rank chunks, applying a small domain preference without bypassing relevance.

    The returned ``similarity`` field remains the original cosine similarity.
    A source preference only affects ordering among chunks that already meet
    MIN_SIMILARITY; it cannot make an otherwise irrelevant chunk eligible.
    """
    preferred = set(preferred_sources or [])

    ranked = sorted(
        scored_chunks,
        key=lambda item: (
            item.get("source") in preferred,
            item["similarity"],
        ),
        reverse=True,
    )

    return [
        item
        for item in ranked
        if item["similarity"] >= MIN_SIMILARITY
    ][:top_k]

# ============================================================
# 11. POLICY RETRIEVAL TOOL
# ============================================================

def search_policy_docs(
    query: str,
    top_k: int = 3,
    client: genai.Client | None = None,
) -> dict[str, Any]:
    """
    Search policy chunks using a query embedding and cosine similarity.

    Model-facing arguments:
      query: natural-language policy question
      top_k: maximum number of chunks to return

    The optional client parameter is for application-level client reuse
    and is not intended to be supplied by the Gemini model.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Policy search query must not be empty.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
        or top_k > 10
    ):
        raise ValueError("top_k must be an integer between 1 and 10.")

    cache = load_embedding_cache()
    chunks = cache["chunks"]

    if not chunks:
        raise RuntimeError(
            "No policy embeddings are available. "
            "Run python rag.py --index first."
        )

    owned_client = client is None
    if client is None:
        client = create_embedding_client()

    try:
        query_vector = generate_embeddings(
            client,
            [query.strip()],
            task_type="RETRIEVAL_QUERY",
        )[0]
    finally:
        close_client_if_owned(client, owned_client)

    scored_chunks: list[dict[str, Any]] = []

    for chunk_hash, item in chunks.items():
        vector = item.get("embedding")

        if not is_valid_vector(vector):
            raise ValueError(
                f"Invalid cached embedding for {chunk_hash[:12]}."
            )

        score = cosine_similarity(query_vector, vector)

        for source_info in item.get("sources", []):
            scored_chunks.append({
                "chunk_id": source_info["chunk_id"],
                "source": source_info["source"],
                "text": item["text"],
                "similarity": round(score, 4),
                "chunk_hash": chunk_hash,
            })

    best_similarity = (
        max(item["similarity"] for item in scored_chunks)
        if scored_chunks
        else None
    )

    preferred_sources = infer_preferred_policy_sources(query)
    relevant_chunks = select_relevant_chunks(
        scored_chunks,
        top_k,
        preferred_sources=preferred_sources,
    )

    if not relevant_chunks:
        return {
            "found": False,
            "query": query,
            "results": [],
            "best_similarity": best_similarity,
            "minimum_similarity": MIN_SIMILARITY,
            "message": (
                "No sufficiently relevant policy was found in the "
                "available documents. Do not invent or infer a policy "
                "rule. Tell the customer that this information cannot "
                "be confirmed from the available policy documents."
            ),
        }

    citations = [
        {
            "source": item["source"],
            "chunk_id": item["chunk_id"],
            "similarity": item["similarity"],
        }
        for item in relevant_chunks
    ]

    return {
        "found": True,
        "query": query,
        "results": relevant_chunks,
        "citations": citations,
        "best_similarity": best_similarity,
        "minimum_similarity": MIN_SIMILARITY,
        "message": (
            "Use only the retrieved policy text for policy claims. "
            "Cite the source filename and chunk ID. If the retrieved "
            "text does not answer the question, say that the policy "
            "cannot be confirmed."
        ),
    }

# ============================================================
# 12. LOCAL TESTS - NO API REQUESTS
# ============================================================

def _invalid_top_k_is_rejected() -> bool:
    """Check top_k validation before cache or API access."""

    try:
        search_policy_docs("refund policy", top_k=0)
    except ValueError:
        return True

    return False

def _invalid_chunking_is_rejected() -> bool:
    """Check invalid chunk parameters."""

    try:
        chunk_text("some words", chunk_size=10, overlap=10)
    except ValueError:
        return True

    return False

def run_local_tests() -> int:
    """Run retrieval-engine utility tests without contacting Gemini."""

    print("\nTICKETPILOT - RAG LOCAL TESTS")
    print("=" * 65)

    tests: list[tuple[str, bool]] = []

    def check(name: str, condition: bool) -> None:
        tests.append((name, bool(condition)))

    sample = " ".join(f"word{i}" for i in range(650))
    chunks = chunk_text(sample)

    check(
        "Text chunking produces multiple chunks",
        len(chunks) == 3,
    )

    check(
        "Chunk size does not exceed configured size",
        all(len(chunk.split()) <= CHUNK_SIZE_WORDS for chunk in chunks),
    )

    check(
        "Text chunking preserves overlap",
        chunks[0].split()[-CHUNK_OVERLAP_WORDS:]
        == chunks[1].split()[:CHUNK_OVERLAP_WORDS],
    )

    check(
        "Empty text returns no chunks",
        chunk_text("") == [],
    )

    check(
        "Invalid chunk parameters are rejected",
        _invalid_chunking_is_rejected(),
    )

    check(
        "SHA-256 hash is stable",
        get_chunk_hash("refund policy")
        == get_chunk_hash("refund policy"),
    )

    check(
        "Different text produces a different SHA-256 hash",
        get_chunk_hash("refund policy")
        != get_chunk_hash("shipping policy"),
    )

    check(
        "Cosine similarity of identical vectors is 1",
        abs(cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0)
        < 1e-9,
    )

    check(
        "Cosine similarity of orthogonal vectors is 0",
        abs(cosine_similarity([1.0, 0.0], [0.0, 1.0]))
        < 1e-9,
    )

    check(
        "Cosine similarity of opposite vectors is -1",
        abs(cosine_similarity([1.0, 0.0], [-1.0, 0.0]) + 1.0)
        < 1e-9,
    )

    try:
        cosine_similarity([1.0], [1.0, 0.0])
        mismatched_vectors_rejected = False
    except ValueError:
        mismatched_vectors_rejected = True

    check(
        "Different vector dimensions are rejected",
        mismatched_vectors_rejected,
    )

    check(
        "Observed unsupported score 0.5733 is rejected",
        select_relevant_chunks(
            [{"source": "unrelated.txt", "similarity": 0.5733}],
            3,
        ) == [],
    )

    accepted = select_relevant_chunks(
        [{"source": "refund_policy.txt", "similarity": 0.7262}],
        3,
    )

    check(
        "Observed supported score 0.7262 is accepted",
        len(accepted) == 1
        and accepted[0]["source"] == "refund_policy.txt",
    )

    check(
        "Damaged package during shipping prefers shipping policy",
        infer_preferred_policy_sources(
            "My package arrived damaged during shipping and delivery."
        ) == [SHIPPING_POLICY_SOURCE],
    )

    check(
        "Explicit product return prefers returns policy",
        infer_preferred_policy_sources(
            "I want to submit a product return request."
        ) == [RETURNS_POLICY_SOURCE],
    )

    preferred_ranked = select_relevant_chunks(
        [
            {"source": RETURNS_POLICY_SOURCE, "similarity": 0.70},
            {"source": SHIPPING_POLICY_SOURCE, "similarity": 0.65},
        ],
        top_k=2,
        preferred_sources=[SHIPPING_POLICY_SOURCE],
    )
    check(
        "Preferred policy source ranks first while preserving raw similarity",
        len(preferred_ranked) == 2
        and preferred_ranked[0]["source"] == SHIPPING_POLICY_SOURCE
        and preferred_ranked[0]["similarity"] == 0.65,
    )

    check(
        "Source preference cannot bypass the relevance threshold",
        select_relevant_chunks(
            [{"source": SHIPPING_POLICY_SOURCE, "similarity": 0.59}],
            top_k=3,
            preferred_sources=[SHIPPING_POLICY_SOURCE],
        ) == [],
    )

    check(
        "Ambiguous query keeps semantic-only ranking",
        infer_preferred_policy_sources("Please help me with my order.") == [],
    )

    check(
        "Invalid top_k is rejected",
        _invalid_top_k_is_rejected(),
    )

    passed = 0

    for name, success in tests:
        if success:
            print("[PASS]", name)
            passed += 1
        else:
            print("[FAIL]", name)

    print("=" * 65)
    print(f"RESULT: {passed}/{len(tests)} TESTS PASSED")

    if passed == len(tests):
        print("SUCCESS: RAG local tests passed.")
        return 0

    print("FAILURE: Review the failed RAG checks.")
    return 1

# ============================================================
# 13. COMMAND-LINE INTERFACE
# ============================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="TicketPilot - Policy Retrieval Engine"
    )

    parser.add_argument(
        "--index",
        action="store_true",
        help="Index policy documents and cache embeddings.",
    )

    parser.add_argument(
        "--search",
        type=str,
        help="Search indexed policy documents.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of relevant policy chunks to return.",
    )

    parser.add_argument(
        "--local-test",
        action="store_true",
        help="Run local tests without API requests.",
    )

    args = parser.parse_args()

    try:
        if args.local_test:
            return run_local_tests()

        if args.index:
            index_policy_documents()
            return 0

        if args.search is not None:
            result = search_policy_docs(
                args.search,
                top_k=args.top_k,
            )

            print(
                json.dumps(
                    result,
                    indent=2,
                    ensure_ascii=False,
                )
            )

            return 0

        parser.print_help()
        return 0

    except Exception as error:
        print("\nRAG ERROR")
        print("Type:", type(error).__name__)
        print("Details:", error)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
