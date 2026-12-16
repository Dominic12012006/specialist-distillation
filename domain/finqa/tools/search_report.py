import math
import re
from collections import Counter


def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9]+(?:\.[0-9]+)?\b", text.lower())


def _build_evidence(report=None, pre_text=None, table=None, post_text=None):
    evidence = []

    if isinstance(report, str) and report.strip():
        for i, sentence in enumerate(
            re.split(r"(?<=[.!?])\s+|\n+", report.strip())
        ):
            if sentence.strip():
                evidence.append({
                    "source": "text",
                    "index": i,
                    "text": sentence.strip(),
                })

    for source, passages in (
        ("pre_text", pre_text or []),
        ("post_text", post_text or []),
    ):
        for i, passage in enumerate(passages):
            if isinstance(passage, str) and passage.strip():
                evidence.append({
                    "source": source,
                    "index": i,
                    "text": passage.strip(),
                })

    for i, row in enumerate(table or []):
        if isinstance(row, (list, tuple)):
            cells = [str(cell).strip() for cell in row if str(cell).strip()]
            if cells:
                evidence.append({
                    "source": "table",
                    "index": i,
                    "text": " | ".join(cells),
                })

    return evidence


def search_report(
    query,
    report=None,
    top_k=3,
    *,
    pre_text=None,
    table=None,
    post_text=None,
):
    """Search financial report text and structured table rows using BM25."""

    if not isinstance(query, str) or not query.strip():
        return {"success": False, "error": "Query cannot be empty."}

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        return {"success": False, "error": "top_k must be a positive integer."}

    evidence = _build_evidence(report, pre_text, table, post_text)

    if not evidence:
        return {"success": False, "error": "Financial report cannot be empty."}

    query_terms = set(tokenize(query))

    if not query_terms:
        return {"success": True, "query": query, "results": []}

    documents = [tokenize(item["text"]) for item in evidence]

    total_documents = len(documents)
    average_length = sum(map(len, documents)) / total_documents

    document_frequency = Counter(
        term
        for document in documents
        for term in set(document)
    )

    k1 = 1.5
    b = 0.75
    results = []

    for item, document in zip(evidence, documents):
        frequencies = Counter(document)
        document_length = len(document)
        score = 0.0

        for term in query_terms:
            frequency = frequencies[term]

            if frequency == 0:
                continue

            df = document_frequency[term]
            idf = math.log(
                1 + (total_documents - df + 0.5) / (df + 0.5)
            )

            denominator = frequency + k1 * (
                1 - b + b * document_length / average_length
            )

            score += idf * (
                frequency * (k1 + 1) / denominator
            )

        if score > 0:
            results.append({
                **item,
                "score": round(score, 6),
            })

    results.sort(key=lambda item: item["score"], reverse=True)

    return {
        "success": True,
        "query": query,
        "results": results[:top_k],
    }
