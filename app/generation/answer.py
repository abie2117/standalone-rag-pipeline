ABSTENTION = "I don't have enough information in the indexed documents to answer that."


class AnswerGenerator:
    """Local retrieval-only response formatter; no external generation API."""

    def answer(self, question: str, contexts: list[dict]):
        del question
        if not contexts:
            return {"answer": ABSTENTION, "citations": [], "abstained": True}

        passages = [
            f"[{index + 1}] Source: {item['source']}\n{item['text']}"
            for index, item in enumerate(contexts)
        ]
        return {
            "answer": (
                "I found these relevant passages in your indexed documents. "
                "This is retrieval-only mode; no generative model is configured.\n\n"
                + "\n\n".join(passages)
            ),
            "citations": [
                {"source": item["source"], "score": round(item["score"], 4)}
                for item in contexts
            ],
            "abstained": False,
            "mode": "retrieval_only",
        }
