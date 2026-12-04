from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_CHAT_MODEL

ABSTENTION = "I don't have enough information in the indexed documents to answer that."


class AnswerGenerator:
    """Generate answers grounded only in retrieved document chunks."""

    def __init__(self):
        if not GEMINI_API_KEY:
            raise RuntimeError("Set GEMINI_API_KEY in the service environment.")
        self.client = genai.Client(api_key=GEMINI_API_KEY)

    def answer(self, question: str, contexts: list[dict]):
        if not contexts:
            return {"answer": ABSTENTION, "citations": [], "abstained": True}

        context = "\n\n".join(
            f"[{index + 1}] Source: {item['source']}\n{item['text']}"
            for index, item in enumerate(contexts)
        )
        result = self.client.models.generate_content(
            model=GEMINI_CHAT_MODEL,
            contents=f"Context:\n{context}\n\nQuestion: {question}",
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Answer only using the supplied context. If the context does "
                    "not support an answer, say you do not have enough information. "
                    "Cite claims using the provided [1], [2], etc. references. "
                    "Do not invent sources or facts."
                ),
                temperature=0,
            ),
        )

        answer_text = result.text
        if not answer_text:
            raise RuntimeError("Gemini returned an empty answer.")

        return {
            "answer": answer_text,
            "citations": [
                {"source": item["source"], "score": round(item["score"], 4)}
                for item in contexts
            ],
            "abstained": False,
        }
