from __future__ import annotations
from typing import List, Dict, Any, Tuple
from transformers import pipeline


class RetrievalQA:
    def __init__(self, qa_model_name: str = "deepset/roberta-base-squad2") -> None:
        self.qa = pipeline("question-answering", model=qa_model_name, tokenizer=qa_model_name)

    def answer(self, question: str, retrieved_chunks: List[Dict[str, Any]], max_context_words: int = 1200) -> Tuple[str, List[Dict[str, Any]]]:
        if not retrieved_chunks:
            return "I could not find relevant content in the document.", []
        # Concatenate top chunks into a single context capped by word budget
        context_words: List[str] = []
        budget = max_context_words
        for item in retrieved_chunks:
            words = item["text"].split()
            if len(words) <= budget:
                context_words.extend(words)
                budget -= len(words)
            else:
                context_words.extend(words[:budget])
                budget = 0
            if budget <= 0:
                break
        context = " ".join(context_words)
        qa_input = {"question": question, "context": context}
        result = self.qa(qa_input)
        answer_text = result.get("answer", "")
        return answer_text, retrieved_chunks
