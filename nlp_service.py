from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .config import settings


@dataclass(frozen=True)
class IntentDefinition:
    label: str
    guidance: str
    examples: tuple[str, ...]


@dataclass(frozen=True)
class IntentInsight:
    label: str
    score: float
    guidance: str


INTENT_DEFINITIONS = (
    IntentDefinition(
        label="project_creation",
        guidance=(
            "Explain the project as a hybrid system using machine learning, NLP, a BERT-like "
            "transformer for understanding, a generative model for answers, and speech modules."
        ),
        examples=(
            "create this project using ml generative ai and nlp",
            "build an ai chatbot project with machine learning and nlp",
            "make a chatbot using generative ai and hugging face",
        ),
    ),
    IntentDefinition(
        label="chatbot_architecture",
        guidance=(
            "Explain the chatbot architecture with speech-to-text, NLP understanding, generation, "
            "and text-to-speech in practical steps."
        ),
        examples=(
            "how do i build a speech to speech chatbot",
            "help me build a customer support chatbot",
            "how does this chatbot work",
        ),
    ),
    IntentDefinition(
        label="spam_detection",
        guidance=(
            "Explain how to build a spam or ham classifier using a BERT-like model, labeled data, "
            "preprocessing, training, evaluation, and deployment."
        ),
        examples=(
            "how can i build a spam classifier",
            "classify emails as spam or ham",
            "make a machine learning model for spam detection",
        ),
    ),
    IntentDefinition(
        label="nlp_explanation",
        guidance=(
            "Explain NLP clearly in simple words with one short example."
        ),
        examples=(
            "what is nlp",
            "explain natural language processing",
            "nlp in simple words",
        ),
    ),
    IntentDefinition(
        label="transformer_explanation",
        guidance=(
            "Explain transformers clearly, including that BERT-like encoders are good for understanding "
            "and generative models are better for response creation."
        ),
        examples=(
            "what is a transformer model",
            "explain bert and transformers",
            "how does hugging face generate text",
        ),
    ),
    IntentDefinition(
        label="greeting",
        guidance=(
            "Reply warmly, briefly, and politely to the greeting."
        ),
        examples=(
            "hello",
            "hi there",
            "good morning",
        ),
    ),
)


class BertNlpService:
    def __init__(self) -> None:
        self._lock = Lock()
        self._tokenizer = None
        self._model = None
        self._intent_vectors = None

    def _ensure_model(self) -> None:
        if self._tokenizer is not None and self._model is not None and self._intent_vectors is not None:
            return

        with self._lock:
            if self._tokenizer is None:
                self._tokenizer = AutoTokenizer.from_pretrained(settings.nlp_model_id)
            if self._model is None:
                self._model = AutoModel.from_pretrained(settings.nlp_model_id)
                self._model.eval()
            if self._intent_vectors is None:
                prototypes = [definition.examples[0] for definition in INTENT_DEFINITIONS]
                self._intent_vectors = self._embed_texts(prototypes)

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        )

        with torch.no_grad():
            outputs = self._model(**encoded)
            hidden = outputs.last_hidden_state

        attention_mask = encoded["attention_mask"].unsqueeze(-1)
        masked_hidden = hidden * attention_mask
        summed = masked_hidden.sum(dim=1)
        counts = attention_mask.sum(dim=1).clamp(min=1)
        pooled = summed / counts
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return normalized.cpu().numpy()

    def analyze(self, message: str) -> IntentInsight:
        self._ensure_model()
        message_vector = self._embed_texts([message])[0]
        scores = np.dot(self._intent_vectors, message_vector)
        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])
        definition = INTENT_DEFINITIONS[best_index]

        if best_score < settings.nlp_intent_threshold:
            return IntentInsight(
                label="general_question",
                score=best_score,
                guidance="Answer clearly and directly based on the user's latest question.",
            )

        return IntentInsight(
            label=definition.label,
            score=best_score,
            guidance=definition.guidance,
        )
