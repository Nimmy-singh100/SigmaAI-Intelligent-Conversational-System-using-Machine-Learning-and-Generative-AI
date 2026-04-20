from __future__ import annotations

import re
from dataclasses import dataclass
from threading import Lock
from typing import Iterable

from transformers import pipeline

from .config import settings
from .nlp_service import BertNlpService, IntentInsight


@dataclass(frozen=True)
class ChatTurn:
    role: str
    content: str


class HuggingFaceChatService:
    def __init__(self) -> None:
        self._lock = Lock()
        self._pipeline = None
        self._nlp_service = BertNlpService()

    def _ensure_model(self) -> None:
        if self._pipeline is not None:
            return

        with self._lock:
            if self._pipeline is None:
                self._pipeline = pipeline(
                    "text2text-generation",
                    model=settings.model_id,
                    tokenizer=settings.model_id,
                )

    def _normalize_history(self, history: Iterable[ChatTurn]) -> list[ChatTurn]:
        turns = []
        for turn in history:
            role = turn.role.strip().lower()
            content = turn.content.strip()
            if role in {"user", "assistant"} and content:
                turns.append(ChatTurn(role=role, content=content))
        return turns[-settings.history_turn_limit :]

    def _small_talk_reply(self, message: str) -> str | None:
        normalized = re.sub(r"\s+", " ", message.strip().lower())
        normalized = re.sub(r"[^\w\s]", "", normalized).strip()

        greeting_patterns = {
            "hello": "Hello. How can I help you today?",
            "hi": "Hi. How can I help you today?",
            "hey": "Hey. What would you like help with?",
            "good morning": "Good morning. What would you like help with today?",
            "good afternoon": "Good afternoon. How can I help you?",
            "good evening": "Good evening. How can I help you?",
            "how are you": "I am doing well and ready to help. What would you like to ask?",
            "who are you": "I am SigmaBot, a speech-to-speech AI assistant built with Hugging Face Transformers.",
            "what is your name": "My name is SigmaBot.",
            "help": "I can help with AI, machine learning, NLP, chatbots, and general questions. Ask me anything.",
            "thank you": "You are welcome.",
            "thanks": "You are welcome.",
        }

        if normalized in greeting_patterns:
            return greeting_patterns[normalized]

        greeting_words = {"hello", "hi", "hey", "greetings"}
        if normalized.startswith("hello ") or normalized.startswith("hi ") or normalized.startswith("hey "):
            return "Hello. How can I help you today?"
        if normalized in greeting_words:
            return "Hello. How can I help you today?"

        words = normalized.split()
        if words and len(words) <= 4 and any(word in greeting_words for word in words):
            return "Hello. How can I help you today?"

        return None

    def _safety_fallback(self, message: str, response: str) -> str | None:
        message_normalized = re.sub(r"[^\w\s]", "", message.strip().lower())
        response_normalized = re.sub(r"[^\w\s]", "", response.strip().lower())

        if self._small_talk_reply(message) is not None:
            return self._small_talk_reply(message)

        rude_markers = {
            "dont be rude to me",
            "you are rude",
            "stop being rude",
            "that is rude",
            "please dont be rude",
        }
        if any(marker in response_normalized for marker in rude_markers):
            if message_normalized in {"hello", "hi", "hey", "good morning", "good afternoon", "good evening"}:
                return "Hello. How can I help you today?"
            return "I am here to help. Please ask your question again, and I will answer clearly."

        return None

    def _build_prompt(
        self,
        message: str,
        history: Iterable[ChatTurn],
        intent: IntentInsight,
    ) -> str:
        conversation_lines = [
            settings.system_prompt,
            "",
            f"NLP intent label: {intent.label}",
            f"NLP confidence score: {intent.score:.2f}",
            f"NLP guidance: {intent.guidance}",
            "",
            "You are answering as a helpful assistant.",
            "Respond naturally in one to four sentences.",
            "If the user asks for help with a task, give a direct answer with short steps.",
            "If the user greets you, greet them back politely.",
            "Do not invent conflict or accuse the user of being rude.",
            "If the request is about project creation, describe the hybrid ML, NLP, speech, and generative AI architecture clearly.",
            "If the request is about BERT, explain that BERT-like models are best for understanding or classification, while generative models are used for answer generation.",
            "",
            "Recent conversation:",
        ]

        for turn in self._normalize_history(history):
            speaker = "User" if turn.role == "user" else "Assistant"
            conversation_lines.append(f"{speaker}: {turn.content}")

        conversation_lines.extend(
            [
                "",
                f"Latest user request: {message.strip()}",
                "",
                "Task: Give a helpful spoken-style reply to the latest user request."
                " If useful, include short steps or examples.",
                "",
                "Answer:",
            ]
        )
        return "\n".join(conversation_lines)

    def _clean_response(self, message: str, response: str) -> str:
        cleaned = response.strip()
        cleaned = re.sub(r"^(answer|assistant)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b(User|Assistant)\s*:\s*", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        if not cleaned:
            return "I could not generate a response just now. Please try rephrasing your question."

        safe_reply = self._safety_fallback(message, cleaned)
        if safe_reply is not None:
            return safe_reply

        return cleaned

    def generate_reply(self, message: str, history: Iterable[ChatTurn]) -> str:
        direct_small_talk = self._small_talk_reply(message)
        if direct_small_talk is not None:
            return direct_small_talk

        self._ensure_model()
        intent = self._nlp_service.analyze(message)
        prompt = self._build_prompt(message, history, intent)

        with self._lock:
            outputs = self._pipeline(
                prompt,
                max_new_tokens=settings.max_new_tokens,
                temperature=settings.temperature,
                top_p=settings.top_p,
                repetition_penalty=settings.repetition_penalty,
                num_beams=settings.num_beams,
                do_sample=False,
                truncation=True,
            )

        response = str(outputs[0]["generated_text"])
        return self._clean_response(message, response)


RECOMMENDED_MODELS = [
    {
        "id": "google/flan-t5-small",
        "type": "text2text-generation",
        "notes": "Small and fast. Good for laptops with limited memory.",
    },
    {
        "id": "google/flan-t5-base",
        "type": "text2text-generation",
        "notes": "Balanced default for instruction-following chatbot responses.",
    },
    {
        "id": "google/flan-t5-large",
        "type": "text2text-generation",
        "notes": "Higher quality responses but needs more RAM and a slower startup.",
    },
]

RECOMMENDED_NLP_MODELS = [
    {
        "id": "distilbert-base-uncased",
        "type": "bert-like-encoder",
        "notes": "Fast BERT-like transformer for intent understanding and NLP features.",
    },
    {
        "id": "bert-base-uncased",
        "type": "bert-like-encoder",
        "notes": "Classic BERT encoder for stronger NLP understanding with more memory use.",
    },
]
