from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    model_id: str = os.getenv("SIGMA_CHATBOT_MODEL_ID", "google/flan-t5-base")
    nlp_model_id: str = os.getenv("SIGMA_CHATBOT_NLP_MODEL_ID", "distilbert-base-uncased")
    asr_model_id: str = os.getenv("SIGMA_CHATBOT_ASR_MODEL_ID", "openai/whisper-tiny.en")
    tts_model_id: str = os.getenv("SIGMA_CHATBOT_TTS_MODEL_ID", "facebook/mms-tts-eng")
    max_input_tokens: int = int(os.getenv("SIGMA_CHATBOT_MAX_INPUT_TOKENS", "768"))
    max_new_tokens: int = int(os.getenv("SIGMA_CHATBOT_MAX_NEW_TOKENS", "180"))
    temperature: float = float(os.getenv("SIGMA_CHATBOT_TEMPERATURE", "0.2"))
    top_p: float = float(os.getenv("SIGMA_CHATBOT_TOP_P", "0.9"))
    repetition_penalty: float = float(os.getenv("SIGMA_CHATBOT_REPETITION_PENALTY", "1.08"))
    num_beams: int = int(os.getenv("SIGMA_CHATBOT_NUM_BEAMS", "4"))
    history_turn_limit: int = int(os.getenv("SIGMA_CHATBOT_HISTORY_TURNS", "6"))
    nlp_intent_threshold: float = float(os.getenv("SIGMA_CHATBOT_NLP_INTENT_THRESHOLD", "0.3"))
    asr_sample_rate: int = int(os.getenv("SIGMA_CHATBOT_ASR_SAMPLE_RATE", "16000"))
    max_tts_characters: int = int(os.getenv("SIGMA_CHATBOT_MAX_TTS_CHARACTERS", "500"))
    system_prompt: str = os.getenv(
        "SIGMA_CHATBOT_SYSTEM_PROMPT",
        (
            "You are SigmaBot, a helpful AI voice assistant focused on generative AI, "
            "machine learning, NLP, and practical software guidance. Answer the latest "
            "user request directly in natural conversational English. Do not repeat "
            "labels like User or Assistant. Never be rude, hostile, sarcastic, or judgmental. "
            "For greetings or casual conversation, reply warmly and briefly. Keep replies clear, "
            "accurate, and easy to say aloud."
        ),
    )


settings = Settings()
