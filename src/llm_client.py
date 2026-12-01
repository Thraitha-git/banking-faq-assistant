"""Talk to the local Ollama model."""
import ollama

from src import config
from src.prompts import NOT_FOUND, build_messages


class LLMError(RuntimeError):
    """Ollama could not produce an answer."""


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Answer the question from the given chunks only."""
    if not chunks:
        return NOT_FOUND  # nothing to ground an answer in, so don't ask the model
    try:
        response = ollama.chat(
            model=config.OLLAMA_MODEL,
            messages=build_messages(question, chunks),
            options={
                "temperature": config.LLM_TEMPERATURE,
                "num_ctx": config.LLM_CONTEXT_TOKENS,
            },
        )
    except ConnectionError as error:
        raise LLMError("Ollama is not running; start the Ollama app") from error
    except ollama.ResponseError as error:
        raise LLMError(f"Ollama error: {error.error}") from error
    return response.message.content.strip()