"""A small object-oriented wrapper for calling a local Ollama model."""

import pickle
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import httpx  # used by the ollama package; some of its errors come through unchanged
import ollama
import polars as pl
from transformers import AutoTokenizer, AutoModel, PreTrainedTokenizerBase
import torch
from tqdm import tqdm

from .prompts import desc_prompt


class OllamaError(Exception):
    """Raised when Ollama can't be reached or can't answer."""


class OllamaClient:
    def __init__(
        self,
        model: str = "hf.co/bartowski/Qwen_Qwen3-0.6B-GGUF:IQ3_XS",
        host: str = "http://127.0.0.1:11434",
        system_prompt: str | None = None,
        temperature: float = 0.2,
        timeout: float = 600,
    ) -> None:
        self.model = model
        self.host = host
        self.system_prompt = system_prompt
        self.temperature = temperature
        self._client = ollama.Client(host=host, timeout=timeout)

    def ask(self, prompt: str) -> str:
        """Send one question and return the full answer."""
        return self.chat([{"role": "user", "content": prompt}])

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Send a whole conversation and return the next answer.

        Each message looks like {"role": "user" or "assistant", "content": "..."}.
        """
        with self._friendly_errors():
            response = self._client.chat(
                model=self.model,
                messages=self._with_system_prompt(messages),
                options={"temperature": self.temperature},
            )
        return response.message.content or ""

    def stream(self, prompt: str) -> Iterator[str]:
        """Send one question and yield the answer piece by piece."""
        with self._friendly_errors():
            chunks = self._client.chat(
                model=self.model,
                messages=self._with_system_prompt([{"role": "user", "content": prompt}]),
                options={"temperature": self.temperature},
                stream=True,
            )
            for chunk in chunks:
                if chunk.message.content:
                    yield chunk.message.content

    def list_models(self) -> list[str]:
        """Return the names of the models downloaded on this computer."""
        with self._friendly_errors():
            return [model.model for model in self._client.list().models if model.model]

    def is_running(self) -> bool:
        """Return True if the Ollama server can be reached."""
        try:
            self.list_models()
        except OllamaError:
            return False
        return True

    def _with_system_prompt(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if self.system_prompt is None:
            return messages
        return [{"role": "system", "content": self.system_prompt}, *messages]

    @contextmanager
    def _friendly_errors(self) -> Generator[None]:
        """Turn connection and model errors into messages that say how to fix them."""
        try:
            yield
        except ollama.ResponseError as error:
            if error.status_code == 404:
                raise OllamaError(
                    f"Model '{self.model}' was not found. Download it with: ollama pull {self.model}"
                ) from error
            raise OllamaError(f"Ollama returned an error: {error.error}") from error
        except httpx.TimeoutException as error:
            raise OllamaError("Ollama took too long to answer. Try a smaller model or a longer timeout.") from error
        except (ConnectionError, httpx.TransportError) as error:
            raise OllamaError(f"Can't reach Ollama at {self.host}. Open the Ollama app or run: ollama serve") from error

@cache
def load_embedding_model(model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
    """Load the tokenizer and model once; later calls reuse the same ones."""
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


def convert_to_embeddings(text: str | list[str]):
    """Turn one text, or a list of texts, into one 384-number vector each."""

    def mean_pooling(input_mask, token_embeddings):
        expanded_input_mask = (
            input_mask.unsqueeze(-1).expand(token_embeddings.size())
        )

        result = torch.sum(expanded_input_mask * token_embeddings, 1)/ torch.clamp(expanded_input_mask.sum(1), min=1e-9)

        return result

    tokenizer, model = load_embedding_model()

    encoded_input = tokenizer(text, padding=True, truncation=True, return_tensors='pt')

    with torch.no_grad():
        model_output = model(**encoded_input)
    
    token_embeddings = model_output.last_hidden_state

    result = mean_pooling(encoded_input['attention_mask'], token_embeddings)

    return result

if __name__ == "__main__":
    DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
    BATCH_SIZE = 64  # descriptions sent to the model at once

    movies_df = pl.read_parquet(DATA_DIR / 'clean_movies_with_desc.parquet')
    descriptions = movies_df['description'].to_list()

    batches = []
    with tqdm(total=len(descriptions), desc='Embedding descriptions', unit='movie') as progress:
        for start in range(0, len(descriptions), BATCH_SIZE):
            batch = descriptions[start:start + BATCH_SIZE]
            batches.append(convert_to_embeddings(batch))
            progress.update(len(batch))

    # One row per movie, in the same order as movies_df
    embeddings = torch.cat(batches).numpy()

    save_path = DATA_DIR / 'movie_embeddings.pkl'
    with open(save_path, 'wb') as file:
        pickle.dump({'movieId': movies_df['movieId'].to_list(), 'embeddings': embeddings}, file)

    print(f'Saved {embeddings.shape[0]} embeddings of {embeddings.shape[1]} numbers each to {save_path}')