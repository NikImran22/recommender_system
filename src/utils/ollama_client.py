"""A small object-oriented wrapper for calling a local Ollama model."""

from collections.abc import Generator, Iterator
from contextlib import contextmanager

import httpx  # used by the ollama package; some of its errors come through unchanged
import ollama
import polars as pl
from transformers import AutoTokenizer, AutoModel, PreTrainedTokenizerBase
import torch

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

def convert_to_embeddings(text: str):

    def mean_pooling():
        ...

    
    model_name = 'sentence-transformers/all-MiniLM-L6-v2'
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    encoded_input = tokenizer(text, padding=True, truncation=True, return_tensors='pt')

    with torch.no_grad():
        model_output = model(**encoded_input)
    
    token_embeddings = model_output.last_hidden_state

    return model_output, token_embeddings, encoded_input

if __name__ == "__main__":
    model_output, token_embeddings, encoded_input = convert_to_embeddings('Hi my name is Nik and I love cats')
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    print("MODEL OUTPUT: ")
    print('\n')
    print(model_output)

    print('\n')
    print('\n')
    print('\n')
    print('TOKEN EMBEDINGS: ')
    print('\n')
    print(token_embeddings)
    print(token_embeddings.shape)

    print('ENCODED INPUT: ')
    print(encoded_input)

    print('DECODED INPUT: ')
    print(tokenizer.decode(encoded_input['input_ids'][0]))
    print(token_embeddings.size())
    print(encoded_input['attention_mask'].unsqueeze(-1).expand(token_embeddings.size()))
