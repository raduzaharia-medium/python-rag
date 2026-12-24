# Type hints for the parts of mlx_lm this project uses (read by Pylance only)

class Tokenizer:
    def add_eos_token(self, token: str) -> None: ...
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> list[int]: ...

class Model: ...

def load(path_or_hf_repo: str) -> tuple[Model, Tokenizer]: ...

def generate(
    model: Model, tokenizer: Tokenizer, prompt: list[int], max_tokens: int
) -> str: ...
