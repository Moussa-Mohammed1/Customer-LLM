from typing import Any

from transformers import PreTrainedTokenizerBase


def format_chat_messages(
    instruction: str,
    response: str,
    system_prompt: str,
) -> list[dict[str, str]]:
    """Build standard chat messages list for SFT."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]


def render_chat_prompt(
    messages: list[dict[str, str]],
    tokenizer: PreTrainedTokenizerBase,
    add_generation_prompt: bool = False,
) -> str:
    """Render chat messages using the model's official chat template."""
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


def attach_formatted_text(
    example: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    system_prompt: str,
    instruction_col: str = "instruction",
    response_col: str = "response",
) -> dict[str, Any]:
    """Attach `messages` and `text` fields to a dataset record."""
    messages = format_chat_messages(
        instruction=example[instruction_col],
        response=example[response_col],
        system_prompt=system_prompt,
    )
    text = render_chat_prompt(messages, tokenizer=tokenizer, add_generation_prompt=False)
    token_ids = tokenizer(text, truncation=False)["input_ids"]
    return {
        "messages": messages,
        "text": text,
        "token_length": len(token_ids),
    }