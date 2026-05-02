from llm import _format_llama2_prompt
from schemas import ChatMessage


def test_format_prompt_user_only():
    msgs = [ChatMessage(role="user", content="Hello")]
    result = _format_llama2_prompt(msgs)
    assert "[INST] Hello [/INST]" in result


def test_format_prompt_with_system():
    msgs = [
        ChatMessage(role="system", content="Be helpful."),
        ChatMessage(role="user", content="Hi"),
    ]
    result = _format_llama2_prompt(msgs)
    assert "<<SYS>>" in result
    assert "Be helpful." in result
    assert "[INST]" in result


def test_format_prompt_multi_turn():
    msgs = [
        ChatMessage(role="user", content="Hello"),
        ChatMessage(role="assistant", content="Hi there!"),
        ChatMessage(role="user", content="How are you?"),
    ]
    result = _format_llama2_prompt(msgs)
    assert "Hello" in result
    assert "Hi there!" in result
    assert "How are you?" in result
