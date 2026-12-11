"""The model factory (job_assistant.llm): only the settings it passes, no model is called."""
from job_assistant.llm import MAX_TOKENS_NO_THINK, MAX_TOKENS_THINKING, make_model


def test_an_ollama_answer_is_capped_so_a_runaway_cant_stall_a_run():
    assert make_model("ollama", "qwen3.8:27b", think=False).num_predict == MAX_TOKENS_NO_THINK


def test_the_local_default_is_qwen4():
    assert make_model("ollama", None).model == "qwen4:35b-a3b"


def test_a_thinking_model_gets_room_for_its_reasoning():
    assert make_model("ollama", "qwen3.8:27b", think=None).num_predict == MAX_TOKENS_THINKING
    assert make_model("ollama", "qwen3.8:27b", think=True).num_predict == MAX_TOKENS_THINKING
