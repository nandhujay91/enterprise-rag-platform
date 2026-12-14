
from src.prompts.prompt_templates import (
    SYSTEM_PROMPT,
    build_user_prompt,
)


def test_system_prompt_exists():
    assert "Amazon UK Customer Support Assistant" in SYSTEM_PROMPT


def test_build_user_prompt():
    question = "How long does a refund take?"
    context = "Credit and debit card refunds may take up to seven business days."

    prompt = build_user_prompt(question, context)

    assert question in prompt
    assert context in prompt
    assert "CUSTOMER SUPPORT ANSWER" in prompt


def test_empty_question():
    try:
        build_user_prompt("", "Some retrieved context")
    except ValueError:
        pass
    else:
        raise AssertionError("Empty question should raise ValueError")


def test_empty_context():
    try:
        build_user_prompt("How long does a refund take?", "")
    except ValueError:
        pass
    else:
        raise AssertionError("Empty context should raise ValueError")


if __name__ == "__main__":
    test_system_prompt_exists()
    test_build_user_prompt()
    test_empty_question()
    test_empty_context()

    print("PASS: All prompt template tests passed.")
