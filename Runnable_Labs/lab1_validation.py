from typing import Literal
from pydantic import BaseModel, Field, ValidationError  # pyright: ignore[reportMissingImports]

class Citation(BaseModel):
    chunk_id: str
    quote: str = Field(max_length=240)

class GroundedAnswer(BaseModel):
    status: Literal["answered", "insufficient_answer"]
    answer: str
    citations: list[Citation] =Field(default_factory=list) 
    confidence: float = Field(ge = 0.0, le = 1.0)

def generate_validated_answer(prompt: str, call_llm, max_repairs: int = 1)-> GroundedAnswer:
    raw = call_llm(prompt)
    last_error = ""

    for attempt in range(max_repairs +1):
        try:
            parsed = GroundedAnswer.model_validate_json(raw)
            if parsed.status == "answered" and not parsed.citations:
                raise ValueError("Answered response missing citations")

            print(f'[attempt {attempt}] PASS')
            return parsed
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            print(f"[attempt {attempt}] FAIL-> {last_error}")
            if attempt == max_repairs:
                break
            repair_prompt = (
                f"Fix this output to strictly match GroundedAnswer JSON. \n"
                f"Error: {last_error}\n"
                f"Invalid output: \n{raw}"
            )
            raw = call_llm(repair_prompt)

    print("[fallback] Returning safe abstention")
    return GroundedAnswer(
        status="insufficient_answer",
        answer="Could not produce a schema-valid grounded response.",
        citations=[],
        confidence=0.0
    )


def mock_llm_factory():
    responses = iter([
        '{"status": "answered", "answer": "Refunds take 14 days.", "citations": [], "confidence": 0.9}',
        '{"status": "answered", "answer": "Refunds take 14 days.", "citations": [{"chunk_id": "pol_02", "quote": "Refunds are allowed within 14 days."}], "confidence": 0.92}',
    ])

    def call_llm(prompt: str) -> str:
        return next(responses, '{"status": "insufficient_evidence", "answer": "", "citations": [], "confidence": 0.0}')

    return call_llm

if __name__ == "__main__":
    result = generate_validated_answer("What is the refund window?", mock_llm_factory(), max_repairs=1)
    print(result.model_dump_json(indent=2))