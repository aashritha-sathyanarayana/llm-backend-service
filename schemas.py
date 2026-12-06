
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):

    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The question sent to the AI"
    )

    system_prompt: str = Field(
        default="You are a helpful AI assistant.",
        max_length=3000
    )


class ExtractRequest(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Text from which information must be extracted"
    )


class ExtractedData(BaseModel):

    name: str | None = None

    amount: float | None = None

    currency: str | None = None

    date: str | None = None
