
import json
import re
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from config import load_providers
from router import route_request, stream_route_request
from schemas import ChatRequest, ExtractRequest, ExtractedData

from cache import (
    get_cached,
    save_cached,
    get_cache_stats,
    clear_expired
)
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="LLM Service",
    description=(
        "Multi-provider AI backend with streaming, "
        "structured extraction and automatic fallback."
    ),
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://llm-studio-frontend.vercel.app",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():

    return {
        "message": "LLM Service is running",
        "documentation": "/docs",
        "health": "/health"
    }


@app.get("/health")
async def health():

    providers = load_providers()

    return {
        "status": "healthy",
        "service": "LLM Service",
        "configured_providers": [
            provider.name for provider in providers
        ],
        "provider_count": len(providers)
    }



@app.post("/chat")
async def chat(request: ChatRequest):

    messages = [
        {
            "role": "system",
            "content": request.system_prompt
        },
        {
            "role": "user",
            "content": request.message
        }
    ]

    # Step 1: Check SQLite cache
    cached = get_cached("chat", messages)

    async def event_generator():

        if cached:

            print("CHAT CACHE HIT")

            saved = cached["data"]

            yield "data: " + json.dumps({
                "type": "start",
                "provider": saved["provider"],
                "cache_hit": True
            }) + "\n\n"

            # Replay the saved answer as stream chunks
            for token in re.findall(
                r"\S+\s*",
                saved["answer"]
            ):

                yield "data: " + json.dumps({
                    "type": "token",
                    "token": token
                }) + "\n\n"

            yield "data: " + json.dumps({
                "type": "done",
                "provider": saved["provider"],
                "model": saved["model"],
                "response_time": 0,
                "cache_hit": True,
                "cache_age_seconds": cached[
                    "cache_age_seconds"
                ]
            }) + "\n\n"

            yield "data: [DONE]\n\n"

            return

        # Step 2: Cache miss - contact AI providers
        print("CHAT CACHE MISS")

        answer_parts = []

        async for event in stream_route_request(messages):

            if event["type"] == "token":

                answer_parts.append(event["token"])

            if event["type"] == "start":

                event["cache_hit"] = False

            if event["type"] == "done":

                answer = "".join(answer_parts)

                # Save only successful, non-empty answers
                if answer.strip():

                    save_cached(
                        "chat",
                        messages,
                        {
                            "answer": answer,
                            "provider": event["provider"],
                            "model": next(
                                p.model
                                for p in load_providers()
                                if p.name == event["provider"]
                            ),
                            "response_time": event[
                                "response_time"
                            ],
                            "failed_providers": event.get(
                                "failed_providers", []
                            )
                        }
                    )

                event["cache_hit"] = False

            yield "data: " + json.dumps(
                event,
                ensure_ascii=False
            ) + "\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.post("/extract")
async def extract(request: ExtractRequest):

    messages = [
        {
            "role": "system",
            "content": (
                "You are a structured data extraction system. "
                "Extract the person's name, amount, currency and date. "
                "Return ONLY a valid JSON object with exactly these keys: "
                "name, amount, currency, date. "
                "Use null when a value is missing. "
                "Represent amount as a number. "
                "Use INR for rupees. "
                "Preserve the date as written and never invent a year. "
                "Do not add markdown or explanations."
            )
        },
        {
            "role": "user",
            "content": request.text
        }
    ]

    start_time = time.perf_counter()

    # Step 1: Check cache
    cached = get_cached("extract", messages)

    if cached:

        print("EXTRACT CACHE HIT")

        saved = cached["data"]

        return {
            **saved,
            "response_time": 0,
            "original_response_time": saved["response_time"],
            "total_execution_time": round(
                time.perf_counter() - start_time, 4
            ),
            "cache_hit": True,
            "cache_age_seconds": cached[
                "cache_age_seconds"
            ]
        }

    print("EXTRACT CACHE MISS")

    # Step 2: Call fallback router
    result = await route_request(messages)

    if result["status"] != "success":

        raise HTTPException(
            status_code=502,
            detail={
                "message": "All AI providers failed",
                "failed_providers": result["failed_providers"]
            }
        )

    try:

        raw_answer = result["answer"].strip()

        raw_answer = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_answer,
            flags=re.IGNORECASE
        ).strip()

        extracted = json.loads(raw_answer)

        validated = ExtractedData.model_validate(
            extracted
        )

    except Exception as error:

        raise HTTPException(
            status_code=502,
            detail={
                "message": "AI returned invalid structured data",
                "error": str(error),
                "provider": result["provider"]
            }
        )

    # Step 3: Construct response
    response_data = {
        "status": "success",
        "provider": result["provider"],
        "model": result["model"],
        "data": validated.model_dump(),
        "response_time": result["response_time"],
        "total_execution_time": round(
            time.perf_counter() - start_time, 4
        ),
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "cache_hit": False
    }

    # Step 4: Save successful result
    save_cached(
        "extract",
        messages,
        response_data
    )

    return response_data


@app.get("/cache/stats")
async def cache_stats():

    return {
        "status": "success",
        "cache": get_cache_stats()
    }


@app.post("/cache/cleanup")
async def cache_cleanup():

    deleted = clear_expired()

    return {
        "status": "success",
        "deleted_entries": deleted,
        "remaining": get_cache_stats()
    }
