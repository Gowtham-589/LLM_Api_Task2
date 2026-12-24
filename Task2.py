import argparse
import asyncio
import json
import logging
from pathlib import Path
from time import perf_counter

import httpx
from dotenv import load_dotenv
from openai import APIStatusError, AsyncOpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

logger = logging.getLogger("task2")
MODEL = "gpt-4.1-mini"
QUESTIONS = [f"What is {i} squared? Answer with the number only." for i in range(1, 11)]


def is_retryable(error):
    return isinstance(error, APIStatusError) and (
        error.status_code == 429 or 500 <= error.status_code < 600
    )


def log_retry(state):
    logger.warning("Attempt %d failed (%d) -> wait %g s", state.attempt_number,
                   state.outcome.exception().status_code, state.next_action.sleep)


@retry(retry=retry_if_exception(is_retryable), wait=wait_exponential(multiplier=1),
       stop=stop_after_attempt(5), before_sleep=log_retry, reraise=True)
async def ask(client, question):
    reply = await client.responses.create(model=MODEL, input=question,
                                          max_output_tokens=32, store=False)
    return reply.output_text


def mock_client(handler):
    return AsyncOpenAI(api_key="mock", max_retries=0,
                       http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def response(status=200):
    if status != 200:
        return httpx.Response(status, json={"error": {"message": "Simulated failure"}})
    return httpx.Response(200, json={"output": [{"type": "message", "content": [
        {"type": "output_text", "text": "Mock answer"}]}]})


async def verify_retry(statuses, expected_error=None):
    calls = 0

    async def handler(request):
        nonlocal calls
        status = statuses[min(calls, len(statuses) - 1)]
        calls += 1
        return response(status)

    async with mock_client(handler) as client:
        try:
            answer = await ask(client, "Retry test")
        except APIStatusError as error:
            assert error.status_code == expected_error
            print(f"HTTP {error.status_code}: stopped after {calls} attempt(s)")
        else:
            assert expected_error is None and answer == "Mock answer"
            print(f"Attempt {calls} succeeded")
    assert calls == len(statuses)


async def compare(client, mock=False):
    semaphore = asyncio.Semaphore(3)

    async def safe_ask(question):
        async with semaphore:
            try:
                return await ask(client, question)
            except Exception as error:
                return error

    start = perf_counter()
    sequential = [await safe_ask(question) for question in QUESTIONS]
    sequential_time = perf_counter() - start
    start = perf_counter()
    parallel = await asyncio.gather(*(safe_ask(question) for question in QUESTIONS))
    parallel_time = perf_counter() - start
    print(f"Sequential {sequential_time:.2f} s | Parallel (limit 3) {parallel_time:.2f} s")
    for label, results in (("Sequential", sequential), ("Parallel", parallel)):
        failures = sum(isinstance(result, Exception) for result in results)
        print(f"{label}: {len(results) - failures} succeeded, {failures} failed")
        if mock:
            assert failures == 1 and results[4].status_code == 401


async def demo():
    await verify_retry([429, 429, 200])
    await verify_retry([401], expected_error=401)
    await verify_retry([503, 200])
    active = peak = 0

    async def handler(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.2)
            question = json.loads(request.content)["input"]
            return response(401 if question == QUESTIONS[4] else 200)
        finally:
            active -= 1

    async with mock_client(handler) as client:
        await compare(client, mock=True)
    assert peak == 3
    print(f"Peak concurrency: {peak}")


async def main(live):
    if live:
        load_dotenv(Path(__file__).with_name(".env"), override=True)
        async with AsyncOpenAI(max_retries=0, timeout=30) as client:
            await compare(client)
    else:
        print("Offline demo using simulated OpenAI responses")
        await demo()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    asyncio.run(main(parser.parse_args().live))
