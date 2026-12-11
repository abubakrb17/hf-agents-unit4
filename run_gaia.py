import json
import os
import re
import time
import litellm
import requests
from smolagents import CodeAgent, DuckDuckGoSearchTool, LiteLLMModel, VisitWebpageTool

API_URL = "[https://agents-course-unit4-scoring.hf.space](https://agents-course-unit4-scoring.hf.space)"
USERNAME = "abubakrb17"
AGENT_CODE_URL = "[https://github.com/abubakrb17/hf-agents-unit4](https://github.com/abubakrb17/hf-agents-unit4)"
CACHE_FILE = "gaia_answers_cache.json"
FILES_DIR = "gaia_files"

SYSTEM_FORMAT_RULES = """You are a precise analytical assistant solving GAIA benchmark tasks.
Rules for your execution and final_answer() call:
1. Write ONLY ONE ```python code block per turn, then wait for its execution output before proceeding. Never write 'Thought:' inside a code block.
2. Return ONLY the exact requested value in final_answer()—no full sentences, no explanations, no markdown formatting, and NEVER write the words 'FINAL ANSWER'.
3. If the answer is a number, follow any rounding or unit instructions strictly; otherwise write plain digits without commas unless requested.
4. If the answer is a comma-separated list, follow the exact ordering and capitalization requested (e.g., 'apple, banana, cherry').
5. If a local file path is provided in the prompt, inspect it with Python first before searching the web.
"""


def clean_exact_answer(raw_answer: object) -> str:
    text = str(raw_answer).strip()
    text = re.sub(r"^(final\s*answer\s*[:\-]?\s*)", "", text, flags=re.IGNORECASE).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    if text.endswith(".") and not re.match(r"^[A-Z]\.$", text):
        text = text[:-1].strip()
    return text


def download_task_file(task_id: str, file_name: str) -> str | None:
    if not file_name:
        return None
    os.makedirs(FILES_DIR, exist_ok=True)
    local_path = os.path.join(FILES_DIR, f"{task_id}_{os.path.basename(file_name)}")
    if os.path.exists(local_path):
        return local_path

    try:
        resp = requests.get(f"{API_URL}/files/{task_id}", timeout=20)
        if resp.status_code == 200:
            with open(local_path, "wb") as f:
                f.write(resp.content)
            return local_path
        print(f"[Info] /files/{task_id} unavailable (HTTP {resp.status_code}); skipping attachment.")
    except Exception as e:
        print(f"[Info] Could not download file for {task_id}: {e}")
    return None


def load_cache() -> dict[str, str]:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict[str, str]) -> None:
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def build_model() -> LiteLLMModel:
    candidates: list[tuple[str, str]] = []

    if os.getenv("GEMINI_API_KEY"):
        key = os.environ["GEMINI_API_KEY"].strip()
        candidates.extend([
            ("gemini/gemini-3.5-flash-lite", key),
            ("gemini/gemini-3-flash", key),
            ("gemini/gemini-flash-latest", key),
        ])
    if os.getenv("GROQ_API_KEY"):
        candidates.append(("groq/llama-3.3-70b-versatile", os.environ["GROQ_API_KEY"].strip()))
    if os.getenv("OPENROUTER_API_KEY"):
        candidates.append(("openrouter/qwen/qwen-2.5-coder-32b-instruct:free", os.environ["OPENROUTER_API_KEY"].strip()))

    if not candidates:
        raise RuntimeError("Set GEMINI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY before running.")

    last_err = None
    for model_id, api_key in candidates:
        try:
            print(f"Testing model {model_id}...")
            litellm.completion(
                model=model_id,
                messages=[{"role": "user", "content": "Reply with OK"}],
                api_key=api_key,
                max_tokens=5,
            )
            print(f"Connected successfully using {model_id}!")
            return LiteLLMModel(model_id=model_id, api_key=api_key, num_retries=5)
        except Exception as e:
            print(f"  -> {model_id} failed: {e}")
            last_err = e

    raise RuntimeError(f"No candidate model succeeded. Last error: {last_err}")


def build_agent() -> CodeAgent:
    return CodeAgent(
        tools=[DuckDuckGoSearchTool(), VisitWebpageTool()],
        model=build_model(),
        code_block_tags="markdown",
        additional_authorized_imports=[
            "pandas",
            "openpyxl",
            "pypdf",
            "json",
            "csv",
            "re",
            "math",
            "datetime",
            "os",
        ],
        planning_interval=3,
        max_steps=10,
    )


def main() -> None:
    agent = build_agent()

    print("Fetching evaluation questions...")
    resp = requests.get(f"{API_URL}/questions", timeout=20)
    resp.raise_for_status()
    questions = resp.json()
    print(f"Fetched {len(questions)} questions.")

    cache = load_cache()
    answers_payload = []

    for idx, item in enumerate(questions, start=1):
        task_id = item["task_id"]
        question_text = item["question"]
        file_name = item.get("file_name", "")

        if task_id in cache and cache[task_id] not in ("", "Unknown"):
            print(f"[{idx}/{len(questions)}] Using cached answer for {task_id}: {cache[task_id]}")
            answers_payload.append({"task_id": task_id, "submitted_answer": cache[task_id]})
            continue

        print(f"\n[{idx}/{len(questions)}] Running task {task_id}...")
        local_file = download_task_file(task_id, file_name)
        file_hint = (
            f"\nAttached file saved locally at: {local_file} (original name: {file_name})"
            if local_file
            else ""
        )
        prompt = f"{SYSTEM_FORMAT_RULES}\n\nQuestion: {question_text}{file_hint}"

        try:
            raw_output = agent.run(prompt)
            answer = clean_exact_answer(raw_output)
        except Exception as e:
            print(f"[Error] Task {task_id} failed: {e}")
            answer = "Unknown"

        print(f"-> Cleaned Answer: {answer}")
        cache[task_id] = answer
        save_cache(cache)
        answers_payload.append({"task_id": task_id, "submitted_answer": answer})
        time.sleep(3)

    print(f"\nSubmitting {len(answers_payload)} answers for '{USERNAME}'...")
    submit_resp = requests.post(
        f"{API_URL}/submit",
        json={
            "username": USERNAME,
            "agent_code": AGENT_CODE_URL,
            "answers": answers_payload,
        },
        timeout=60,
    )
    submit_resp.raise_for_status()
    result = submit_resp.json()

    print("\n" + "=" * 50)
    print(f"User: {result.get('username')}")
    print(f"Score: {result.get('score')}% ({result.get('correct_count')}/{result.get('total_attempted')})")
    print(f"Message: {result.get('message')}")
    print("=" * 50)


if __name__ == "__main__":
    main()
