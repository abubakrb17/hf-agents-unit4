import base64
import io
import json
import mimetypes
import os
import re
import time
import litellm
import requests
from huggingface_hub import hf_hub_download
from markdownify import markdownify as md
from pypdf import PdfReader
from smolagents import CodeAgent, LiteLLMModel, tool

API_URL = "https://agents-course-unit4-scoring.hf.space"
USERNAME = "abubakrb17"
AGENT_CODE_URL = "https://github.com/abubakrb17/hf-agents-unit4"
CACHE_FILE = "gaia_answers_cache.json"
FILES_DIR = "gaia_files"
USER_AGENT = "HFAgentsCourseBot/1.0 (https://github.com/abubakrb17/hf-agents-unit4)"

SYSTEM_FORMAT_RULES = """You are a precise analytical assistant solving GAIA benchmark tasks.
Rules for your execution and final_answer() call:
1. Write ONLY ONE ```python code block per turn, then wait for its execution output before proceeding. Never write 'Thought:' inside a code block.
2. Tool strategy when a local file path is provided:
   - Images (.png, .jpg, .webp): call analyze_image(file_path, question) to extract the exact board/diagram details, then verify with Python if needed.
   - Audio (.mp3, .wav, .m4a): call analyze_audio(file_path, question) to get a verbatim transcript and exact answer.
   - Spreadsheets (.xlsx, .xls): inspect sheet names and columns with pandas/openpyxl in Python.
   - Code or text (.py, .txt, .csv, .json): call read_text_file(file_path) (do NOT call built-in open() directly, as it is restricted).
   - PDFs (.pdf): inspect with pypdf.PdfReader(file_path) in Python.
3. Tool strategy for web & Wikipedia tasks:
   - YouTube URLs: call watch_youtube_video(youtube_url, question).
   - Wikipedia articles, project pages, or categories: call search_wikipedia(query, lang="en") and fetch_webpage(url, keyword="").
   - General web pages or academic papers: call web_search(query), fetch_webpage(url, keyword=""), or read_pdf_url(url).
4. Return ONLY the exact requested value in final_answer()—no code blocks, no full sentences, no explanations, and NEVER write the words 'FINAL ANSWER'.
5. If the answer is a number, follow any rounding or unit instructions strictly; otherwise write plain digits without commas unless requested.
6. If the answer is a comma-separated list, follow the exact ordering and capitalization requested (e.g., 'apple, banana, cherry').
"""


def _gemini_generate(parts: list[dict], use_search: bool = False, timeout: int = 90) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "Error: GEMINI_API_KEY is not set."

    payload: dict = {"contents": [{"parts": parts}]}
    if use_search:
        payload["tools"] = [{"google_search": {}}]

    last_err = "Unknown error"
    for model_name in ("gemini-3.5-flash-lite", "gemini-flash-latest"):
        for attempt in range(3):
            time.sleep(4.2)
            try:
                resp = requests.post(
                    f"[https://generativelanguage.googleapis.com/v1beta/models/](https://generativelanguage.googleapis.com/v1beta/models/){model_name}:generateContent",
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=payload,
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    cand = data["candidates"][0]
                    text = "\n".join(
                        p.get("text", "")
                        for p in cand.get("content", {}).get("parts", [])
                        if "text" in p
                    ).strip()
                    chunks = cand.get("groundingMetadata", {}).get("groundingChunks", [])
                    urls = [c["web"]["uri"] for c in chunks if "web" in c and "uri" in c["web"]]
                    if urls:
                        text += "\n\nSources:\n" + "\n".join(dict.fromkeys(urls[:5]))
                    return text
                last_err = resp.text[:300]
                if resp.status_code in (429, 503):
                    wait = 45 if resp.status_code == 429 else 10
                    print(f"[Gemini API {resp.status_code}] Waiting {wait}s before retry...")
                    time.sleep(wait)
                    continue
                break
            except Exception as e:
                last_err = str(e)
                time.sleep(3)
    return f"Gemini API error: {last_err}"


@tool
def read_text_file(file_path: str) -> str:
    """Reads and returns the full text content of a local file (.py, .txt, .csv, .json, .md).

    Args:
        file_path: Path to the local file to read.
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()[:30000]
    except Exception as e:
        return f"Error reading {file_path}: {e}"


@tool
def analyze_image(file_path: str, question: str) -> str:
    """Analyzes a local image file (.png, .jpg, .webp) with vision AI to answer a detailed question.

    Args:
        file_path: Path to the local image file.
        question: Specific question about the image contents (e.g., chess pieces on every square, text, numbers).
    """
    try:
        mime_type = mimetypes.guess_type(file_path)[0] or "image/png"
        with open(file_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return _gemini_generate(
            [
                {"inline_data": {"mime_type": mime_type, "data": b64}},
                {"text": question},
            ]
        )
    except Exception as e:
        return f"Error analyzing image {file_path}: {e}"


@tool
def analyze_audio(file_path: str, question: str) -> str:
    """Listens to a local audio file (.mp3, .wav, .m4a), transcribes every spoken word verbatim, and answers the question.

    Args:
        file_path: Path to the local audio file.
        question: Specific question about what is spoken in the audio recording.
    """
    try:
        mime_type = mimetypes.guess_type(file_path)[0] or "audio/mp3"
        with open(file_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        prompt = (
            "First provide a complete, word-for-word verbatim transcript of the entire audio recording. "
            f"Then carefully answer this question based on the transcript:\n{question}"
        )
        return _gemini_generate(
            [
                {"inline_data": {"mime_type": mime_type, "data": b64}},
                {"text": prompt},
            ]
        )
    except Exception as e:
        return f"Error analyzing audio {file_path}: {e}"


@tool
def web_search(query: str) -> str:
    """Searches the web using Google Search and returns grounded facts and source URLs.

    Args:
        query: Search keywords or question to look up on the web.
    """
    return _gemini_generate(
        [
            {
                "text": f"Search the web and provide exact factual details, names, numbers, dates, and URLs for: {query}"
            }
        ],
        use_search=True,
        timeout=45,
    )


@tool
def fetch_webpage(url: str, keyword: str = "") -> str:
    """Fetches a webpage or API URL with a compliant User-Agent header and returns clean text/markdown.
    If keyword is provided on a long page, returns sections matching that keyword instead of truncating at the top.

    Args:
        url: The full http or https URL to fetch.
        keyword: Optional keyword or section name to jump to on long pages (e.g., 'Participating', '1977', 'Exercises').
    """
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=25)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if "json" in content_type or "text/plain" in content_type:
            text = resp.text
        else:
            text = md(resp.text, heading_style="ATX")
            text = re.sub(r"\n{3,}", "\n\n", text).strip()

        if keyword:
            matches = [m.start() for m in re.finditer(re.escape(keyword), text, re.IGNORECASE)]
            if matches:
                windows = []
                last_end = -1
                for pos in matches[:6]:
                    start = max(0, pos - 1200)
                    end = min(len(text), pos + 3500)
                    if start < last_end:
                        start = last_end
                    if start < end:
                        windows.append(text[start:end])
                        last_end = end
                return "\n\n[...]\n\n".join(windows)[:28000]
        return text[:28000]
    except Exception as e:
        return f"Error fetching {url}: {e}"


@tool
def read_pdf_url(url: str, keyword: str = "") -> str:
    """Downloads a PDF from a URL (such as an arXiv paper) and extracts its text.

    Args:
        url: Direct URL to a PDF file.
        keyword: Optional keyword to filter relevant pages/sections (e.g., 'NASA', 'grant', 'Arendt').
    """
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        resp.raise_for_status()
        reader = PdfReader(io.BytesIO(resp.content))
        pages_text = [f"--- Page {i + 1} ---\n{page.extract_text() or ''}" for i, page in enumerate(reader.pages)]
        full_text = "\n\n".join(pages_text)
        if keyword:
            matches = [m.start() for m in re.finditer(re.escape(keyword), full_text, re.IGNORECASE)]
            if matches:
                return "\n\n[...]\n\n".join(
                    full_text[max(0, p - 1000): min(len(full_text), p + 2500)] for p in matches[:5]
                )[:25000]
        return full_text[:25000]
    except Exception as e:
        return f"Error reading PDF at {url}: {e}"


@tool
def search_wikipedia(query: str, lang: str = "en") -> str:
    """Searches Wikipedia articles, project pages, and categories via the MediaWiki API.

    Args:
        query: Search keywords or page title to look up on Wikipedia.
        lang: Two-letter Wikipedia language code such as 'en', 'pl', or 'ja'. Defaults to 'en'.
    """
    try:
        resp = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srnamespace": "0|4|14",
                "srlimit": 6,
                "format": "json",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        resp.raise_for_status()
        hits = resp.json().get("query", {}).get("search", [])
        if not hits:
            return f"No {lang}.wikipedia.org results found for '{query}'."
        lines = []
        for h in hits:
            title = h["title"]
            page_url = f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"
            snippet = re.sub(r"<[^>]+>", "", h.get("snippet", ""))
            lines.append(f"- {title} ({page_url}): {snippet}")
        return "\n".join(lines)
    except Exception as e:
        return f"Wikipedia search error: {e}"


@tool
def watch_youtube_video(youtube_url: str, question: str) -> str:
    """Analyzes a public YouTube video's visual frames and audio track to answer a specific question.

    Args:
        youtube_url: The full YouTube video URL (e.g., [https://www.youtube.com/watch?v=](https://www.youtube.com/watch?v=)...).
        question: What to inspect, count, or transcribe in the video.
    """
    return _gemini_generate(
        [
            {"file_data": {"file_uri": youtube_url}},
            {"text": question},
        ]
    )


def clean_exact_answer(raw_answer: object, question: str = "", model_id: str = "", api_key: str = "") -> str:
    text = str(raw_answer).strip()

    if ("```" in text or "\n" in text) and model_id and api_key:
        try:
            time.sleep(4.2)
            resp = litellm.completion(
                model=model_id,
                api_key=api_key,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Extract ONLY the final concise exact-match answer from the agent trace below. "
                            "Output nothing else—no code, no explanation, no quotes, no 'FINAL ANSWER'.\n\n"
                            f"Question: {question}\n\nAgent output:\n{text}"
                        ),
                    }
                ],
                max_tokens=100,
            )
            text = resp.choices[0].message.content.strip()
        except Exception:
            pass

    text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text).strip()
    text = re.sub(r"^(final\s*answer\s*[:\-]?\s*)", "", text, flags=re.IGNORECASE).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    if text.endswith(".") and not re.match(r"^[A-Z]\.$", text):
        text = text[:-1].strip()
    return text


def is_valid_cached_answer(val: str) -> bool:
    return (
        bool(val)
        and val != "Unknown"
        and "```" not in val
        and "\n" not in val
        and not val.lstrip().startswith("#")
        and "Calling tools:" not in val
    )


def download_task_file(task_id: str, file_name: str) -> str | None:
    if not file_name:
        return None
    os.makedirs(FILES_DIR, exist_ok=True)
    base_name = os.path.basename(file_name)
    local_path = os.path.join(FILES_DIR, f"{task_id}_{base_name}")
    if os.path.exists(local_path):
        return local_path

    # 1. Try the Unit 4 scoring Space endpoint first
    try:
        resp = requests.get(f"{API_URL}/files/{task_id}", timeout=20)
        if resp.status_code == 200:
            with open(local_path, "wb") as f:
                f.write(resp.content)
            return local_path
    except Exception:
        pass

    # 2. Fall back directly to gaia-benchmark/GAIA on Hugging Face Hub
    hf_token = os.getenv("HF_TOKEN", "").strip() or None
    for split_dir in ("2023/validation", "2023/test"):
        try:
            cached_path = hf_hub_download(
                repo_id="gaia-benchmark/GAIA",
                filename=f"{split_dir}/{base_name}",
                repo_type="dataset",
                token=hf_token,
            )
            with open(cached_path, "rb") as src, open(local_path, "wb") as dst:
                dst.write(src.read())
            print(f"[Info] Downloaded {base_name} from gaia-benchmark/GAIA ({split_dir}).")
            return local_path
        except Exception as e:
            last_hf_err = e

    print(f"[Warning] Could not fetch {base_name} from API or HF Hub: {locals().get('last_hf_err')}")
    return None


def load_cache() -> dict[str, str]:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict[str, str]) -> None:
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


class ThrottledLiteLLMModel(LiteLLMModel):
    def generate(self, messages, **kwargs):
        time.sleep(4.2)
        for attempt in range(4):
            try:
                return super().generate(messages, **kwargs)
            except Exception as e:
                err = str(e)
                if "429" in err or "RESOURCE_EXHAUSTED" in err or "503" in err:
                    wait = 45 if ("429" in err or "RESOURCE_EXHAUSTED" in err) else 10
                    print(f"[RateLimit/503] Waiting {wait}s before retry ({attempt + 1}/4)...")
                    time.sleep(wait)
                else:
                    raise
        return super().generate(messages, **kwargs)


def build_model() -> tuple[LiteLLMModel, str, str]:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY before running.")

    candidates = [
        ("gemini/gemini-3.5-flash-lite", ["gemini/gemini-flash-latest"]),
        ("gemini/gemini-flash-latest", []),
    ]

    last_err = None
    for model_id, fallbacks in candidates:
        try:
            print(f"Testing model {model_id}...")
            litellm.completion(
                model=model_id,
                messages=[{"role": "user", "content": "Reply with OK"}],
                api_key=key,
                max_tokens=5,
            )
            print(f"Connected successfully using {model_id}!")
            return (
                ThrottledLiteLLMModel(
                    model_id=model_id,
                    api_key=key,
                    num_retries=2,
                    fallbacks=fallbacks,
                ),
                model_id,
                key,
            )
        except Exception as e:
            print(f"  -> {model_id} failed: {e}")
            last_err = e

    raise RuntimeError(f"No candidate model succeeded. Last error: {last_err}")


def build_agent(model: LiteLLMModel) -> CodeAgent:
    return CodeAgent(
        tools=[
            read_text_file,
            analyze_image,
            analyze_audio,
            search_wikipedia,
            web_search,
            fetch_webpage,
            read_pdf_url,
            watch_youtube_video,
        ],
        model=model,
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
        planning_interval=4,
        max_steps=12,
    )


def main() -> None:
    model, model_id, api_key = build_model()
    agent = build_agent(model)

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

        if task_id in cache and is_valid_cached_answer(cache[task_id]):
            print(f"[{idx}/{len(questions)}] Using cached answer for {task_id}: {cache[task_id]}")
            answers_payload.append({"task_id": task_id, "submitted_answer": cache[task_id]})
            continue

        print(f"\n[{idx}/{len(questions)}] Running task {task_id}...")
        local_file = download_task_file(task_id, file_name)
        if local_file:
            file_hint = f"\nAttached file saved locally at: {local_file} (original name: {file_name})"
        elif file_name:
            file_hint = f"\nNote: Attached file '{file_name}' could not be downloaded."
        else:
            file_hint = ""

        prompt = f"{SYSTEM_FORMAT_RULES}\n\nQuestion: {question_text}{file_hint}"

        try:
            raw_output = agent.run(prompt)
            answer = clean_exact_answer(raw_output, question_text, model_id, api_key)
        except Exception as e:
            print(f"[Error] Task {task_id} failed: {e}")
            answer = "Unknown"

        print(f"-> Cleaned Answer: {answer}")
        cache[task_id] = answer
        save_cache(cache)
        answers_payload.append({"task_id": task_id, "submitted_answer": answer})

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
