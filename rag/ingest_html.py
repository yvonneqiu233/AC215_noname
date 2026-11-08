
import requests
from bs4 import BeautifulSoup



def extract_html(url: str) -> dict:
    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "PawGuide-Academic-RAG/1.0"},
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup([
        "script", "style", "nav", "footer",
        "header", "aside", "form"
    ]):
        tag.decompose()

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.body
    )

    if main is None:
        raise ValueError(f"No article content found: {url}")

    title = (
        soup.title.get_text(" ", strip=True)
        if soup.title else url
    )

    text = main.get_text(separator="\n", strip=True)

    if len(text) < 200:
        raise ValueError(f"Insufficient content: {url}")

    return {
        "title": title,
        "text": text,
        "source": url,
        "source_type": "html",
    }

