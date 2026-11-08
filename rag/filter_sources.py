
import json
from pathlib import Path
from urllib.parse import urlparse

BASE = Path(__file__).resolve().parent

with open(BASE / "candidate_sources.json", encoding="utf-8") as f:
    candidates = json.load(f)

merck_urls = candidates.get("merck", [])

dog_urls = sorted({
    url.split("#")[0].split("?")[0].rstrip("/")
    for url in merck_urls
    if urlparse(url).hostname in {
        "www.merckvetmanual.com",
        "merckvetmanual.com"
    }
    and urlparse(url).path.startswith("/dog-owners/")
})

sources = [
    {
        "id": f"merck_{i:04d}",
        "url": url,
        "publisher": "Merck Veterinary Manual",
        "category": "dog_health",
        "approved": False
    }
    for i, url in enumerate(dog_urls, start=1)
]

output = BASE / "merck_dog_sources.json"
output.write_text(
    json.dumps({"sources": sources}, indent=2),
    encoding="utf-8"
)

print(f"Total Merck URLs: {len(merck_urls)}")
print(f"Dog Owners URLs: {len(dog_urls)}")
print(f"Saved: {output}")
