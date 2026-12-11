
import requests
import xml.etree.ElementTree as ET
from urllib.parse import urlparse
from collections import deque
import json
from pathlib import Path

KEYWORDS = [
    "puppy", "puppies", "dog", "canine",
    "diarrhea", "vomiting", "nutrition",
    "vaccination", "vaccine", "parvovirus",
    "distemper", "parasite", "heartworm",
    "flea", "tick", "worm", "dental",
    "skin", "ear", "eye", "poison",
    "growth", "behavior", "feeding",
]

SITEMAPS = {
    "merck": "https://www.merckvetmanual.com/sitemap.xml",
}


def discover(sitemap_url, max_sitemaps=30):
    root_host = urlparse(sitemap_url).hostname
    pending = deque([sitemap_url])
    visited = set()
    article_urls = set()

    while pending and len(visited) < max_sitemaps:
        url = pending.popleft()

        if url in visited:
            continue

        if urlparse(url).hostname != root_host:
            continue

        visited.add(url)

        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            root = ET.fromstring(response.content)

            namespace = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
            locs = [
                node.text.strip()
                for node in root.findall(".//sm:loc", namespace)
                if node.text
            ]

            if root.tag.endswith("sitemapindex"):
                for loc in locs:
                    if urlparse(loc).hostname == root_host:
                        pending.append(loc)

            elif root.tag.endswith("urlset"):
                for loc in locs:
                    path = urlparse(loc).path.lower()

                    if any(word in path for word in KEYWORDS):
                        article_urls.add(loc)

        except (requests.RequestException, ET.ParseError) as e:
            print(f"Skipping {url}: {e}")

    return sorted(article_urls)


if __name__ == "__main__":
    results = {}

    for name, sitemap in SITEMAPS.items():
        urls = discover(sitemap)
        results[name] = urls
        print(f"{name}: {len(urls)} candidate URLs")

    with open(Path(__file__).parent / "candidate_sources.json", "w") as f:
        json.dump(results, f, indent=2)
