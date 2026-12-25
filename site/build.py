"""Build the public page from local release metadata, with no network calls."""
import argparse
import datetime
import json
from pathlib import Path
import re
import shutil
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = "https://chernistry.github.io/coactivity/"
CONTENT_DATE = "2026-12-25"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.targets = []
        self.headings = 0
        self.canonicals = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            if attrs["id"] in self.ids:
                raise ValueError("Duplicate page id: " + attrs["id"])
            self.ids.add(attrs["id"])
        if tag == "h1":
            self.headings += 1
        if tag == "a" and attrs.get("href", "").startswith("#"):
            self.targets.append(attrs["href"][1:])
        if tag == "link" and attrs.get("rel") == "canonical":
            self.canonicals.append(attrs.get("href"))
        if tag == "script" and attrs.get("type") != "application/ld+json":
            raise ValueError("The static page must not run application scripts")


def build(output):
    versions = re.findall(r'^version = "([0-9]+\.[0-9]+\.[0-9]+)"$',
                          (ROOT / "pyproject.toml").read_text(), re.M)
    if len(versions) != 1:
        raise ValueError("Expected one canonical package version")
    version = versions[0]
    date = datetime.date.fromisoformat(CONTENT_DATE)
    source = (ROOT / "site/index.html").read_text()
    html = source.replace("{{VERSION}}", version).replace("{{CONTENT_DATE}}", CONTENT_DATE)
    html = html.replace("{{DISPLAY_DATE}}", date.strftime("%d %B %Y").lstrip("0"))
    if "{{" in html:
        raise ValueError("Unresolved template field")
    page = Page()
    page.feed(html)
    if page.headings != 1 or page.canonicals != [CANONICAL]:
        raise ValueError("Invalid heading or canonical URL")
    if not set(page.targets) <= page.ids:
        raise ValueError("Broken section link")
    graph = re.search(r'<script type="application/ld\+json">(.*?)</script>', html, re.S)
    if not graph or json.loads(graph.group(1))["version"] != version:
        raise ValueError("Structured metadata must match the release")
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(html)
    shutil.copyfile(ROOT / "site/styles.css", output / "styles.css")
    (output / ".nojekyll").write_text("")
    (output / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        f'<url><loc>{CANONICAL}</loc><lastmod>{CONTENT_DATE}</lastmod></url></urlset>\n')
    (output / "llms.txt").write_text(
        "# Coactivity\n\nRecurring patterns in event data, temporal networks and reproducible statistical tests.\n\n"
        f"- [Product page]({CANONICAL})\n"
        "- [Source and installation](https://github.com/chernistry/coactivity)\n"
        "- [Event walkthrough](https://github.com/chernistry/coactivity/blob/main/docs/event-walkthrough.md)\n"
        "- [Research and limitations](https://github.com/chernistry/coactivity/blob/main/research/README.md)\n\n"
        "Patterns do not establish cause or intent. Forecast methods are experimental.\n")
    (output / "build.json").write_text(json.dumps({
        "version": version, "content_date": CONTENT_DATE, "canonical": CANONICAL
    }, sort_keys=True) + "\n")
    print(f"Built {version}: {output} (local inputs only)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output.resolve())
