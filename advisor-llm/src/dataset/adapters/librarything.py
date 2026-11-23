import re
import unicodedata

from bs4 import BeautifulSoup


DATASET = "LIBRARYTHING"
BASE_URL = "https://www.librarything.com"
GROUP_URL = "https://www.librarything.com/ngroups/23175/Book-Recommendations-Requests"
# Keeps file names readable and far below the 255-byte file-system limit.
_MAX_SLUG = 80


def title_slug(title):
    ascii_title = unicodedata.normalize("NFKD", title or "").encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")
    return slug[:_MAX_SLUG].rstrip("-") or "topic"


def topic_file_stem(post):
    """`<topic_id>-<normalized title>`; LibraryThing topic URLs carry no slug."""
    return f"{post['topic_id']}-{title_slug(post['title'])}"


def first_post(html):
    """Opening post of a saved LibraryThing Talk topic page."""
    soup = BeautifulSoup(html, "html.parser")
    header = soup.select_one("section#msgs h3.firstmsg")
    if header is None:
        raise ValueError("Page is not a LibraryThing Talk topic (no first message)")
    link = header.find("a", href=re.compile(r"^/topic/\d+"))
    profile = header.find("a", href=re.compile(r"^/profile/"))
    date = header.find("div", class_="mi")
    body = header.find_next_sibling("div", class_="mT")
    if link is None or profile is None or body is None:
        raise ValueError("Topic page first message is incomplete")
    for actions in body.find_all("div", class_=["ed", "f"]):
        actions.decompose()
    for line_break in body.find_all("br"):
        line_break.replace_with(" ")
    topic_id = re.match(r"^/topic/(\d+)", link["href"]).group(1)
    parts = [part.strip() for part in (soup.title.get_text(" ", strip=True) if soup.title else "").split(" | ")]
    return {
        "topic_id": topic_id,
        "url": f"{BASE_URL}/topic/{topic_id}",
        "title": parts[0] or None,
        "group": parts[1] if len(parts) > 2 else None,
        "author": profile.get_text(strip=True),
        "date": date.get_text(" ", strip=True) if date else None,
        "text": " ".join(body.get_text().split()),
    }
