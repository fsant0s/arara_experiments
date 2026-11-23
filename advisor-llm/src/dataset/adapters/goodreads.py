from html import unescape
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup


DATASET = "GOODREADS"
BASE_URL = "https://www.goodreads.com"
_POSITIVE_RATINGS = (
    "rated a book it was amazing",
    "rated a book really liked it",
    "rated a book liked it",
)
_TOPIC_URL = re.compile(r"/topic/show/(\d+)(?:-([\w-]+))?")
_USER_URL = re.compile(r"/user/show/(\d+)")
_FOLDER_URL = re.compile(r"/topic/group_folder/\d+")
_MESSAGE_ID = re.compile(r"^comment_\d+$")


def topic_id(url):
    match = _TOPIC_URL.search(url)
    if match is None:
        raise ValueError(f"Not a Goodreads topic URL: {url}")
    return match.group(1)


def topic_file_stem(url):
    """`<topic_id>-<slug>` from a canonical topic URL; the slug is Goodreads' normalized title."""
    match = _TOPIC_URL.search(url)
    if match is None or not match.group(2):
        raise ValueError(f"Goodreads topic URL has no slug: {url}")
    return f"{match.group(1)}-{match.group(2)}"


def _author_from_update(text):
    match = re.search(
        r"\bby (.+?)(?: \(Goodreads Author\))?(?: Want to Read| Read | ·|$)",
        text,
    )
    return match.group(1).strip() if match else "unknown"


def _collapse(text):
    return " ".join(text.split())


def positive_history_books(profile_id, profile):
    """Positively rated books from a saved Goodreads profile, as in the current panel."""
    books = []
    seen = set()
    for update in profile.get("recent_updates", []):
        text = update.get("text", "")
        title = update.get("book_title")
        if (
            not isinstance(title, str)
            or not title.strip()
            or not any(phrase in text for phrase in _POSITIVE_RATINGS)
        ):
            continue
        key = " ".join(title.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        books.append({
            "book_id": f"GOODREADS:{profile_id}:{len(books) + 1}",
            "title": title.strip(),
            "author": _author_from_update(text),
        })
    return books


def next_page_url(html):
    """Absolute URL of the "next »" pagination link of a folder or topic page."""
    link = BeautifulSoup(html, "html.parser").find("a", class_="next_page", href=True)
    return urljoin(BASE_URL, link["href"]) if link else None


def folder_topic_urls(html):
    """Topic URLs listed on one group folder page, in page order."""
    urls = []
    for row in BeautifulSoup(html, "html.parser").find_all("tr"):
        link = row.find("a", href=_TOPIC_URL)
        if link is None:
            continue
        url = urljoin(BASE_URL, link["href"].split("?")[0].split("#")[0])
        if url not in urls:
            urls.append(url)
    return urls


def merge_pages(first_html, later_htmls):
    """One document holding every message of a paginated topic.

    Messages of later pages are appended after the last message of page 1 and
    the pagination links are dropped.
    """
    if not later_htmls:
        return first_html
    soup = BeautifulSoup(first_html, "html.parser")
    last = soup.find_all("div", class_="comment", id=_MESSAGE_ID)[-1]
    for page in later_htmls:
        for message in BeautifulSoup(page, "html.parser").find_all("div", class_="comment", id=_MESSAGE_ID):
            last.insert_after(message)
            last = message
    for link in soup.find_all("a", class_="next_page"):
        link.decompose()
    return str(soup)


def topic_from_html(html):
    """Opening post of a Goodreads group topic page, in the legacy post shape."""
    soup = BeautifulSoup(html, "html.parser")
    canonical = soup.find("link", rel="canonical")
    url = (canonical.get("href") or "") if canonical else ""
    if not _TOPIC_URL.search(url):
        raise ValueError("Page has no Goodreads topic canonical URL")
    first = soup.find("div", class_="comment", id=_MESSAGE_ID)
    if first is None or first.find(id="comment_number_1") is None:
        raise ValueError(f"Page does not start with message 1: {url}")
    author = first.select_one("span.commentAuthor a[href]")
    user = _USER_URL.search(author["href"]) if author else None
    body = first.find("div", class_="mediumText")
    if user is None or body is None:
        raise ValueError(f"Opening post lacks author or body: {url}")
    for icon in body.find_all("a", class_="commenterIcon"):
        icon.decompose()
    for line_break in body.find_all("br"):
        line_break.replace_with(" ")
    date = first.select_one("div.brownBox div.right[title]")
    # The breadcrumb is "<folder link> > <topic title>"; a page without a folder
    # link keeps only the title there.
    crumb = soup.find("div", class_="bigText")
    folder = crumb.find("a", href=_FOLDER_URL) if crumb else None
    if folder is not None:
        trail = "".join(
            node.get_text() if hasattr(node, "get_text") else str(node)
            for node in folder.next_siblings
        )
    else:
        trail = crumb.get_text() if crumb else ""
    # Goodreads double-escapes emoji in the breadcrumb ("&#x1f64f;" as text).
    title = unescape(_collapse(trail)).lstrip(">").strip() or None
    return {
        "url": url.split("?")[0],
        "title": title,
        "folder_url": urljoin(BASE_URL, folder["href"]) if folder else None,
        "author": {
            "user_id": int(user.group(1)),
            "author": author.get_text(strip=True),
            "profile_url": urljoin(BASE_URL, author["href"]),
            "date": date["title"].strip() if date else None,
            "text": _collapse(body.get_text()),
        },
    }


def profile_from_html(html, user_id):
    """Public recent updates of a Goodreads profile page, in the legacy profile shape."""
    soup = BeautifulSoup(html, "html.parser")
    canonical = soup.find("link", rel="canonical")
    url = (canonical.get("href") or "") if canonical else ""
    match = _USER_URL.search(url)
    if match is None or match.group(1) != str(user_id):
        raise ValueError(f"Page is not the Goodreads profile of user {user_id}")
    updates = []
    for update in soup.find_all("div", class_="Updates"):
        book = update.find("a", class_="bookTitle", href=True)
        timestamp = update.find("a", class_="updatedTimestamp")
        updates.append({
            "text": _collapse(update.get_text(" ")),
            "timestamp": timestamp.get_text(strip=True) if timestamp else None,
            "book_title": book.get_text(" ", strip=True) if book else None,
            "book_url": urljoin(BASE_URL, book["href"]) if book else None,
        })
    return {"user_id": str(user_id), "profile_url": url, "recent_updates": updates}
