import os

import wikipediaapi

wiki_wiki = wikipediaapi.Wikipedia(
    user_agent="PicoChat (merlin@example.com)",
    language="en",
    extract_format=wikipediaapi.ExtractFormat.WIKI,
)

# the navigation box at the bottom of "History of Hungary": a human-curated list of the topic's key articles
NAVBOX = "Template:History of Hungary"
OUTPUT_PATH = "data/sections"
# reference/navigation sections with no history content
SKIP_SECTIONS = {
    "See also",
    "Notes",
    "References",
    "Sources",
    "Further reading",
    "External links",
    "Bibliography",
    "Citations",
    "Footnotes",
}
# sections shorter than this are merged into the previous section
MIN_SECTION_CHARS = 300
# broad articles where only one top-level section is on topic: article title -> section to keep
# (the "Hungary" country article also covers geography, economy, cuisine, sport, ...)
KEEP_ONLY_SECTION = {"Hungary": "History"}


def iter_sections(sections, path):
    for s in sections:
        if s.title in SKIP_SECTIONS:
            continue
        yield path + [s.title], s.text.strip()
        yield from iter_sections(s.sections, path + [s.title])


def split_into_sections(page):
    """Return [(heading path, text)], with the intro first and short sections merged backwards."""
    keep = KEEP_ONLY_SECTION.get(page.title)
    if keep:
        chunks = []  # the intro of a broad article is off topic too
        sections = [s for s in page.sections if s.title == keep]
    else:
        chunks = [([page.title], page.summary.strip())]
        sections = page.sections
    chunks += iter_sections(sections, [page.title])
    merged = []
    for path, text in chunks:
        if not text:  # heading-only section; its subsections carry the content
            continue
        if merged and len(text) < MIN_SECTION_CHARS:
            merged[-1][1] += f"\n\n{path[-1]}\n{text}"
        else:
            merged.append([path, text])
    return merged


def save_article_sections(page, output_path):
    title = page.title.replace("/", "-")  # sanitize the title a little
    for i, (path, text) in enumerate(split_into_sections(page)):
        # the heading path gives the model context, since instructions must stand alone
        with open(os.path.join(output_path, f"{title}__{i:02d}.md"), "w") as f:
            f.write(" > ".join(path) + "\n")
            f.write(text)


def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    articles = [
        p
        for p in wiki_wiki.page(NAVBOX).links.values()
        if p.ns == wikipediaapi.Namespace.MAIN
    ]
    for page in articles:
        print("Processing: ", page.title, " " * 50, end="\r")
        try:
            save_article_sections(page, OUTPUT_PATH)
        # OSError covers file errors and requests' network errors (RequestException subclasses it)
        except OSError as e:
            print(f"\nFailed to save {page.title!r}: {e}")
    print(f"\nSaved {len(os.listdir(OUTPUT_PATH))} sections to {OUTPUT_PATH}/")


if __name__ == "__main__":
    main()
