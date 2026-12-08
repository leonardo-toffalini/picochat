import os
import wikipediaapi

wiki_wiki = wikipediaapi.Wikipedia(
    user_agent="PicoChat (merlin@example.com)",
    language="en",
    extract_format=wikipediaapi.ExtractFormat.WIKI,
)


def get_pages_for_category(cat, output_path="results", level=0, max_level=1):
    for c in cat.categorymembers.values():
        if c.ns == wikipediaapi.Namespace.CATEGORY and level < max_level:
            get_pages_for_category(
                c, output_path=output_path, level=level + 1, max_level=max_level
            )
        else:
            if c.title.startswith("Category:"):
                continue
            title = c.title.replace("/", "-")  # sanitize the title a little
            print("Processing: ", title, " " * 50, end="\r")
            try:
                with open(os.path.join(output_path, f"{title}.md"), "w") as f:
                    f.write(c.title + "\n")
                    f.write(c.text)
            except FileNotFoundError:
                print("You probably forgot to create the output path: ", output_path)
                return
            except:  # noqa: E722
                pass


def main():
    cat = wiki_wiki.page("Category:History of Hungary")
    get_pages_for_category(cat, output_path="results3", max_level=2)


if __name__ == "__main__":
    main()
