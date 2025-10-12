import os
import requests


DEBUG = False
HEADS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36"
}


def parse_title(file_path):
    titles = {}
    ctg = None

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # category line
            if line.startswith("---") and line.endswith("---"):
                ctg = line.strip("- ")
                titles[ctg] = []
            else:
                # title line
                if ctg is None:
                    raise ValueError("Category is NULL.")
                titles[ctg].append(line)

    return titles

def fetch_sections(title, lang="en"):
    url = f"https://{lang}.wikipedia.org/w/api.php"
    params = {
        "action": "parse",
        "page": title,
        "prop": "sections|text",
        "format": "json"
    }
    r = requests.get(url, params=params, headers=HEADS, timeout=10)
    r.raise_for_status()
    return r.json()

def save_sections(ctg, title, data, lang="en", outdir="../../courses/WIKI/"):
    sections = data.get("parse", {}).get("sections", [])

    if not sections:
        print(f"No sections found for {title}")
        return

    folder = os.path.join(outdir, lang, ctg, title)
    os.makedirs(folder, exist_ok=True)

    # Discard after "See also"
    valid_sections = []
    for sec in sections:
        if sec["line"] in ("See also", "같이 보기"):
            break
        valid_sections.append(sec)

    # Save by parent section
    for sec in valid_sections:
        if int(sec["toclevel"]) != 1:
            continue

        sec_index = sec["index"]
        sec_title = sec["line"].replace("/", "-")

        # API request: from parent section to subsection
        url = f"https://{lang}.wikipedia.org/w/api.php"
        params = {
            "action": "parse",
            "page": title,
            "prop": "wikitext",
            "section": sec_index,
            "format": "json"
        }
        r = requests.get(url, params=params, headers=HEADS, timeout=10)
        r.raise_for_status()
        sec_data = r.json()
        wikitext = sec_data.get("parse", {}).get("wikitext", {}).get("*", "")

        filename = os.path.join(folder, f"{sec_title}.txt")
        with open(filename, "w", encoding="utf-8") as f:
            f.write(wikitext)

        print(f"Saved to {filename}")
        
        
if __name__ == "__main__":
    for lang in ["en", "ko"]:
        file_path = f"titles_{lang}.txt"
        if not os.path.exists(file_path):
            print(f"{file_path} not found, skipping {lang}")
            continue

        titles = parse_title(file_path)

        for ctg, items in titles.items():
            run_items = items[:1] if DEBUG else items
            for item in run_items:
                try:
                    print(f"Processing {item} ...")
                    data = fetch_sections(item, lang=lang)
                    save_sections(ctg, item, data, lang=lang)
                except Exception as e:
                    print(f"Failed {item}: {e}")