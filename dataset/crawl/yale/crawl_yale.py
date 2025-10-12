# -*- coding: utf-8 -*-

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from urllib.parse import urljoin, urlparse
import requests
from bs4 import BeautifulSoup
import re, time, sys
from pathlib import Path

BASE = "https://oyc.yale.edu"

# Clean transcript text
def clean_transcript_text(text: str) -> str:
    text = re.sub(r"\[\d{2}:\d{2}:\d{2}\]", "", text)
    text = re.sub(r"\[end of transcript\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"Back to Top", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# Simple GET → soup
def get_soup(url, timeout=12):
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return BeautifulSoup(r.text, "html.parser")

# URL check
def is_url(s: str) -> bool:
    try:
        u = urlparse(s.strip())
        return u.scheme in ("http", "https")
    except Exception:
        return False

# Collect lecture links via Selenium (keep original logic)
def get_lecture_links_with_selenium(course_title_or_url: str, headless: bool = False):
    options = webdriver.ChromeOptions()
    if headless:
        options.add_argument("--headless=new")
    driver = webdriver.Chrome(options=options)
    wait = WebDriverWait(driver, 12)
    try:
        if is_url(course_title_or_url):
            driver.get(course_title_or_url)
        else:
            driver.get(f"{BASE}/courses")
            wait.until(EC.element_to_be_clickable((By.LINK_TEXT, course_title_or_url))).click()
        wait.until(EC.element_to_be_clickable((By.LINK_TEXT, "SESSIONS"))).click()
        tab = wait.until(EC.visibility_of_element_located((By.ID, "quicktabs-tabpage-course_quicktabs-2")))
        anchors = tab.find_elements(By.CSS_SELECTOR, "td.views-field-title a, td.views-field-field-session-display-title a")
        lecture_urls = [urljoin(BASE, a.get_attribute("href")) for a in anchors]
        try:
            course_name = driver.find_element(By.CSS_SELECTOR, "h1.page-title, h1").text.strip()
        except Exception:
            course_name = course_title_or_url if not is_url(course_title_or_url) else driver.title.strip()
        return course_name, lecture_urls
    finally:
        driver.quit()

# Extract transcript text from a lecture page
def extract_inline_or_transcript(lecture_url: str, timeout: int = 12) -> str:
    soup = get_soup(lecture_url, timeout=timeout)
    node = soup.select_one("#inline_content")
    if node and node.get_text(strip=True):
        return node.get_text(separator="\n", strip=True)
    html_link = None
    for a in soup.select("#block-yale-oyc-views-block-session-course-media-block-1 a"):
        if a.get_text(strip=True).lower() == "html":
            html_link = a
            break
    if html_link and html_link.get("href"):
        t_url = urljoin(BASE, html_link["href"])
        soup2 = get_soup(t_url, timeout=timeout)
        for css in [
            "#transcript",
            "article .field--name-body .field__item",
            ".region-content .field-name-body .field-item",
            "#content .field--name-body",
            "#main-content",
            "article",
        ]:
            el = soup2.select_one(css)
            if el and el.get_text(strip=True):
                return el.get_text(separator="\n", strip=True)
    raise RuntimeError(f"Cannot find transcript body: {lecture_url}")

# Process one course
def scrape_single_course(course_title_or_url: str, base_dir="transcripts", headless=False, max_retries=2, pause=0.5):
    safe_course = re.sub(r"[\\/:*?\"<>|]+", "_", course_title_or_url).strip()
    print(f"\n[COURSE] {course_title_or_url}")
    course_name, lecture_urls = get_lecture_links_with_selenium(course_title_or_url, headless=headless)
    course_folder = re.sub(r"[\\/:*?\"<>|]+", "_", course_name).strip() or safe_course
    out_dir = Path(base_dir) / course_folder
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] {course_folder}: lectures found = {len(lecture_urls)}")
    for idx, url in enumerate(lecture_urls, 1):
        fname = out_dir / f"Lecture{idx}.txt"
        if fname.exists():
            print(f"[SKIP] ({idx}/{len(lecture_urls)}) {fname.name} exists")
            continue
        for attempt in range(1, max_retries + 2):
            try:
                raw = extract_inline_or_transcript(url)
                cleaned = clean_transcript_text(raw)
                fname.write_text(cleaned, encoding="utf-8")
                print(f"[OK]   ({idx}/{len(lecture_urls)}) saved → {fname.name}")
                break
            except Exception as e:
                if attempt <= max_retries:
                    print(f"[RETRY {attempt}] ({idx}) {e}")
                    time.sleep(1.0)
                    continue
                else:
                    print(f"[FAIL] ({idx}) {url} -> {e}")
        time.sleep(pause)

# Iterate courses from file
def scrape_courses_from_file(courses_file="courses.txt", base_dir="transcripts", headless=False):
    path = Path(courses_file)
    if not path.exists():
        print(f"[ERR] courses file not found: {courses_file}")
        sys.exit(1)
    raw_lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    courses = []
    for ln in raw_lines:
        if not ln or ln.startswith("#"):
            continue
        if ln not in courses:
            courses.append(ln)
    print(f"[INFO] total courses = {len(courses)}")
    for i, course in enumerate(courses, 1):
        print(f"\n===== {i}/{len(courses)} =====")
        try:
            scrape_single_course(course, base_dir=base_dir, headless=headless)
        except Exception as e:
            print(f"[WARN] course failed: {course} -> {e}")

if __name__ == "__main__":
    scrape_courses_from_file(
        courses_file="courses.txt",
        base_dir="../../courses/Yale",
        headless=False
    )
