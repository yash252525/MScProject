# /vaccinations/
# /tests-and-treatments/
import requests
from bs4 import BeautifulSoup
import time
import json

BASE_URL = "https://www.nhs.uk"


def get_all_links_by_target(targets):
    response = requests.get(f"{BASE_URL}/{targets[0]}/")
    soup = BeautifulSoup(response.text, 'html.parser')
    links = soup.find_all('a')

    result_links = set()

    for link in links:
        href = link.get('href')
        if (
            href
            and any(href.startswith(f"/{t}/") for t in targets)
            and not any(href.startswith(f"/{t}/#") for t in targets)
            and 'see-' not in href.lower()
            and href.count('/') >= 2
        ):
            full_url = BASE_URL + href.rstrip('/')
            result_links.add(full_url)

    return sorted(result_links)

# Extract subpage links from each condition/symptom page
def get_subpage_links(condition_url):
    try:
        res = requests.get(condition_url)
        soup = BeautifulSoup(res.text, 'html.parser')

        sub_links = soup.select('nav.nhsuk-contents-list a.nhsuk-contents-list__link')
        links = []
        for link in sub_links:
            title = link.get_text(strip=True)
            href = link.get('href')
            if href:
                full_url = BASE_URL + href if href.startswith("/") else href
                links.append((title, full_url))

        return links
    except Exception as e:
        print(f"Error while getting subpage links from {condition_url}: {e}")
        return []

# Scrape content from a given page URL
def scrape_page(url):
    try:
        res = requests.get(url)
        soup = BeautifulSoup(res.text, 'html.parser')

        paras = [p.get_text(strip=True) for p in soup.find_all('p')]
        items = [li.get_text(strip=True) for li in soup.find_all('li')]

        return paras + items
    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return []

# Main scraping logic
def scrape_all_sections(targets):
    all_data = {}

    condition_links = get_all_links_by_target(targets)
    print(f"\n Total pages found: {len(condition_links)}")

    for idx, cond_url in enumerate(condition_links, 1):
        cond_name = cond_url.rstrip('/').split('/')[-1]
        print(f"\n({idx}/{len(condition_links)}) Scraping: {cond_name} ({cond_url})")

        all_data[cond_name] = {}

        subpages = get_subpage_links(cond_url)

        if subpages:
            for title, sub_url in subpages:
            #   print(f"Subpage: {title} -> {sub_url}")
                content = scrape_page(sub_url)
                all_data[cond_name][title] = content
                time.sleep(0.5)
        else:
           # print(f"No subpages found, scraping main page")
            content = scrape_page(cond_url)
            all_data[cond_name]["Main"] = content
            time.sleep(0.5)

    return all_data

# Run the script and save results to JSON
if __name__ == "__main__":
    targets = ["tests-and-treatments","vaccinations"]
    result = scrape_all_sections(targets)

    with open("../data/datasets/nhs_scraped_test_and_treatments.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\nScraping completed.")