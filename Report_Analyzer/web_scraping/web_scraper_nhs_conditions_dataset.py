######
# from bs4 import BeautifulSoup
# import requests
#
# base_url = "https://www.nhs.uk"
# main_url = f"{base_url}/conditions/acne/"
#
#
# response = requests.get(main_url)
# soup = BeautifulSoup(response.text, 'html.parser')
#
#
# sub_links = soup.select('nav.nhsuk-contents-list a.nhsuk-contents-list__link')
#
#
# pages = {}
# for link in sub_links:
#     page_name = link.get_text(strip=True)
#     href = link['href']
#     full_url = base_url + href
#     pages[page_name] = full_url
#     print(f"{page_name}: {full_url}")
#
# Visit each subpage and extract paragraphs
# for name, url in pages.items():
#     print(f"\n📄 Scraping: {name} ({url})")
#     res = requests.get(url)
#     page_soup = BeautifulSoup(res.text, 'html.parser')
#
#     # Extract all paragraphs and list items
#     paras = [p.get_text(strip=True) for p in page_soup.find_all('p')]
#     lists = [li.get_text(strip=True) for li in page_soup.find_all('li')]
#
#     print("Paragraphs:")
#     for p in paras:
#         print("-", p)
#
#     print("List Items:")
#     for li in lists:
#         print("•", li)


# import requests
# from bs4 import BeautifulSoup
# import time
# import json
#
# BASE_URL = "https://www.nhs.uk/conditions/"
#
# response = requests.get(BASE_URL)
#
# soup = BeautifulSoup(response.text, 'html.parser')
# # print(soup)
#
#
# links = soup.find_all('a')
# print(links)
#
# link_parser = [link.text.strip() for link in links]
# print(link_parser)

import requests
from bs4 import BeautifulSoup
import time
import json

BASE_URL = "https://www.nhs.uk"
# Targets for web scraping ('conditions', 'symptoms', 'tests-and-treatments')
# target = 'symptoms'
# Get all condition URLs
def get_all_condition_links():
    response = requests.get(f"{BASE_URL}/conditions/")
    soup = BeautifulSoup(response.text, 'html.parser')
    links = soup.find_all('a')

    condition_links = set()

    for link in links:
        href = link.get('href')
        if (
            href
            and href.startswith('/conditions/')
            and not href.startswith(f'/conditions/#')        # skip letter anchors
            and not 'see-' in href.lower()                  # skip redirection aliases lookalike "see acne"
            and href.count('/') >= 2                        # allow /conditions/xyz/
        ):
            full_url = BASE_URL + href.rstrip('/')
            condition_links.add(full_url)

    return sorted(condition_links)

# Extract subpage links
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

# Scrape content from a page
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

# Main scrape logic
def scrape_all_conditions():
    all_data = {}

    condition_links = get_all_condition_links()
    print(f"number of pages -> {len(condition_links)} ")

    for idx, cond_url in enumerate(condition_links, 1):
        cond_name = cond_url.rstrip('/').split('/')[-1]
        print(f"\n📘 ({idx}/{len(condition_links)}) Scraping: {cond_name} ({cond_url})")

        all_data[cond_name] = {}

        subpages = get_subpage_links(cond_url)

        if subpages:
            for title, sub_url in subpages:
                print(f" Subpage: {title} -> {sub_url}")
                content = scrape_page(sub_url)
                all_data[cond_name][title] = content
                time.sleep(0.5)
        else:
            print(f"No subpages")
            content = scrape_page(cond_url)
            all_data[cond_name]["Main"] = content
            time.sleep(0.5)

    return all_data

# Run main,save in json
if __name__ == "__main__":
    result = scrape_all_conditions()
    with open(f"nhs_scraped_conditionstest      .json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("File saved")


