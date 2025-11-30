# import requests
# from bs4 import BeautifulSoup
# import re
#
# url = "https://en.wikipedia.org/wiki/Reference_ranges_for_blood_tests"
#
# response = requests.get(url)
# soup = BeautifulSoup(response.text, 'html.parser')
#
# # Function to clean text (removes [10], [181], etc.)
# def clean_text(text):
#     return re.sub(r'\[\d+\]', '', text)
#
# # Extract and clean paragraphs
# for paragraph in soup.find_all('p'):
#     text = paragraph.text.strip()
#     cleaned = clean_text(text)
#     if cleaned:
#         print(cleaned)
#
# # Extract and clean tables
# tables = soup.find_all('table')
# for table in tables:
#     raw_text = table.text.strip()
#     cleaned = clean_text(raw_text)
#     print(cleaned)
#===============================


# import requests
# import pandas as pd
# import re
# from bs4 import BeautifulSoup
#
#
# url = "https://en.wikipedia.org/wiki/Reference_ranges_for_blood_tests"
#
#
#
# def remove_citations(html):
#     soup = BeautifulSoup(html, "html.parser")
#     for sup in soup.find_all('sup', class_='reference'):
#         sup.decompose()
#     return str(soup)
#
#
# # Remove references
# def clean_text(text):
#     text = re.sub(r'\[[^\]]*\]', '', text)
#     text = re.sub(r'\s+', ' ', text)
#     return text.strip()
#
#
#
# response = requests.get(url)
# clean_html = remove_citations(response.text)
#
#
# tables = pd.read_html(clean_html)
# text_blocks = []  # For saving to text file
#
#
# with pd.ExcelWriter("blood_test_reference_ranges.xlsx") as writer:
#     for i, table in enumerate(tables):
#
#         if isinstance(table.columns, pd.MultiIndex):
#             table.columns = [' | '.join(map(str, col)).strip() for col in table.columns.values]
#
#         # Save to Excel
#         sheet_name = f"Table_{i + 1}"
#         table.to_excel(writer, sheet_name=sheet_name, index=False)
#
#         # Save to text
#         table_text = table.to_string(index=False)
#         table_text = clean_text(table_text)
#         text_blocks.append(f"Table {i + 1}:\n{table_text}")
#
#
# with open("blood_test_reference_tables.txt", "w", encoding="utf-8") as f:
#     for block in text_blocks:
#         f.write(block + "\n\n---\n\n")


#######
# import requests
# from bs4 import BeautifulSoup
# url = "https://www.geeksforgeeks.org/python/implementing-web-scraping-python-beautiful-soup/"
# r = requests.get(url)
# print(r.content)
# soup = BeautifulSoup(r.content, 'html5lib')
# print(soup.prettify())

# import requests
# from bs4 import BeautifulSoup
# URL = "https://www.laboratoryalliance.com/tests/display/183"
# r = requests.get(URL)
# print(r.content)
# soup = BeautifulSoup(r.content, "html5lib")
# print(soup.prettify())





