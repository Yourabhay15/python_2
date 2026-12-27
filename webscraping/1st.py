import requests
from bs4 import BeautifulSoup

#step 1: get the URL
url = "https://quotes.toscrape.com/"
#step 2: send a GET request to the URL
response = requests.get(url)
#step 3: check if the request was successful
if response.status_code == 200: 
    #step 4: parse the HTML content
    soup = BeautifulSoup(response.text, 'html.parser')
    #step 5: extract quotes and authors
    quotes = soup.find_all('div', class_='quote')
    for quote in quotes:
        text = quote.find('span', class_='text').get_text()
        author = quote.find('small', class_='author').get_text()
        print(f"{text} - {author}")
        print()  # Add a blank line between quotes
else:
    print(f"Failed to retrieve the webpage. Status code: {response.status_code}")