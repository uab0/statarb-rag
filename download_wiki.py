import urllib.request
import json
import os

req = urllib.request.Request(
    # 'https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&titles=Pairs_trade|Mean_reversion_(finance)&format=json',
    'https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&titles=Pairs_trade|Mean_reversion_(finance)&format=json',
    headers={'User-Agent': 'Mozilla/5.0'}
)

data = json.loads(urllib.request.urlopen(req).read().decode('utf-8'))['query']['pages']
os.makedirs('data/raw', exist_ok=True)

for k, v in data.items():
    # title = v['title']
    # content = '# ' + title + '\n\n' + v['extract']
    title = v.get('title', '')
    extract = v.get('extract', '')
    content = '# ' + title + '\n\n' + extract
    if 'Pairs' in title:
        with open('data/raw/wikipedia_pairs_trade.md', 'w', encoding='utf-8') as f:
            f.write(content)
    elif 'Mean' in title:
        with open('data/raw/wikipedia_mean_reversion.md', 'w', encoding='utf-8') as f:
            f.write(content)

print("Wikipedia pages downloaded successfully.")
