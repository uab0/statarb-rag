import urllib.request
import xml.etree.ElementTree as ET

url1 = "http://export.arxiv.org/api/query?search_query=all:%22statistical%20arbitrage%22&start=0&max_results=2"
response1 = urllib.request.urlopen(url1).read().decode('utf-8')
root1 = ET.fromstring(response1)
ns = {'atom': 'http://www.w3.org/2005/Atom'}
for entry in root1.findall('atom:entry', ns):
    title = entry.find('atom:title', ns).text
    id_url = entry.find('atom:id', ns).text
    summary = entry.find('atom:summary', ns).text
    print(f'Title: {title.strip()}\nURL: {id_url.strip()}\nSummary: {summary.strip()[:150]}...\n')

url2 = "http://export.arxiv.org/api/query?search_query=all:%22pairs%20trading%22&start=0&max_results=2"
response2 = urllib.request.urlopen(url2).read().decode('utf-8')
root2 = ET.fromstring(response2)
for entry in root2.findall('atom:entry', ns):
    title = entry.find('atom:title', ns).text
    id_url = entry.find('atom:id', ns).text
    summary = entry.find('atom:summary', ns).text
    print(f'Title: {title.strip()}\nURL: {id_url.strip()}\nSummary: {summary.strip()[:150]}...\n')
