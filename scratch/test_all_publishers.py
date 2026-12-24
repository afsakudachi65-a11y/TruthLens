import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import news_sources
import news_feed
import url_extractor

# Patch
def patched_extract(html_text):
    from bs4 import BeautifulSoup
    import re
    soup = BeautifulSoup(html_text, 'html.parser')
    title = ''
    og = soup.find('meta', property='og:title') or soup.find('meta', attrs={'name': 'og:title'})
    if og and getattr(og, 'attrs', None) and og.attrs.get('content'):
        title = og.attrs['content'].strip()
    if not title and soup.title and soup.title.string:
        title = re.split(r'\s+[\|\-—]\s+', soup.title.string.strip())[0].strip()

    unwanted = ['script', 'style', 'noscript', 'nav', 'header', 'footer', 'aside', 'form', 'button', 'svg', 'canvas', 'video', 'audio', 'iframe']
    for tag in soup(unwanted):
        try: tag.decompose()
        except Exception: pass

    ad_patterns = re.compile(r'\b(advertisement|ad-container|social-share|cookie-banner|newsletter-signup|comments|sidebar)\b', re.I)
    for el in soup.find_all(attrs={'class': ad_patterns}):
        attrs = getattr(el, 'attrs', None)
        if not isinstance(attrs, dict): continue
        raw = attrs.get('class', [])
        c = ' '.join(raw) if isinstance(raw, list) else str(raw)
        if re.search(r'\b(article|main|content|story)\b', c, re.I): continue
        try: el.decompose()
        except Exception: pass

    for el in soup.find_all(attrs={'id': ad_patterns}):
        attrs = getattr(el, 'attrs', None)
        if not isinstance(attrs, dict): continue
        raw = str(attrs.get('id', ''))
        if re.search(r'\b(article|main|content|story)\b', raw, re.I): continue
        try: el.decompose()
        except Exception: pass

    container = (soup.find('article') or soup.find(attrs={'itemprop': 'articleBody'}) or soup.find('main') or soup.body)
    paragraphs = []
    if container:
        for p in container.find_all('p'):
            t = p.get_text(' ', strip=True)
            if len(t) > 35 and not t.lower().startswith(('cookie', 'copyright', 'all rights reserved')):
                paragraphs.append(t)
    body = '\n\n'.join(paragraphs).strip()
    return {'title': title, 'body': body, 'combined_text': f'{title}\n\n{body}'}

url_extractor.extract_article_content = patched_extract

feeds = news_sources.get_all_feeds()
# Sample 8 diverse feeds
sample_feeds = [f for f in feeds if f['id'] in [
    'hindu_national', 'hindu_business', 'bbc_world', 'bbc_politics',
    'guardian_world', 'guardian_sport', 'npr_world', 'aljazeera_world'
]]

for f in sample_feeds:
    succ, xml, err = news_feed.fetch_feed_data_securely(f['url'])
    if succ:
        import feedparser
        d = feedparser.parse(xml)
        if d.entries:
            art_url = d.entries[0].link
            res = url_extractor.extract_news_from_url(art_url)
            print(f"{f['publisher']:15} | succ={res.get('success')} | words={res.get('word_count')} | title={res.get('title', '')[:45]}")
