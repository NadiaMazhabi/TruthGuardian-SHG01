"""Search DDGS → Wikipedia → (if neither finds usable evidence) LLM prior.
No bs4 / BeautifulSoup dependency. Search snippets are evidence *candidates*.
"""
from __future__ import annotations
import re, html, ipaddress
from html.parser import HTMLParser
from urllib.parse import quote, urlparse
from dataclasses import dataclass, asdict
from functools import lru_cache
import time
import requests

WORDS=set('the and this that from with were have been about under above where which when does did are was for into who how its his her what their can had but not may will is of by to or an in on it a as at'.split())

class TextOnly(HTMLParser):
    def __init__(self):
        super().__init__();self.parts=[]
    def handle_data(self,data):
        self.parts.append(data)

def strip_markup(markup):
    p=TextOnly();p.feed(str(markup or ''));return ' '.join(html.unescape(' '.join(p.parts)).split())

@dataclass
class Source:
    id:str
    title:str
    url:str
    excerpt:str
    origin:str
    relevance:float=0.0

def keywords(text):
    return {x for x in re.findall(r'[\w\u0600-\u06ff]{3,}',str(text).casefold()) if x not in WORDS}

def relevance(claim,source):
    a=keywords(claim);b=keywords(source.title+' '+source.excerpt)
    if not a:return 0
    return round(len(a&b)/len(a),3)

def valid_url(url):
    try:
        u=urlparse(url)
        if u.scheme not in ('https','http') or not u.hostname:return False
        hostname=u.hostname.casefold()
        if hostname in ('localhost','localhost.localdomain') or hostname.endswith('.local'):
            return False
        try:
            ip=ipaddress.ip_address(hostname)
            if not ip.is_global:return False
        except ValueError:
            pass
        return True
    except Exception:return False

def ddgs_search(query,max_results=6):
    try:
        from ddgs import DDGS
        results=DDGS(timeout=11).text(query,max_results=max_results)
        out=[]
        for row in results or []:
            url=str(row.get('href') or row.get('url') or '')
            if not valid_url(url):continue
            excerpt=strip_markup(row.get('body') or row.get('snippet') or '')
            if not excerpt:continue
            out.append(Source('',str(row.get('title') or 'Web evidence')[:160],url,excerpt[:1800],'web'))
        return out
    except Exception:return []

def wikipedia_search(query,limit=5):
    """Use MediaWiki JSON API, parse HTML search snippets with Python stdlib."""
    language='fa' if re.search(r'[\u0600-\u06FF]',query) else 'en'
    url=f'https://{language}.wikipedia.org/w/api.php'
    headers={'User-Agent':'TruthGuardian-VerityV7/1.0 (educational research demo)'}
    try:
        resp=requests.get(url,params={'action':'query','list':'search','srsearch':query,'srlimit':limit,'format':'json'},headers=headers,timeout=10)
        resp.raise_for_status()
        found=resp.json().get('query',{}).get('search',[])
        if not found:return []
        ids='|'.join(str(row['pageid']) for row in found if row.get('pageid'))
        pages={}
        if ids:
            r=requests.get(url,params={'action':'query','prop':'extracts','explaintext':'1','exintro':'1','pageids':ids,'format':'json'},headers=headers,timeout=10)
            r.raise_for_status();pages=r.json().get('query',{}).get('pages',{})
        out=[]
        for row in found:
            title=str(row.get('title','')).strip()
            text=pages.get(str(row.get('pageid')),{}).get('extract','') or strip_markup(row.get('snippet',''))
            if text.strip() and title:
                out.append(Source('','Wikipedia: '+title,f'https://{language}.wikipedia.org/wiki/'+quote(title.replace(' ','_')),text[:2400],'wikipedia'))
        return out
    except (requests.RequestException,ValueError,KeyError):return []

def retrieve(claim,web_search=True,manual='',min_relevance=.24,max_sources=5,web_fn=None,wiki_fn=None):
    """If web results are unavailable/irrelevant, try Wikipedia, then return no evidence."""
    web_fn=web_fn or ddgs_search;wiki_fn=wiki_fn or wikipedia_search
    raw=[];stages=[]
    if isinstance(manual,str) and manual.strip():
        raw.append(Source('','Provided document','',manual[:4800],'manual'))
        stages.append('User evidence included')
    if web_search:
        web=web_fn(claim)
        stages.append('Web: '+str(len(web))+' results')
        scored=sorted(web,key=lambda x:relevance(claim,x),reverse=True)
        strong=[s for s in scored if relevance(claim,s)>=min_relevance]
        raw.extend(strong[:max_sources])
        # Wikipedia fallback when web has no usable evidence.
        if not strong:
            wiki=wiki_fn(claim)
            stages.append('Wikipedia fallback: '+str(len(wiki))+' results')
            raw.extend([s for s in wiki if relevance(claim,s)>=min_relevance][:max_sources])
    result=[];seen=set()
    for item in raw:
        key=item.url or item.excerpt[:100]
        if key in seen:continue
        seen.add(key)
        item.relevance=relevance(claim,item)
        if item.origin=='manual' or item.relevance>=min_relevance:
            item.id=f'S{len(result)+1}'
            result.append(item)
        if len(result)>=max_sources:break
    stages.append('Evidence found' if result else 'No relevant source; prior-knowledge mode')
    return result,stages


@lru_cache(maxsize=128)
def _cached_search(query, bucket, engine):
    """Five-minute cache for repeated identical searches; clone data before adding source IDs."""
    fn=ddgs_search if engine=='web' else wikipedia_search
    return tuple(tuple(asdict(s).items()) for s in fn(query))

def cached_ddgs_search(query):
    rows=_cached_search(query,int(time.time()//300),'web')
    return [Source(**dict(row)) for row in rows]

def cached_wikipedia_search(query):
    rows=_cached_search(query,int(time.time()//300),'wiki')
    return [Source(**dict(row)) for row in rows]
