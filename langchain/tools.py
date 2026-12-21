import urllib.request
import urllib.error
from langchain.tools import tool

@tool
def fetch_text_from_url(url:str)->str:
    """Fetches text from a URL and returns it as a string."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent":"Mozilla/5.0 (compatible; quickstart-research/1.0)"},  
        # sUser-Agent ek string hai jo client ki identity batati hai.
        # jb hm kisi website pr requst bhejte h  (joki idhr agent h jo tool use kr rha) toh uss request k header m 1 field hoti h useragent k naam ki ab uss user agent m y hota h mozilla/5.0 isko bolte h compatibility string jpo hrr browser pr enabled hoti h ab jo 1 quick start research likha h vo 1 custom application ka naam h and 1.0 ka mtlb uss app ka version 1.0 h
    )
    try: 
        with urllib.request.urlopen(req, timeout = 120) as resp:
            raw = resp.read()
    except urllib.error.URLError as e:
        return f"Fetch failed: {e}"
    text = raw.decode("utf-8", errors = "replace")
    return text

