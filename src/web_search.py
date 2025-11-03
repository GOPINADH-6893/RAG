# web_search.py
from duckduckgo_search import DDGS

class WebSearchFallback:
    def __init__(self, max_results=5):
        self.max_results = max_results
        self.ddgs = DDGS()

    def search(self, query: str) -> str:
        results = list(self.ddgs.text(query, max_results=self.max_results))
        context = ""
        for i, r in enumerate(results, 1):
            context += f"[Source {i}] {r['title']}\n{r['body']}\nURL: {r['href']}\n\n"
        return context
