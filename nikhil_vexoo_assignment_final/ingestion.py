import re
from collections import Counter
from difflib import SequenceMatcher

class SlidingWindow:
    def __init__(self, window_size=2000, overlap=500):
        self.window_size = window_size
        self.overlap = overlap

    def split(self, text):
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.window_size
            chunks.append(text[start:end])
            start += self.window_size - self.overlap
        return chunks

class KnowledgePyramid:
    def __init__(self):
        self.data = []

    def summarize(self, text):
        return text[:200] 

    def categorize(self, text):
        if "math" in text.lower():
            return "Math"
        elif "law" in text.lower():
            return "Legal"
        return "General"

    def distill(self, text):
        words = re.findall(r'\w+', text.lower())
        return list(set(words))[:10]

    def build(self, chunks):
        for chunk in chunks:
            entry = {
                "raw": chunk,
                "summary": self.summarize(chunk),
                "category": self.categorize(chunk),
                "keywords": self.distill(chunk)
            }
            self.data.append(entry)

class Retriever:
    def similarity(self, a, b):
        return SequenceMatcher(None, a, b).ratio()

    def query(self, pyramid, query):
        best_score = 0
        best_result = None
        for entry in pyramid.data:
            for key in ["raw", "summary", "category", "keywords"]:
                text = str(entry[key])
                score = self.similarity(query, text)
                if score > best_score:
                    best_score = score
                    best_result = entry
        return best_result

if __name__ == "__main__":
    text = open("sample.txt").read()
    sw = SlidingWindow()
    chunks = sw.split(text)

    kp = KnowledgePyramid()
    kp.build(chunks)

    retriever = Retriever()
    q = input("Enter query: ")
    result = retriever.query(kp, q)
    print(result)
