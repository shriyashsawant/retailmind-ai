"""Day 20 keyword + vector search and cross-encoder re-ranking."""

from __future__ import annotations


class KeywordIndex:
    """Find chunks that share words with the query using TF-IDF."""

    def __init__(self, chunks):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.chunks = list(chunks)
        self.vectorizer = None
        self.vectors = None
        texts = [str(chunk.get("text", "")) for chunk in self.chunks]
        if any(text.strip() for text in texts):
            self.vectorizer = TfidfVectorizer()
            self.vectors = self.vectorizer.fit_transform(texts)

    def search(self, query, top_k=20):
        if self.vectors is None or not str(query).strip():
            return []

        from sklearn.metrics.pairwise import cosine_similarity

        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.vectors).ravel()
        ranked = sorted(
            ((float(score), index) for index, score in enumerate(scores) if score > 0),
            key=lambda item: (-item[0], item[1]),
        )

        results = []
        for rank, (score, index) in enumerate(ranked[: max(1, int(top_k))], start=1):
            chunk = dict(self.chunks[index])
            chunk.update(
                rank=rank,
                score=score,
                keyword_rank=rank,
                keyword_score=score,
                retrieval_method="keyword",
            )
            results.append(chunk)
        return results


class HybridRetriever:
    """Fuse TF-IDF keyword and FAISS vector rankings with reciprocal rank."""

    def __init__(self, knowledge_base, rrf_k=60):
        self.knowledge_base = knowledge_base
        self.rrf_k = rrf_k
        self.keyword_index = KeywordIndex(knowledge_base.chunks)

    @staticmethod
    def _key(chunk):
        return chunk.get("chunk_id") or (chunk.get("doc_id"), chunk.get("text", ""))

    def search(self, query, candidate_k=20):
        if not str(query).strip():
            raise ValueError("Search query cannot be empty")
        if not self.knowledge_base.size:
            return []

        candidate_k = min(max(1, int(candidate_k)), self.knowledge_base.size)
        vector_results = self.knowledge_base.search(query, top_k=candidate_k)
        keyword_results = self.keyword_index.search(query, top_k=candidate_k)
        combined = {}

        for method, results in (
            ("vector", vector_results),
            ("keyword", keyword_results),
        ):
            for rank, result in enumerate(results, start=1):
                key = self._key(result)
                if key not in combined:
                    combined[key] = {
                        "chunk": dict(result),
                        "score": 0.0,
                        "dense_rank": None,
                        "dense_score": None,
                        "keyword_rank": None,
                        "keyword_score": None,
                    }

                item = combined[key]
                item["score"] += 1.0 / (self.rrf_k + rank)
                if method == "vector":
                    item["dense_rank"] = rank
                    item["dense_score"] = result.get("score", 0.0)
                else:
                    item["keyword_rank"] = rank
                    item["keyword_score"] = result.get("score", 0.0)

        ranked = sorted(combined.values(), key=lambda item: -item["score"])
        results = []
        for rank, item in enumerate(ranked[:candidate_k], start=1):
            chunk = dict(item["chunk"])
            has_vector = item["dense_rank"] is not None
            has_keyword = item["keyword_rank"] is not None
            if has_vector and has_keyword:
                retrieval_method = "hybrid"
            elif has_vector:
                retrieval_method = "vector"
            else:
                retrieval_method = "keyword"
            chunk.update(
                rank=rank,
                score=item["score"],
                dense_rank=item["dense_rank"],
                dense_score=item["dense_score"],
                keyword_rank=item["keyword_rank"],
                keyword_score=item["keyword_score"],
                retrieval_method=retrieval_method,
            )
            results.append(chunk)
        return results


class CrossEncoderReranker:
    """Score query/passage pairs and return passages in the new order."""

    def __init__(self, model_name, model=None):
        self.model_name = model_name
        self.model = model

    def _load(self):
        if self.model is None:
            from sentence_transformers import CrossEncoder

            self.model = CrossEncoder(self.model_name)
        return self.model

    def rerank(self, query, candidates, top_k=None):
        candidates = list(candidates)
        pairs = [
            (query, f"{chunk.get('title', '')} {chunk.get('text', '')}")
            for chunk in candidates
        ]
        if not pairs:
            return []

        scores = self._load().predict(pairs, show_progress_bar=False)
        ranked = []
        for old_rank, (chunk, score) in enumerate(zip(candidates, scores), start=1):
            item = dict(chunk)
            item["candidate_rank"] = item.get("rank", old_rank)
            item["rerank_score"] = float(score)
            item["score"] = float(score)
            ranked.append(item)

        ranked.sort(key=lambda item: -item["rerank_score"])
        limit = len(ranked) if top_k is None else max(1, int(top_k))
        for rank, item in enumerate(ranked[:limit], start=1):
            item["rank"] = rank
        return ranked[:limit]
