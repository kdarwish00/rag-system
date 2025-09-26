from dataclasses import dataclass
from typing import List, Tuple

import faiss
import numpy as np

from .embedder import EmbeddingGemmaEmbedder


@dataclass
class RetrievalResult:
	score: float
	text: str
	source_path: str
	chunk_index: int


class SimpleRetriever:
	def __init__(self, embedder: EmbeddingGemmaEmbedder, index_dir: str, normalize: bool = True):
		self.embedder = embedder
		self.index_dir = index_dir
		self.normalize = normalize
		self.index: faiss.Index = faiss.read_index(f"{index_dir}/faiss.index")
		self.metas = np.load(f"{index_dir}/meta.npy", allow_pickle=True)
		self.texts = np.load(f"{index_dir}/texts.npy", allow_pickle=True)

	def search(self, query: str, k: int = 5) -> List[RetrievalResult]:
		q = self.embedder.embed_query(query, normalize=self.normalize).astype(np.float32)
		D, I = self.index.search(q[None, :], k)
		results: List[RetrievalResult] = []
		for score, idx in zip(D[0].tolist(), I[0].tolist()):
			if idx == -1:
				continue
			row_id, src_path, chunk_idx = self.metas[idx]
			results.append(
				RetrievalResult(
					score=float(score),
					text=str(self.texts[idx]),
					source_path=str(src_path),
					chunk_index=int(chunk_idx),
				)
			)
		return results


def simple_answer(query: str, contexts: List[str]) -> str:
	"""Generation stub: returns a concise answer by echoing the best context snippet."""
	best = contexts[0] if contexts else ""
	return f"Q: {query}\nA (context-grounded): {best[:500]}"
