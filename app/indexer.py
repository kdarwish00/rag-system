import os
import pathlib
from dataclasses import dataclass
from typing import List, Tuple

import faiss
import numpy as np

from .embedder import EmbeddingGemmaEmbedder


@dataclass
class IndexedDoc:
	id: int
	source_path: str
	chunk_index: int
	text: str


class SimpleIndexer:
	def __init__(self, embedder: EmbeddingGemmaEmbedder, index_dir: str):
		self.embedder = embedder
		self.index_dir = index_dir
		os.makedirs(self.index_dir, exist_ok=True)
		self.meta_path = os.path.join(self.index_dir, "meta.npy")
		self.texts_path = os.path.join(self.index_dir, "texts.npy")
		self.index_path = os.path.join(self.index_dir, "faiss.index")

	def _read_text_files(self, data_dir: str) -> List[Tuple[str, str]]:
		pairs: List[Tuple[str, str]] = []
		for path in pathlib.Path(data_dir).rglob("*.txt"):
			pairs.append((str(path), path.read_text(encoding="utf-8", errors="ignore")))
		return pairs

	def _chunk_text(self, text: str, max_tokens: int = 512, overlap: int = 64) -> List[str]:
		# Simple whitespace chunking by words count as a proxy for tokens
		words = text.split()
		if not words:
			return []
		chunks: List[str] = []
		i = 0
		while i < len(words):
			chunk = words[i : i + max_tokens]
			chunks.append(" ".join(chunk))
			i += max_tokens - overlap
		return chunks

	def build_from_dir(self, data_dir: str, normalize: bool = True) -> None:
		files = self._read_text_files(data_dir)
		texts: List[str] = []
		metas: List[Tuple[int, str, int]] = []
		row_id = 0
		for src_path, content in files:
			for j, chunk in enumerate(self._chunk_text(content)):
				texts.append(chunk)
				metas.append((row_id, src_path, j))
				row_id += 1
		if not texts:
			raise ValueError("No text chunks found to index.")
		embeddings = self.embedder.embed_texts(texts, normalize=normalize)
		dim = embeddings.shape[1]
		index = faiss.IndexFlatIP(dim) if normalize else faiss.IndexFlatL2(dim)
		index.add(embeddings.astype(np.float32))
		faiss.write_index(index, self.index_path)
		np.save(self.meta_path, np.array(metas, dtype=object))
		np.save(self.texts_path, np.array(texts, dtype=object))

	def load(self):
		index = faiss.read_index(self.index_path)
		metas = np.load(self.meta_path, allow_pickle=True)
		texts = np.load(self.texts_path, allow_pickle=True)
		return index, metas, texts
