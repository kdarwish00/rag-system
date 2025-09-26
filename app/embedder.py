import os
from typing import List, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer


class EmbeddingGemmaEmbedder:
	"""Embedding wrapper supporting sentence-transformers and raw Transformers models.

	If loading via sentence-transformers fails, falls back to AutoModel + mean pooling.
	"""

	def __init__(
		self,
		model_name: Optional[str] = None,
		output_dimensions: Optional[int] = None,
		device: Optional[str] = None,
	):
		self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "google/embedding-gemma-3-768")
		self.output_dimensions = output_dimensions
		self.device_str = device or os.getenv("EMBEDDING_DEVICE", None)
		# Resolve device
		if self.device_str:
			self.device = torch.device(self.device_str)
		else:
			if torch.backends.mps.is_available():
				self.device = torch.device("mps")
			elif torch.cuda.is_available():
				self.device = torch.device("cuda")
			else:
				self.device = torch.device("cpu")

		self._mode = "st"  # or "hf"
		self.model = None
		self.tokenizer = None

		# Try sentence-transformers first
		try:
			self.model = SentenceTransformer(self.model_name, device=str(self.device))
			probe = self.model.encode(["probe"], normalize_embeddings=True)
			self.base_dimensions = int(probe.shape[1]) if len(probe.shape) == 2 else int(probe.shape[0])
		except Exception:
			# Fallback: raw transformers model with mean pooling
			self._mode = "hf"
			self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
			self.model = AutoModel.from_pretrained(self.model_name)
			self.model.to(self.device)
			self.model.eval()
			with torch.no_grad():
				t_inputs = self.tokenizer(["probe"], return_tensors="pt", truncation=True, padding=True).to(self.device)
				outputs = self.model(**t_inputs)
				last_hidden = outputs.last_hidden_state  # [B, T, H]
				attn = t_inputs.get("attention_mask", torch.ones(last_hidden.shape[:2], device=self.device)).unsqueeze(-1)
				sum_hidden = (last_hidden * attn).sum(dim=1)
				sum_mask = attn.sum(dim=1).clamp(min=1)
				pooled = sum_hidden / sum_mask
				self.base_dimensions = int(pooled.shape[-1])

		if self.output_dimensions is not None:
			if self.output_dimensions > self.base_dimensions:
				raise ValueError(
					f"output_dimensions {self.output_dimensions} exceeds base {self.base_dimensions}"
				)
			# Allow arbitrary truncation sizes; EmbeddingGemma supports Matryoshka truncation (e.g., 768→512/256/128)

	def _embed_texts_hf(self, texts: List[str], normalize: bool) -> np.ndarray:
		with torch.no_grad():
			enc = self.tokenizer(
				texts,
				return_tensors="pt",
				padding=True,
				truncation=True,
				max_length=2048,
			).to(self.device)
			outputs = self.model(**enc)
			last_hidden = outputs.last_hidden_state  # [B, T, H]
			attn = enc.get("attention_mask").unsqueeze(-1)
			sum_hidden = (last_hidden * attn).sum(dim=1)
			sum_mask = attn.sum(dim=1).clamp(min=1)
			pooled = sum_hidden / sum_mask
			emb = pooled
			if normalize:
				emb = torch.nn.functional.normalize(emb, p=2, dim=1)
			np_emb = emb.detach().cpu().numpy()
			return np_emb

	def embed_texts(self, texts: List[str], normalize: bool = True) -> np.ndarray:
		if self._mode == "st":
			embeddings = self.model.encode(
				texts,
				normalize_embeddings=normalize,
				convert_to_numpy=True,
				show_progress_bar=False,
			)
		else:
			embeddings = self._embed_texts_hf(texts, normalize=normalize)
		if self.output_dimensions is not None and self.output_dimensions < embeddings.shape[1]:
			# Matryoshka-style truncation (take leading dims)
			embeddings = embeddings[:, : self.output_dimensions]
		return embeddings

	def embed_query(self, text: str, normalize: bool = True) -> np.ndarray:
		return self.embed_texts([text], normalize=normalize)[0]
