import os
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel

from .embedder import EmbeddingGemmaEmbedder
from .indexer import SimpleIndexer
from .retriever import SimpleRetriever, simple_answer


app = FastAPI(title="EmbeddingGemma RAG Demo")


@app.get("/health")
def health():
	return {"status": "ok"}


class IngestResponse(BaseModel):
	chunks_indexed: int
	index_dir: str


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
		files: Optional[List[UploadFile]] = File(default=None),
		data_dir: Optional[str] = Form(default=None),
		output_dimensions: Optional[int] = Form(default=None),
):
	index_dir = os.getenv("INDEX_DIR", "indexes")
	data_dir = data_dir or os.getenv("DATA_DIR", "data")
	# If files are uploaded, save them into data_dir
	os.makedirs(data_dir, exist_ok=True)
	if files:
		for f in files:
			content = await f.read()
			with open(os.path.join(data_dir, f.filename), "wb") as out:
				out.write(content)
	# Build index
	embedder = EmbeddingGemmaEmbedder(output_dimensions=output_dimensions)
	indexer = SimpleIndexer(embedder, index_dir)
	indexer.build_from_dir(data_dir)
	# Count chunks from saved texts.npy
	from pathlib import Path
	import numpy as np
	chunks = int(np.load(Path(index_dir) / "texts.npy", allow_pickle=True).shape[0])
	return IngestResponse(chunks_indexed=chunks, index_dir=index_dir)


class QueryRequest(BaseModel):
	query: str
	top_k: int = 5


class QueryHit(BaseModel):
	score: float
	text: str
	source_path: str
	chunk_index: int


class QueryResponse(BaseModel):
	answer: str
	hits: List[QueryHit]


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
	index_dir = os.getenv("INDEX_DIR", "indexes")
	embedder = EmbeddingGemmaEmbedder()
	retriever = SimpleRetriever(embedder, index_dir=index_dir)
	results = retriever.search(req.query, k=req.top_k)
	answer = simple_answer(req.query, [r.text for r in results])
	return QueryResponse(
		answer=answer,
		hits=[
			QueryHit(
				score=r.score,
				text=r.text,
				source_path=r.source_path,
				chunk_index=r.chunk_index,
			)
			for r in results
		],
	)
