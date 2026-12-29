"""Index the example schemas for one or both embedding providers.

Reads the documents of the base collections (loaded from vector_store.sql) and writes them to
a collection per embedding model. The base collections are not modified. Safe to run again.

    python build_embeddings.py                      # both providers
    python build_embeddings.py --provider open      # Ollama only, no OpenAI key needed
"""
import argparse
import asyncio

import chromadb
from dotenv import load_dotenv

from llm_provider import collection_for, embed

COLLECTIONS = ("only_classes", "classes_and_relationships", "full_schemas")
BATCH = 16


async def build(client, name, *, provider):
    source = await (await client.get_collection(name)).get(include=["documents", "metadatas"])
    ids, documents, metadatas = source["ids"], source["documents"], source["metadatas"]
    # The text goes in the metadata, as full_schemas already does: databases loaded from
    # vector_store.sql have a damaged full-text index and reject new documents.
    texts = [document or metadata["content"] for document, metadata in zip(documents, metadatas)]
    vectors = []
    for start in range(0, len(texts), BATCH):
        vectors += await embed(texts[start:start + BATCH], provider=provider)

    target = await client.get_or_create_collection(collection_for(name, provider=provider), embedding_function=None)
    await target.upsert(ids=ids, embeddings=vectors, metadatas=[
        {**metadata, "content": text} for metadata, text in zip(metadatas, texts)])
    print(f"{target.name}: {await target.count()} documents, {len(vectors[0])} dimensions")


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=("open", "openai", "both"), default="both")
    choice = parser.parse_args().provider
    load_dotenv(override=True)
    client = await chromadb.AsyncHttpClient(host="localhost", port=8001)
    for provider in ("open", "openai"):
        if choice in ("both", provider):
            for name in COLLECTIONS:
                await build(client, name, provider=provider)


if __name__ == "__main__":
    asyncio.run(main())
