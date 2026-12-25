import faiss
import numpy as np
import pandas as pd
import os
from src.helper.models import Models
from src.helper.dataset import Dataset

def get_text_embeddings(dataframe: pd.DataFrame):

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    model = Models.get_localencoder()

    df = dataframe

    videoIDs = df["video_id"].tolist()

    texts = (
            "Title: " + df["title"].fillna("") + "\n" +
            "Description: " + df["description"].fillna("") + "\n" +
            "Tags: " + df["tags"].fillna("")
            ).tolist()

    embeddings = model.encode(texts).astype("float32")

    print(f"Embeddings created for {len(embeddings)} videos")

    return embeddings, videoIDs


def create_index(name: str = "video_index.faiss"):

    df = Dataset.get_dataframe()

    embeddings, videoIDs = get_text_embeddings(dataframe = df)

    dimension = embeddings.shape[1]

    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    if index.ntotal == 0:
        raise ValueError("Index contains 0 embeddings")

    if not name.endswith(".faiss"):
        name = name.strip() + ".faiss"

    # faiss.write_index(index, name)

    print(f"Index created with name: {name}")
    print(f"Total vectors stored: {index.ntotal}")

    return index, videoIDs