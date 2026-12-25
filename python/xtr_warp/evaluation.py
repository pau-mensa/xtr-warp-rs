from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile


def add_duplicates(queries: list[str], scores: list[list[dict]]) -> list:
    """Replicates scores for duplicated queries.

    Args:
    ----
    queries:
        A list of queries, potentially with duplicates.
    scores:
        A list of scores corresponding to unique queries.

    """
    query_counts: defaultdict[str, int] = defaultdict(int)
    for query in queries:
        query_counts[query] += 1

    query_to_result = {}
    for i, query in enumerate(iterable=queries):
        if query not in query_to_result:
            query_to_result[query] = scores[i]

    duplicated_scores = []
    for query in queries:
        if query in query_to_result:
            duplicated_scores.append(query_to_result[query])

    return duplicated_scores


def load_beir(dataset_name: str, split: str = "test") -> tuple[list, list, dict, dict]:
    """Download and loads a BEIR dataset.

    Args:
    ----
    dataset_name:
        The name of the BEIR dataset (e.g., "scifact").
    split:
        The dataset split to load (e.g., "test").

    Examples:
    --------
    >>> from xtr_warp import evaluation

    >>> documents, queries, qrels = evaluation.load_beir(
    ...     "scifact",
    ...     split="test",
    ... )
    >>> len(documents)
    5183
    >>> len(queries)
    300
    >>> len(qrels)
    300

    """
    if not dataset_name or not all(
        c.isascii() and (c.isalnum() or c in "-_") for c in dataset_name
    ):
        raise ValueError(f"Invalid BEIR dataset name {dataset_name!r}")
    if not split or not all(c.isascii() and (c.isalnum() or c in "-_") for c in split):
        raise ValueError(f"Invalid BEIR split {split!r}")

    data_path = Path("evaluation_datasets") / dataset_name
    members = ("corpus.jsonl", "queries.jsonl", f"qrels/{split}.tsv")
    if not all((data_path / member).is_file() for member in members):
        with TemporaryDirectory() as temporary:
            archive = Path(temporary) / "dataset.zip"
            urlretrieve(
                f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip",
                archive,
            )
            with ZipFile(archive) as dataset:
                for member in members:
                    dataset.extract(f"{dataset_name}/{member}", data_path.parent)

    def json_lines(name):
        with (data_path / name).open(encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)

    documents = [
        {"id": row["_id"], "text": f"{row.get('title', '')} {row['text']}".strip()}
        for row in json_lines("corpus.jsonl")
    ]
    all_queries = {row["_id"]: row["text"] for row in json_lines("queries.jsonl")}
    labels = defaultdict(dict)
    with (data_path / members[-1]).open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file, delimiter="\t")
        next(rows)
        for query_id, passage_id, relevance in rows:
            labels[query_id][passage_id] = int(relevance)

    queries = {
        query_id: text for query_id, text in all_queries.items() if query_id in labels
    }
    qrels = {queries[query_id]: relevant for query_id, relevant in labels.items()}
    documents_ids = {index: document["id"] for index, document in enumerate(documents)}

    return documents, queries, qrels, documents_ids


def evaluate(
    scores: list[list[dict]],
    qrels: dict,
    queries: list[str],
    metrics: list | None = None,
) -> dict[str, float]:
    """Evaluate retrieval scores against ground truth relevance judgments (qrels).

    Args:
    ----
    scores:
        A list of ranked documents and their scores for each query.
    qrels:
        A dictionary mapping queries to relevant document IDs.
    queries:
        A list of the queries used for retrieval.
    metrics:
        A list of metrics to compute (e.g., ["ndcg@10", "hits@1"]).

    Examples:
    --------
    >>> from xtr_warp import evaluation

    >>> scores = [
    ...     [{"id": "1", "score": 0.9}, {"id": "2", "score": 0.8}],
    ...     [{"id": "3", "score": 0.7}, {"id": "4", "score": 0.6}],
    ... ]

    >>> qrels = {
    ...     "query1": {"1": True, "2": True},
    ...     "query2": {"3": True, "4": True},
    ... }

    >>> queries = ["query1", "query2"]

    >>> results = evaluation.evaluate(
    ...     scores=scores,
    ...     qrels=qrels,
    ...     queries=queries,
    ...     metrics=["ndcg@10", "hits@1"],
    ... )

    """
    from ranx import Qrels, Run, evaluate

    if len(queries) > len(scores):
        scores = add_duplicates(queries=queries, scores=scores)

    qrels = Qrels(qrels=qrels)

    run_dict = {
        query: {
            match["id"]: match["score"]
            for rank, match in enumerate(iterable=query_matchs)
        }
        for query, query_matchs in zip(queries, scores)
    }

    run = Run(run=run_dict)

    if not metrics:
        metrics = ["ndcg@10"] + [f"hits@{k}" for k in [1, 2, 3, 4, 5, 10]]

    return evaluate(
        qrels=qrels,
        run=run,
        metrics=metrics,
        make_comparable=True,
    )
