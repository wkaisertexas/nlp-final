import argparse
import json
import random
import re
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import feedparser
import requests

ARXIV_API = "https://export.arxiv.org/api/query"


@dataclass(kw_only=True)
class Category:
    name: str
    shortening: str
    description: str


CATEGORIES: list[Category] = [
    Category(
        name="math.OC",
        shortening="optimization",
        description="Optimization and Control",
    ),
    Category(
        name="cs.CL",
        shortening="computational_linguistics",
        description="Computation and Language",
    ),
    Category(
        name="cs.LG", shortening="machine_learning", description="Machine Learning"
    ),
    Category(
        name="cs.MS",
        shortening="mathematical_software",
        description="Mathematical Software",
    ),
    Category(
        name="cs.IT", shortening="information_theory", description="Information Theory"
    ),
]


def build_query(cat: str) -> str:
    return f"cat:{cat}"


def arxiv_polite_headers() -> dict[str, str]:
    # Put your email if you want; arXiv appreciates identifiable UA.
    return {
        "User-Agent": "arxiv-sampler/1.0 (+https://example.com; mailto:you@example.com)"
    }


def fetch_entries(
    cat: str,
    start: int,
    max_results: int,
    sort_by: str = "submittedDate",
    sort_order: str = "descending",
    timeout_s: int = 25,
) -> list[dict[str, Any]]:
    params = {
        "search_query": build_query(cat),
        "start": start,
        "max_results": max_results,
        "sortBy": sort_by,
        "sortOrder": sort_order,
    }

    r = requests.get(
        ARXIV_API, params=params, headers=arxiv_polite_headers(), timeout=timeout_s
    )
    r.raise_for_status()

    feed = feedparser.parse(r.text)
    out: list[dict[str, Any]] = []

    for e in feed.entries:
        cats = [
            t["term"]
            for t in getattr(e, "tags", [])
            if isinstance(t, dict) and "term" in t
        ]
        pdf = None
        for l in getattr(e, "links", []) or []:
            if getattr(l, "type", "") == "application/pdf":
                pdf = getattr(l, "href", None)
                break

        out.append(
            {
                "title": " ".join(e.title.split()),
                "abstract": " ".join(e.summary.split()),
                "arxiv_url": e.id,
                "arxiv_id": extract_arxiv_id(e.id),
                "published": getattr(e, "published", ""),
                "updated": getattr(e, "updated", ""),
                "authors": [a.name for a in getattr(e, "authors", [])]
                if getattr(e, "authors", None)
                else [],
                "categories": cats,
                "pdf_url": pdf,
            }
        )

    return out


def extract_arxiv_id(arxiv_url: str) -> str:
    """
    e.g. "http://arxiv.org/abs/2401.01234v2" -> "2401.01234v2"
         "http://arxiv.org/abs/math/0301234v1" -> "math/0301234v1"
    """
    m = re.search(r"/abs/(.+)$", arxiv_url)
    return m.group(1) if m else arxiv_url


def safe_id_for_filename(arxiv_id: str) -> str:
    # make "math/0301234v1" safe on all filesystems
    return arxiv_id.replace("/", "_")


def choose_random_samples(
    cat: str,
    k: int,
    pool_size: int,
    max_start: int,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    if seed is not None:
        random.seed(seed + hash(cat) % 10_000_000)

    # Pick a random page offset within a window.
    start = random.randint(0, max_start)

    entries = fetch_entries(cat=cat, start=start, max_results=pool_size)
    if not entries:
        return []

    if k >= len(entries):
        random.shuffle(entries)
        return entries[:k]

    return random.sample(entries, k)


def write_samples(
    outdir: Path,
    cat: str,
    category_name: str,
    samples: list[dict[str, Any]],
) -> None:
    cat_dir = outdir / cat
    cat_dir.mkdir(parents=True, exist_ok=True)

    fetched_at = datetime.now(timezone.utc).isoformat()

    for i, s in enumerate(samples, start=1):
        arxiv_id = s.get("arxiv_id") or extract_arxiv_id(s.get("arxiv_url", "unknown"))
        fname_id = safe_id_for_filename(arxiv_id)
        out_path = cat_dir / f"{fname_id}-{i}.json"

        payload = {
            "category": cat,
            "category_name": category_name,
            "sample_num": i,
            "fetched_at_utc": fetched_at,
            **s,
        }

        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fetch random arXiv abstracts from specific categories and save to JSON files."
    )
    ap.add_argument(
        "--per-category", type=int, default=100, help="Number of samples per category."
    )
    ap.add_argument(
        "--pool-size",
        type=int,
        default=50,
        help="How many results to fetch per random page.",
    )
    ap.add_argument(
        "--max-start",
        type=int,
        default=2000,
        help="Max random start offset (higher = broader randomness, less recent).",
    )
    ap.add_argument(
        "--outdir",
        type=str,
        default="samples",
        help="Output directory (default: samples).",
    )
    ap.add_argument(
        "--seed", type=int, default=None, help="Random seed (reproducible runs)."
    )
    ap.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds to sleep between category requests (politeness).",
    )
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for idx, category in enumerate(CATEGORIES):
        samples = choose_random_samples(
            cat=category.name,
            k=max(1, args.per_category),
            pool_size=max(1, args.pool_size),
            max_start=max(0, args.max_start),
            seed=args.seed,
        )
        if not samples:
            print(
                f"[WARN] No results for {category.name} (try lowering --max-start or increasing --pool-size)."
            )
        else:
            write_samples(
                outdir=outdir,
                cat=category.name,
                category_name=category.shortening,
                samples=samples,
            )
            print(
                f"[OK] Wrote {len(samples)} samples for {category.name} -> {outdir / category.name}"
            )

        if args.delay and idx != len(CATEGORIES) - 1:
            time.sleep(args.delay)


if __name__ == "__main__":
    main()
