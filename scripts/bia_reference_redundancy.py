"""Estatísticas e redundância da referência do BIA (Seção 3.2 do artigo).

Grava o número de triplas por sentença (média, mediana, máximo) e as sentenças
com duas variantes da mesma proposição.

Duas triplas de referência da mesma sentença são variantes da mesma proposição
quando a sequência de palavras de uma (arg1 + rel + arg2) é subsequência da sequência
da outra e o arg1 de uma é subsequência do arg1 da outra; isso cobre fronteira
deslocada (``é | afiliada a X`` vs ``é afiliada a | X``) e expansão (``Berlim`` vs
``Berlim com um amigo``) e respeita a ordem das palavras.

Uso:
    python scripts/bia_reference_redundancy.py --output outputs/benchmark/metrics/bia_reference_redundancy.json
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
import unicodedata
from collections import OrderedDict
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.benchmark.corpus import load_bia  # noqa: E402
from src.benchmark.runtime import now_iso, write_json  # noqa: E402


def words(s) -> list[str]:
    s = unicodedata.normalize("NFD", str(s).lower()).encode("ascii", "ignore").decode("utf-8")
    return re.sub(r"[^\w\s]", "", s).split()


def subseq(a: list[str], b: list[str]) -> bool:
    it = iter(b)
    return all(x in it for x in a)


def variants(x: tuple, y: tuple) -> bool:
    sx, sy = words(" ".join(x)), words(" ".join(y))
    ax, ay = words(x[0]), words(y[0])
    return (subseq(sx, sy) and subseq(ax, ay)) or (subseq(sy, sx) and subseq(ay, ax))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", type=Path, default=REPO / "data/bia_gold_sentences.jsonl")
    p.add_argument("--output", type=Path, default=REPO / "outputs/benchmark/metrics/bia_reference_redundancy.json")
    args = p.parse_args(argv)

    by_sentence: OrderedDict[str, list[tuple]] = OrderedDict()
    for s in load_bia(args.gold):
        by_sentence.setdefault(s.sentence, []).extend((g.arg1, g.rel, g.arg2) for g in s.gold)
    redundant = sum(any(variants(x, y) for x, y in combinations(rows, 2)) for rows in by_sentence.values())
    counts = [len(rows) for rows in by_sentence.values()]
    result = {
        "created_at": now_iso(),
        "n_sentences": len(by_sentence),
        "n_gold": sum(counts),
        "gold_per_sentence_mean": sum(counts) / len(counts),
        "gold_per_sentence_median": statistics.median(counts),
        "gold_per_sentence_max": max(counts),
        "redundant_sentences": redundant,
        "redundant_sentence_pct": redundant / len(by_sentence) * 100,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(f"BIA: {redundant}/{len(by_sentence)} sentenças com variantes ({result['redundant_sentence_pct']:.1f}%)")
    print(f"-> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
