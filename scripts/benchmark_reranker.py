"""Build and check a bilingual synthetic benchmark, then fit and evaluate v1."""
import json
import math
import random
from pathlib import Path

from maintidoc.reranker import MODEL, features, fit

TOPICS = [
    ("joint pompe P-101", "pump seal P-101"),
    ("vibration moteur M-202", "motor vibration M-202"),
    ("pression compresseur C-301", "compressor pressure C-301"),
    ("filtre hydraulique H-410", "hydraulic filter H-410"),
    ("fuite vanne V-501", "valve leakage V-501"),
    ("température roulement R-602", "bearing temperature R-602"),
    ("tension courroie B-701", "belt tension B-701"),
    ("calibrage capteur S-805", "sensor calibration S-805"),
    ("niveau réservoir T-901", "tank level T-901"),
    ("ventilation armoire E-204", "cabinet ventilation E-204"),
    ("lubrification engrenage G-315", "gear lubrication G-315"),
    ("débit échangeur X-420", "exchanger flow X-420"),
    ("refroidissement ventilateur F-433", "fan cooling F-433"),
]
TRAIN = (
    ("Comment contrôler {}", "How to check {}"),
    ("Procédure de diagnostic {}", "Troubleshooting procedure {}"),
    ("Manuel de maintenance {}", "Maintenance manual {}"),
    ("Contrôle après arrêt {}", "Check after shutdown {}"),
    ("Vérification périodique {}", "Routine inspection {}"),
    ("Fiche d’inspection {}", "Inspection sheet {}"),
    ("Procédure de remise en service {}", "Restart procedure {}"),
    ("Guide de dépannage {}", "Fault diagnosis guide {}"),
    ("Instruction opérateur {}", "Operator instructions {}"),
    ("Diagnostic avant intervention {}", "Diagnostics before repair {}"),
)
TEST = (
    ("Quel contrôle réaliser pour {}", "Which inspection applies to {}"),
    ("Où trouver les consignes pour {}", "Where are instructions for {}"),
)


def build(topics, templates):
    rows = []
    rng = random.Random(2026)
    for topic, terms in enumerate(topics):
        for pattern in templates:
            for lang, template in enumerate(pattern):
                other = rng.sample([n for n in range(len(topics)) if n != topic], 4)
                order = [topic, *other]
                rng.shuffle(order)
                rows.append({
                    "query": template.format(terms[lang]),
                    "topic": terms[0],
                    "candidates": [
                        {"topic": topics[n][0], "grade": 2 if n == topic else 0,
                         "text": ("Fiche technique / service manual : " + " / ".join(topics[n]))}
                        for n in order
                    ],
                })
    assert len({row["query"] for row in rows}) == len(rows)
    for row in rows:
        assert sum(c["grade"] > 0 for c in row["candidates"]) == 1
        assert all((c["topic"] == row["topic"]) == (c["grade"] == 2) for c in row["candidates"])
    return rows


def evaluate(rows, coefficients):
    ndcg, mrr = [], []
    for row in rows:
        candidates = row["candidates"]
        if coefficients is not None:
            candidates = sorted(enumerate(candidates), key=lambda pair: sum(
                w * x for w, x in zip(coefficients, features(row["query"], pair[1]["text"], pair[0]))
            ), reverse=True)
            candidates = [candidate for _, candidate in candidates]
        rank = next(i for i, candidate in enumerate(candidates, start=1) if candidate["grade"])
        ndcg.append(1 / math.log2(rank + 1) if rank <= 5 else 0)
        mrr.append(1 / rank if rank <= 10 else 0)
    return sum(ndcg) / len(ndcg), sum(mrr) / len(mrr)


def main():
    train, test = build(TOPICS[:8], TRAIN), build(TOPICS[8:], TEST)
    assert not ({r["topic"] for r in train} & {r["topic"] for r in test})
    count = sum(len(row["candidates"]) for row in train)
    assert 800 <= count <= 1500
    preferences = []
    for row in train:
        candidates = [(features(row["query"], c["text"], rank), c["grade"])
                      for rank, c in enumerate(row["candidates"])]
        relevant = next(xs for xs, grade in candidates if grade)
        preferences.extend(tuple(a - b for a, b in zip(relevant, xs))
                           for xs, grade in candidates if not grade)
    weights = fit(preferences)
    MODEL.write_text(json.dumps({"version": 1, "weights": weights}, indent=2) + "\n",
                     encoding="utf-8", newline="\n")
    data = Path("data/evaluation")
    data.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        (data / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8", newline="\n",
        )
    print(count, "paires d’adaptation vérifiées automatiquement")
    for name, vector in (("sans reranker", None), ("initial", (1, 0.5, 0.25, 1.2)),
                         ("adapté v1", weights)):
        ndcg, mrr = evaluate(test, vector)
        print(f"{name:15} nDCG@5 {ndcg:.4f}  MRR@10 {mrr:.4f}")


if __name__ == "__main__":
    main()
