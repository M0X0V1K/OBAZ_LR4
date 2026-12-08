import csv
import os
import re
from collections import Counter
from pathlib import Path

from wsd import RuWordNet, analyze


def main():
    folder = Path(__file__).resolve().parent / "test"
    with (folder / "rusemcor_sense_tuples.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))

    sentence_ids = list(dict.fromkeys(row["sentence_uri"] for row in rows))
    while True:
        answer = input(f"Сколько первых предложений проверить? Enter — все {len(sentence_ids)}: ").strip()
        if not answer:
            break
        if answer.isdecimal() and 1 <= int(answer) <= len(sentence_ids):
            sentence_ids = sentence_ids[:int(answer)]
            selected = set(sentence_ids)
            rows = [row for row in rows if row["sentence_uri"] in selected]
            break
        print(f"Введите число от 1 до {len(sentence_ids)} или нажмите Enter.")

    total = len(rows)
    print(f"Предложений: {len(sentence_ids)}. Размеченных слов: {total}.")
    print(f"Проверено слов: 0/{total}", end="", flush=True)
    counts = Counter((r["sentence_uri"], r["word"]) for r in rows)
    seen = Counter()
    db = RuWordNet()
    correct = 0
    results = []

    with open(os.devnull, "w", encoding="utf-8") as quiet:
        for i, row in enumerate(rows, 1):
            text, word = row["sentence_text"], row["word"]
            gold = row["rwn_synset_id"]
            key = (row["sentence_uri"], word)
            predicted = None
            note = "Нет однозначного ответа"

            # В CSV нет смещений. Одинаковые словоформы размечены по порядку.
            pattern = r"(?<!\w)" + re.escape(word) + r"(?!\w)"
            matches = list(re.finditer(pattern, text)) if word else []
            if len(matches) == counts[key]:
                match = matches[seen[key]]
                text = text[:match.start()] + "**" + word + "**" + text[match.end():]
                try:
                    predicted = analyze(text, db, quiet)
                except ValueError as error:
                    note = str(error)
            else:
                note = "По разметке нельзя определить позицию слова"
            seen[key] += 1

            correct += predicted == gold
            status = "верно" if predicted == gold else "ошибка"
            results.append(f"{i}. {text}\nСлово: {word} | Эталон: {gold} "
                           f"({row['rwn_synset_name']}) | Ответ: {predicted or note} | {status}\n")

            print(f"\rПроверено слов: {i}/{total} ({i / total:.1%})", end="", flush=True)

    print()
    accuracy = f"{correct / total:.2%}" if total else "нет примеров"
    with (folder / "t_output.txt").open("w", encoding="utf-8") as out:
        print(f"Точность: {accuracy} ({correct} из {total})", file=out)
        print(f"Предложений: {len(sentence_ids)}. Размеченных слов: {total}.\n", file=out)
        out.write("\n".join(results))


if __name__ == "__main__":
    main()
