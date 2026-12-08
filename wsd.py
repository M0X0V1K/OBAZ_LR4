from pathlib import Path
import re
from functools import lru_cache

from pymorphy3 import MorphAnalyzer
from ruwordnet import RuWordNet

WORD = r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*"
STOP = set("я ты он она оно мы вы они это этот свой мой весь себя кто что который какой либо либо-либо быть и а но или да за на к из от по у под при над с со в во для без до о об же бы не как чем чего-либо что-либо какой-либо".split())
morph = MorphAnalyzer()


@lru_cache(maxsize=30000)
def lemma(word):
    return morph.parse(word.lower())[0].normal_form.replace("ё", "е")


def tokens(text):
    return tuple(t for w in re.findall(WORD, text or "") if (t := lemma(w)) not in STOP)


def split_mark(text):
    match = re.fullmatch(r"(.*?)\*\*(" + WORD + r")\*\*(.*?)", text, re.S)
    if not match or "**" in match[1] + match[3]:
        raise ValueError("Отметьте ровно одно русское слово двойными звёздочками, например **оценку**.")
    return match[1], lemma(match[2]), match[3]


def overlap(left, right):
    used_left, used_right, hits = set(), set(), []
    for size in range(min(len(left), len(right)), 0, -1):
        for i in range(len(left) - size + 1):
            span = range(i, i + size)
            if not used_left.isdisjoint(span):
                continue
            phrase = left[i:i + size]
            for j in range(len(right) - size + 1):
                other = range(j, j + size)
                if used_right.isdisjoint(other) and phrase == right[j:j + size]:
                    used_left.update(span)
                    used_right.update(other)
                    hits.append(phrase)
                    break
    return sum(len(hit) ** 2 for hit in hits), hits


def descriptions(node, target):
    fields = [node.title, node.definition] + [sense.name for sense in node.senses]
    result = set()
    for field in fields:
        part = []
        for token in (*tokens(field), target):
            if token == target:
                if part:
                    result.add(tuple(part))
                part = []
            else:
                part.append(token)
    return sorted(result)

# RuWordNet
def clues(before, after, db, target):
    for side in (before, after):
        for fragment in re.findall(r"[А-Яа-яЁё\s-]+", side):
            words = [lemma(w) for w in re.findall(WORD, fragment)]
            i = 0
            while i < len(words):
                if words[i] in STOP or words[i] == target:
                    i += 1
                    continue
                for size in range(min(3, len(words) - i), 0, -1):
                    phrase = tuple(words[i:i + size])
                    if target in phrase:
                        continue
                    nodes = db.get_synsets(" ".join(phrase))
                    if nodes or size == 1:
                        break
                forms = {tuple(w for w in phrase if w not in STOP)}
                for node in nodes:
                    if node.part_of_speech == "N":
                        title = tokens(node.title)
                        if target not in title:
                            forms.add(title)
                yield " ".join(phrase), sorted(forms)
                i += size

# n^2*k   | n - количество совпадений в определении, k - количество баллов за ранг
def rank(node, context, target):
    signatures = {desc: 1 for neighbor in node.hypernyms + node.hyponyms
                  for desc in descriptions(neighbor, target)}
    signatures.update({desc: 4 for desc in descriptions(node, target)})
    evidence = []
    vocab = {w for desc in signatures for w in desc}
    for clue, forms in context:
        best = (0, "", "", "")
        for form in forms:
            shared = vocab.intersection(form)
            if not shared:
                continue
            for desc, weight in signatures.items():
                if shared.isdisjoint(desc):
                    continue
                value, hits = overlap(form, desc)
                detail = " + ".join(" ".join(p) for p in hits)
                best = max(best, (value * weight, detail, " ".join(form), " ".join(desc)))
        if best[0]:
            evidence.append((clue, *best))
    return sum(row[1] for row in evidence), evidence


def analyze(text, db, output):
    before, target, after = split_mark(text)
    nodes = {s.id: s for s in db.get_synsets(target)}
    if not nodes:
        raise ValueError(f'В RuWordNet нет значения для «{target}».')
    context = list(clues(before, after, db, target))
    print("Лемма:", target, "\nКонтекст:", ", ".join(word for word, _ in context) or "пуст", file=output)
    rows = sorted([(rank(s, context, target), s) for s in nodes.values()],
                  key=lambda r: (-r[0][0], r[1].id))
    for (score, evidence), node in rows:
        print(f"\n{score} балл. | {node.title} [{node.id}]", file=output)
        for clue, value, hits, form, desc in evidence:
            print(f"  {clue}: «{form}» ↔ «{desc}»; совпало «{hits}» (+{value})", file=output)
    (score, _), winner = rows[0]
    if len(rows) > 1 and (not score or rows[1][0][0] == score):
        print("\nОднозначного ответа нет. Добавьте уточняющие слова.", file=output)
        return None
    if len(rows) == 1:
        print("\nВ тезаурусе единственный кандидат.", file=output)
    print("\nВыбрано:", winner.title, f"[{winner.id}]", file=output)
    print("Определение:", winner.definition or "в словаре отсутствует", file=output)
    synonyms = {s.name.lower() for s in winner.senses if s.lemma.lower().replace("ё", "е") != target}
    for label, values in [("Синонимы", synonyms),
                          ("Гиперонимы", {s.title.lower() for s in winner.hypernyms}),
                          ("Гипонимы", {s.title.lower() for s in winner.hyponyms})]:
        print(label + ":", ", ".join(sorted(values)) or "нет в словаре", file=output)
    return winner.id


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    with (folder / "output.txt").open("w", encoding="utf-8") as output:
        try:
            text = (folder / "input.txt").read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            print("Поместите input.txt рядом с wsd.py.", file=output)
        except UnicodeDecodeError:
            print("Сохраните input.txt в кодировке UTF-8.", file=output)
        else:
            try:
                analyze(text, RuWordNet(), output)
            except FileNotFoundError:
                print("Загрузите базу командой python -m ruwordnet download", file=output)
            except ValueError as exc:
                print(exc, file=output)
