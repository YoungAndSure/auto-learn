"""Resolve an explicit reading interval against the author order before planning."""

import re


def numeral(value):
    if value.isdigit():
        return int(value)
    digits = "零一二三四五六七八九"
    if "十" in value:
        tens, ones = value.split("十", 1)
        if tens in digits and ones in digits:
            return digits.index(tens or "一") * 10 + digits.index(ones or "零")
    return digits.index(value) if value in digits else None


NUMBER = r"[0-9零一二三四五六七八九十]+"
CHAPTER = rf"第\s*({NUMBER})\s*章"


def requested(config):
    goal = config.get("goal", "")
    start, end = config.get("start_at", ""), config.get("end_at", "")
    if not start:
        match = re.search(r"从\s*(" + CHAPTER + r")", goal)
        start = match[1] if match else ""
    if not end:
        match = re.search(r"(?:读到|至|到|直到)\s*(" + CHAPTER + r")", goal)
        end = match[1] if match else ""
    return start, end


def resolve(rows, value, last=False):
    if not value:
        return len(rows) - 1 if last else 0
    candidates = []
    chapter = re.fullmatch(CHAPTER, value)
    for i, row in enumerate(rows):
        title = row["title"].strip()
        if row["id"] == value:
            return i
        if chapter:
            root = row["chapter"].split(" / ")[0] or title
            match = re.match(CHAPTER, root) or re.match(
                r"^(?:Chapter\s+)?(\d+)(?:[.:：]?\s+|$)", root, re.IGNORECASE
            )
            if match and numeral(match[1]) == numeral(chapter[1]):
                candidates.append(i)
        elif title.casefold() == value.casefold() or title.startswith(value + " "):
            candidates.append(i)
    if not candidates or (len(candidates) > 1 and not chapter):
        raise ValueError("起止位置不唯一或没有匹配项，请用目录中的单元编号指定范围。")
    if (
        chapter
        and len(candidates) > 1
        and candidates != list(range(candidates[0], candidates[-1] + 1))
    ):
        raise ValueError("找到多个同名章节，请确认目录中的起止编号。")
    return candidates[-1] if last else candidates[0]


def select(rows, start, end):
    a, b = resolve(rows, start), resolve(rows, end, True)
    if a > b:
        raise ValueError("学习起点不能晚于终点。")
    return rows[a : b + 1]
