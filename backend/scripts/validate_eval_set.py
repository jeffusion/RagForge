from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypedDict

import asyncpg


DATABASE_URL: Final[str] = "postgresql://rag:devpassword@localhost:5433/rag_qa"
EXPECTED_TOTAL: Final[int] = 50
EXPECTED_CATEGORY_COUNTS: Final[dict[str, int]] = {
    "routing": 12,
    "security": 8,
    "linux": 10,
    "protocol": 12,
    "monitoring": 8,
}
EXPECTED_DIFFICULTY_COUNTS: Final[dict[str, int]] = {
    "easy": 10,
    "medium": 25,
    "hard": 15,
}
VALID_CATEGORIES: Final[set[str]] = set(EXPECTED_CATEGORY_COUNTS)
VALID_DIFFICULTIES: Final[set[str]] = set(EXPECTED_DIFFICULTY_COUNTS)
CHINESE_CHAR_START: Final[str] = "\u4e00"
CHINESE_CHAR_END: Final[str] = "\u9fff"


class RawEvalQuestion(TypedDict):
    id: str
    question: str
    expected_answer: str
    relevant_chunk_ids: list[int]
    required_facts: list[str]
    forbidden_claims: list[str]
    difficulty: str
    category: str


@dataclass(frozen=True)
class EvalQuestion:
    identifier: str
    question: str
    expected_answer: str
    relevant_chunk_ids: tuple[int, ...]
    required_facts: tuple[str, ...]
    forbidden_claims: tuple[str, ...]
    difficulty: str
    category: str


def _eval_set_path() -> Path:
    return Path(__file__).resolve().parents[1] / "app" / "evaluation" / "eval_set.json"


def _contains_chinese(text: str) -> bool:
    return any(CHINESE_CHAR_START <= character <= CHINESE_CHAR_END for character in text)


def _parse_question(payload: RawEvalQuestion, index: int) -> EvalQuestion:
    return EvalQuestion(
        identifier=str(payload["id"]),
        question=str(payload["question"]),
        expected_answer=str(payload["expected_answer"]),
        relevant_chunk_ids=tuple(int(chunk_id) for chunk_id in payload["relevant_chunk_ids"]),
        required_facts=tuple(str(fact) for fact in payload["required_facts"]),
        forbidden_claims=tuple(str(claim) for claim in payload["forbidden_claims"]),
        difficulty=str(payload["difficulty"]),
        category=str(payload["category"]),
    )


def _load_eval_set(path: Path) -> list[EvalQuestion]:
    with path.open("r", encoding="utf-8") as file:
        raw_payload = json.load(file)

    if not isinstance(raw_payload, list):
        raise ValueError("eval_set.json 顶层必须是数组")

    questions: list[EvalQuestion] = []
    for index, raw_question in enumerate(raw_payload, start=1):
        if not isinstance(raw_question, dict):
            raise ValueError(f"第 {index} 条记录不是对象")
        questions.append(_parse_question(raw_question, index))
    return questions


def _validate_structure(questions: list[EvalQuestion]) -> list[str]:
    errors: list[str] = []
    if len(questions) != EXPECTED_TOTAL:
        errors.append(f"题目总数错误: 期望 {EXPECTED_TOTAL}，实际 {len(questions)}")

    identifiers = [question.identifier for question in questions]
    duplicate_ids = [identifier for identifier, count in Counter(identifiers).items() if count > 1]
    if duplicate_ids:
        errors.append(f"存在重复题目 ID: {', '.join(sorted(duplicate_ids))}")

    for question in questions:
        if not question.identifier.startswith("eval_"):
            errors.append(f"{question.identifier}: ID 必须以 eval_ 开头")
        if not question.question.strip():
            errors.append(f"{question.identifier}: question 不能为空")
        if not _contains_chinese(question.question):
            errors.append(f"{question.identifier}: question 需要包含中文")
        if not question.expected_answer.strip():
            errors.append(f"{question.identifier}: expected_answer 不能为空")
        if not question.relevant_chunk_ids:
            errors.append(f"{question.identifier}: relevant_chunk_ids 不能为空")
        if any(chunk_id <= 0 for chunk_id in question.relevant_chunk_ids):
            errors.append(f"{question.identifier}: relevant_chunk_ids 必须为正整数")
        if not question.required_facts:
            errors.append(f"{question.identifier}: required_facts 不能为空")
        if not question.forbidden_claims:
            errors.append(f"{question.identifier}: forbidden_claims 不能为空")
        if question.difficulty not in VALID_DIFFICULTIES:
            errors.append(f"{question.identifier}: difficulty 非法: {question.difficulty}")
        if question.category not in VALID_CATEGORIES:
            errors.append(f"{question.identifier}: category 非法: {question.category}")
    return errors


def _validate_distribution(questions: list[EvalQuestion]) -> list[str]:
    errors: list[str] = []
    category_counts = Counter(question.category for question in questions)
    difficulty_counts = Counter(question.difficulty for question in questions)

    for category, expected_count in EXPECTED_CATEGORY_COUNTS.items():
        actual_count = category_counts.get(category, 0)
        if actual_count != expected_count:
            errors.append(f"类别分布错误: {category} 期望 {expected_count}，实际 {actual_count}")

    for difficulty, expected_count in EXPECTED_DIFFICULTY_COUNTS.items():
        actual_count = difficulty_counts.get(difficulty, 0)
        if actual_count != expected_count:
            errors.append(f"难度分布错误: {difficulty} 期望 {expected_count}，实际 {actual_count}")

    return errors


async def _validate_database(questions: list[EvalQuestion]) -> list[str]:
    errors: list[str] = []
    connection = await asyncpg.connect(DATABASE_URL)
    try:
        all_chunk_ids = sorted({chunk_id for question in questions for chunk_id in question.relevant_chunk_ids})
        rows = await connection.fetch(
            "SELECT id, content FROM chunks WHERE id = ANY($1::int[])",
            all_chunk_ids,
        )
        found_chunk_ids = {int(row["id"]) for row in rows}
        missing_chunk_ids = [str(chunk_id) for chunk_id in all_chunk_ids if chunk_id not in found_chunk_ids]
        if missing_chunk_ids:
            errors.append(f"数据库中不存在这些 chunk_id: {', '.join(missing_chunk_ids)}")

        for question in questions:
            for claim in question.forbidden_claims:
                matching_row = await connection.fetchrow(
                    "SELECT id FROM chunks WHERE content ILIKE '%' || $1 || '%' LIMIT 1",
                    claim,
                )
                if matching_row is not None:
                    errors.append(
                        f"{question.identifier}: forbidden_claim 命中了数据库 chunk {matching_row['id']}: {claim}"
                    )
    finally:
        await connection.close()
    return errors


def _print_summary(questions: list[EvalQuestion]) -> None:
    category_counts = Counter(question.category for question in questions)
    difficulty_counts = Counter(question.difficulty for question in questions)
    print(f"题目总数: {len(questions)}")
    print("类别分布:")
    for category in sorted(EXPECTED_CATEGORY_COUNTS):
        print(f"  - {category}: {category_counts.get(category, 0)}")
    print("难度分布:")
    for difficulty in ["easy", "medium", "hard"]:
        print(f"  - {difficulty}: {difficulty_counts.get(difficulty, 0)}")


async def _run() -> int:
    eval_set_path = _eval_set_path()
    try:
        questions = _load_eval_set(eval_set_path)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(f"加载 eval_set.json 失败: {error}", file=sys.stderr)
        return 1

    errors = [*_validate_structure(questions), *_validate_distribution(questions)]
    try:
        errors.extend(await _validate_database(questions))
    except Exception as error:  # noqa: BLE001
        print(f"数据库校验失败: {error}", file=sys.stderr)
        return 1

    _print_summary(questions)
    if errors:
        print("发现以下问题:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print("校验通过")
    return 0


def main() -> int:
    return asyncio.run(_run())


if __name__ == "__main__":
    raise SystemExit(main())
