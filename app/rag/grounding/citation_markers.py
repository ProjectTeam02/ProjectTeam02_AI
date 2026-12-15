# 파일 역할: 답변의 출처 표기를 찾아 근거 인용으로 읽는 단일 정의입니다.
"""Read citation markers written by the tutor model.

검증기(CitationValidator), 파이프라인(보류 시 표기 제거), 근거 블록의 이전 대화
정리가 이 정의 하나를 쓴다.

읽는 표기는 두 가지다.
- 번호 표기 ``[출처: N]``: N이 이 요청의 근거 블록에 실제로 실린 번호일 때만 그
  근거의 인용으로 읽는다. 번호와 근거의 대응은 요청마다 근거 블록을 만들 때 정해지고
  저장하거나 재사용하지 않는다.
- 긴 표기 ``[출처: 문서ID/청크ID]``: 검색된 근거의 (문서 ID, 청크 ID)와 글자
  그대로 같을 때만 읽는다. 대소문자 무시·앞부분 일치·비슷한 ID 찾기는 하지 않는다.

두 표기의 모양 차이는 읽는다: 한 표기 안의 여러 인용(쉼표, 세미콜론, 공백), 소괄호나
괄호 없는 표기, 끝에 붙은 마침표·쉼표·괄호, 전각 콜론, "/" 양옆 공백, 번호 뒤의 "번",
"인용표기=", "문서ID=", "청크ID=" 항목 이름.

읽지 않는 것: 근거 블록에 없는 번호, 글자가 다른 ID, 문서 ID나 청크 ID 하나만 적은 것,
자료 이름이나 URL만 적은 것. 번호(숫자만)나 ID처럼 보이는 토큰(영문·숫자가 있고 "/"
또는 ":"가 있음)이 일치하지 않으면 없는 ID로 센다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from app.rag.retrieval.types import RetrievedDocument

STANDARD_FORMAT = "[출처: {document_id}/{chunk_id}]"
LABEL_FORMAT = "[출처: {number}]"

_MARKER = re.compile(r"(?:출처|source)\s*[:：]", re.IGNORECASE)
_OPENERS = {"[": "]", "(": ")", "（": "）", "【": "】"}
_LABEL = re.compile(r"(?:문서\s*ID|청크\s*ID|인용표기)\s*[=:：]", re.IGNORECASE)
_LEADING_LABEL = re.compile(r"인용표기\s*[=:：]\s*$")
_SEPARATORS = r"\s,;，；、"
# ID 앞뒤에 올 수 있는 글자. 이 밖의 글자가 붙어 있으면
# 더 긴 ID의 일부로 보고 읽지 않는다.
_BEFORE = r"(?<![^" + _SEPARATORS + r"\[\(（【*'\"`])"
_AFTER = r"(?![^" + _SEPARATORS + r"\]\)）】*'\"`.。])"
_TOKEN = re.compile(
    r"[^" + _SEPARATORS + r"]+(?:\s*/\s*[^" + _SEPARATORS + r"]+)*"
)
_TOKEN_STRIP = ".,。)]）】*'\"`([（【"
_NUMBER = re.compile(r"^(\d{1,4})\s*번?$")
_URL = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")
_TRAILING_PUNCT = re.compile(r"[.,。]*")

Key = tuple[str, str]
Labels = Mapping[int, Key]


@dataclass(frozen=True, slots=True)
class CitationMarker:
    """답변 안의 출처 표기 하나. start/end는 표준 형태로 바꿀 때 덮어쓸 범위다."""

    start: int
    end: int
    references: tuple[Key, ...]
    # 일치하지 않은 번호·ID 토큰과, 그 토큰의 문서 ID가 검색 결과에 있는지.
    unknown: tuple[str, ...]
    unknown_known_document: tuple[bool, ...]
    # 문서·청크 단위로 합치기 전, 이번 근거 블록에서 실제로 읽은 번호만 보관한다.
    numbers: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class CitationParse:
    markers: tuple[CitationMarker, ...]

    @property
    def references(self) -> list[Key]:
        return [key for marker in self.markers for key in marker.references]

    @property
    def unknown(self) -> list[str]:
        return [item for marker in self.markers for item in marker.unknown]

    @property
    def unknown_known_document(self) -> list[bool]:
        return [
            flag for marker in self.markers for flag in marker.unknown_known_document
        ]


def citation_labels(documents: Iterable[RetrievedDocument]) -> dict[int, Key]:
    """근거 블록 순서대로 1부터 매긴 번호 → (문서 ID, 청크 ID)."""
    return {
        number: document.citation_key()
        for number, document in enumerate(documents, start=1)
    }


def parse_citations(
    answer: str,
    sources: Iterable[RetrievedDocument] = (),
    labels: Labels | None = None,
) -> CitationParse:
    """Find every citation marker and read it against ``sources``/``labels``."""
    keys = list(dict.fromkeys(source.citation_key() for source in sources))
    known = set(keys)
    # 번호는 이 요청의 근거로 대응되는 것만 쓴다.
    usable_labels = {n: key for n, key in (labels or {}).items() if key in known}
    starts = list(_MARKER.finditer(answer))
    markers = []
    for index, match in enumerate(starts):
        limit = starts[index + 1].start() if index + 1 < len(starts) else len(answer)
        markers.append(_read_marker(answer, match, limit, keys, usable_labels))
    return CitationParse(tuple(markers))


def strip_citation_markers(
    answer: str,
    sources: Iterable[RetrievedDocument] = (),
    labels: Labels | None = None,
    *,
    when: Callable[[CitationMarker], bool] | None = None,
) -> str:
    """Remove marker spans (all, or those for which ``when`` is true)."""
    parsed = parse_citations(answer, sources, labels)
    selected = [m for m in parsed.markers if when is None or when(m)]
    return _replace(answer, [(m.start, m.end, "") for m in selected])


def normalize_citations(
    answer: str, parsed: CitationParse, *, drop_unknown: bool = False
) -> str:
    """Rewrite read markers into ``[출처: 문서ID/청크ID]``, one per cited source.

    A source cited more than once is written only at its first marker. A marker
    whose sources were all written earlier is removed with one preceding space.
    A marker with no readable citation is left as it is. With ``drop_unknown``,
    numbers/IDs that matched no evidence are left out, and a marker holding only
    such items is removed. No other text changes.
    """
    seen: set[Key] = set()
    replacements = []
    for marker in parsed.markers:
        if not marker.references:
            if drop_unknown and marker.unknown:
                start = marker.start
                if start > 0 and answer[start - 1] in " \t":
                    start -= 1
                replacements.append((start, marker.end, ""))
            continue
        fresh = [key for key in dict.fromkeys(marker.references) if key not in seen]
        seen.update(fresh)
        standard = " ".join(
            STANDARD_FORMAT.format(document_id=document_id, chunk_id=chunk_id)
            for document_id, chunk_id in fresh
        )
        start = marker.start
        if not standard and start > 0 and answer[start - 1] in " \t":
            start -= 1
        replacements.append((start, marker.end, standard))
    return _replace(answer, replacements)


def _replace(answer: str, replacements: list[tuple[int, int, str]]) -> str:
    for start, end, text in sorted(replacements, key=lambda item: -item[0]):
        answer = answer[:start] + text + answer[end:]
    return answer


def _read_marker(
    answer: str,
    match: re.Match[str],
    limit: int,
    keys: list[Key],
    labels: Labels,
) -> CitationMarker:
    # 여는 괄호: 표기 바로 앞(공백과 굵게 표시 "*"는 건너뜀)
    position = match.start() - 1
    while position >= 0 and answer[position] in " \t*":
        position -= 1
    opener = answer[position] if position >= 0 else ""
    span_start = match.start()
    body_start = match.end()
    closer_at = -1
    if opener in _OPENERS:
        span_start = position
        closer_at = answer.find(_OPENERS[opener], body_start, limit)
    if closer_at >= 0:
        body_end = closer_at
    else:
        # 괄호가 없으면 표기 뒤 첫 줄(줄바꿈 바로 뒤에 ID가 오는 경우 포함)까지 본다.
        first = body_start
        while first < limit and answer[first].isspace():
            first += 1
        newline = answer.find("\n", first, limit)
        body_end = newline if newline >= 0 else limit
    body = answer[body_start:body_end]
    references, unknown, flags, last_end, numbers = _read_body(body, keys, labels)

    if closer_at >= 0:
        span_end = closer_at + 1
    elif last_end is not None:
        span_end = body_start + last_end
        span_end += _TRAILING_PUNCT.match(answer, span_end).end() - span_end
    else:
        span_end = match.end()
    # 표기를 감싼 굵게 표시와 근거 블록의 "인용표기=" 항목 이름도 표기의 일부로 본다.
    while span_start > 0 and answer[span_start - 1] == "*":
        span_start -= 1
    label = _LEADING_LABEL.search(answer, 0, span_start)
    if label:
        span_start = label.start()
    while span_end < len(answer) and answer[span_end] == "*":
        span_end += 1
    return CitationMarker(
        span_start, span_end, tuple(references), tuple(unknown), tuple(flags),
        tuple(numbers),
    )


def _read_body(
    body: str, keys: list[Key], labels: Labels
) -> tuple[list[Key], list[str], list[bool], int | None, list[int]]:
    # 항목 이름은 같은 길이의 공백으로 바꿔 위치를 유지한다.
    text = _LABEL.sub(lambda m: " " * len(m.group()), body)
    found: list[tuple[int, Key]] = []
    numbers: list[int] = []
    unknown: list[str] = []
    flags: list[bool] = []
    last_end: int | None = None

    def blank(hit: re.Match[str]) -> None:
        nonlocal text, last_end
        last_end = max(last_end or 0, hit.end())
        text = text[: hit.start()] + " " * (hit.end() - hit.start()) + text[
            hit.end() :
        ]

    # 1) 긴 표기. 긴 것부터 찾아 짧은 ID가 긴 ID의 일부와 겹치지 않게 한다.
    for key in sorted(keys, key=lambda k: -(len(k[0]) + len(k[1]))):
        document_id, chunk_id = key
        pattern = re.escape(document_id) + r"\s*/\s*" + re.escape(chunk_id)
        for hit in list(re.finditer(_BEFORE + pattern + _AFTER, text)):
            found.append((hit.start(), key))
            blank(hit)

    known_documents = {key[0] for key in keys}
    known_ids = known_documents | {key[1] for key in keys}
    # 2) 아는 문서 ID 뒤에 다른 청크 ID가 붙은 것.
    #    문서 ID에 공백이 있어도 한 인용으로 센다.
    for document_id in sorted(known_documents, key=len, reverse=True):
        pattern = _BEFORE + re.escape(document_id) + r"\s*/\s*[^" + _SEPARATORS + "]+"
        for hit in list(re.finditer(pattern, text)):
            unknown.append(re.sub(r"\s*/\s*", "/", hit.group()).rstrip(_TOKEN_STRIP))
            flags.append(True)
            blank(hit)
    # 3) 남은 토큰: 번호, 또는 ID처럼 보이는 것.
    for token_match in _TOKEN.finditer(text):
        token = token_match.group().strip(_TOKEN_STRIP)
        number = _NUMBER.match(token)
        if number:
            label_number = int(number.group(1))
            key = labels.get(label_number)
            if key is not None:
                numbers.append(label_number)
                found.append((token_match.start(), key))
            else:
                unknown.append(token)
                flags.append(False)
            last_end = max(last_end or 0, token_match.end())
            continue
        token = re.sub(r"\s*/\s*", "/", token)
        if (
            not token
            or _URL.match(token)
            or not _ASCII_ALNUM.search(token)
            or token in known_ids
            or ("/" not in token and ":" not in token)
        ):
            continue
        unknown.append(token)
        if "/" in token:
            flags.append(any(token.startswith(d + "/") for d in known_documents))
        else:
            flags.append(any(d in token for d in known_documents))
        last_end = max(last_end or 0, token_match.end())
    references = [key for _, key in sorted(found, key=lambda item: item[0])]
    return references, unknown, flags, last_end, numbers
