"""단어 겹침으로 구별하기 어려운 기회비용의 비교 대상 뒤바뀜을 확인한다."""

import re

from app.rag.grounding.citation_markers import strip_citation_markers
from app.rag.retrieval.types import RetrievedDocument

# '선택한 대안의 가치가 아니에요'처럼 오개념을 바로잡는 문장이나 질문은
# 보류하지 않는다. 확인한 두 가지 단정 표현으로 검사 범위를 제한한다.
_CHOSEN_VALUE = re.compile(
    r"(?:기회비용(?:은|이란)|기회비용에서[^.!?]{1,80}이유는)"
    r"선택한대안(?:의|에서얻을수있(?:는|었던))(?:최선의)?가치"
    r"(?:를기준으로(?:합니다|해요|한다|하기때문입니다|하기때문이에요)"
    r"|입니다|예요|다)$"
)
_SUM = re.compile(
    r"기회비용(?:은|이란)포기한(?:두|모든|여러)?대안(?:들)?의가치"
    r"(?:의합|를(?:모두)?더한값)(?:입니다|이에요|이다)$"
)


def has_forgone_alternative(content: str) -> bool:
    """기회비용이라는 제목만으로는 대안에 관한 설명을 추가하지 않는다."""
    text = "".join(content.split())
    return "기회비용" in text and ("선택하지않은" in text or "포기한" in text)


def contradicts_opportunity_cost(
    answer: str, sources: list[RetrievedDocument]
) -> bool:
    """승인된 인용에 해당 정의가 있을 때만 반대되는 단정을 보류한다."""
    if "기회비용" not in answer:
        return False
    # 물음표와 따옴표는 남겨 확인 질문이나 인용된 오개념을 단정으로 세지 않는다.
    plain = strip_citation_markers(answer).replace("**", "").strip()
    claims = [
        "".join(sentence.rstrip(".!").split())
        for sentence in re.split(r"(?<=[.!?])\s+", plain)
        if "기회비용" in sentence
    ]
    for source in sources:
        if has_forgone_alternative(source.content):
            if any(_CHOSEN_VALUE.search(claim) for claim in claims):
                return True
            if "가치를더하지않" in "".join(source.content.split()) and any(
                _SUM.search(claim) for claim in claims
            ):
                return True
    return False
