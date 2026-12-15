"""앱 검수본과 본문 전체가 일치할 때만 해당 판본의 문장 번호를 만든다."""

import hashlib
import re

from app.rag.retrieval.types import RetrievedDocument

# 앱 scripts/build-learning-materials.mjs와 같은 날짜 판본의 검수 해시.
# 나머지 자료는 버전 자체가 sha256:<본문 해시>이다.
_DATED = {
    (
        "SUP_R01_LEREN_OPPORTUNITY_COST",
        "2026-12-07.1",
    ): "a0b3a7ee707592f9c011fe87af8cec8d186d46c359a10faa4df7387d4438cad7",
}


def reviewed_sentences(doc: RetrievedDocument) -> list[str]:
    """부분 청크를 문서 첫 문장으로 오인하지 않는다. 소수점은 분리하지 않는다."""
    if doc.review_status != "approved" or not doc.version:
        return []
    text = doc.content.replace("\r\n", "\n").replace("\r", "\n").strip()
    digest = hashlib.sha256(text.encode()).hexdigest()
    if (
        doc.version != f"sha256:{digest}"
        and _DATED.get((doc.document_id, doc.version)) != digest
    ):
        return []
    parts = re.split(r"(?<=[.?!])\s+|\n+", text)
    if not text or len(parts) > 32 or not all(p.strip() for p in parts):
        return []
    # 이 판본의 마지막 p5는 출제자용 메모다. 앱 검수본과 동일하게 p1~p4만 제시한다.
    if (
        doc.document_id == "SUP_R05_SEC_BOND_YTM"
        and digest == "42ec2076fbffe9d7c1801a088253c101523df923f7b62adb7be74dea31e99960"
        and len(parts) == 5
    ):
        parts = parts[:4]
    return [part.strip() for part in parts]
