"""校验回答中的参考编号，并且仅从程序维护的映射恢复来源。"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from stm32_diagnostic_agent.rag.context import SourceReference

_MARKER = re.compile(r"\[([sS][0-9][^\[\]\r\n]*)\]")


@dataclass(frozen=True)
class Citations:
    """区分实际引用、未引用、非法标记及引用校验状态。"""

    status: Literal["valid", "invalid", "missing", "not_applicable", "not_checked"]
    cited: tuple[SourceReference, ...] = ()
    uncited: tuple[SourceReference, ...] = ()
    invalid: tuple[str, ...] = ()


def validate_citations(
    answer: str, sources: Mapping[str, SourceReference], *, insufficient: bool = False,
) -> Citations:
    """按出现顺序去重，仅允许独立的已传入编号，标记未知或不合规编号。"""
    markers = dict.fromkeys(_MARKER.findall(answer))
    cited = tuple(sources[label] for label in markers if label in sources)
    uncited = tuple(source for label, source in sources.items() if label not in markers)
    invalid = tuple(f"[{label}]" for label in markers if label not in sources)
    if invalid:
        status = "invalid"
    elif cited:
        status = "valid"
    else:
        status = "not_applicable" if insufficient else "missing"
    return Citations(status, cited, uncited, invalid)
