from typing import Dict, Any
from dataclasses import dataclass
from app.context_engineering.tokens import count_tokens, truncate_tokens

@dataclass
class Section:
    name: str
    text: str
    priority: int # lower is more important
    max_tokens: int | None = None


def allocate(sections: list[Section], total_budget: int) -> Dict[str, str]:
    capped = []
    for s in sections:
        t=s.text
        if s.max_tokens is not None:
            t = truncate_tokens(t, s.max_tokens)
        capped.append(Section(s.name, t, s.priority, s.max_tokens))
    
    capped_sorted = sorted(capped, key=lambda x: x.priority)

    total = sum(count_tokens(s.text) for s in capped_sorted)
    if total <= total_budget:
        return {s.name: s.text for s in capped_sorted}

    overflow = total - total_budget
    shrink = list[Any](reversed(capped_sorted))
    out = {s.name: s.text for s in capped_sorted}

    for s in shrink:
        if overflow <= 0:
            break
        tok = count_tokens(out[s.name])
        if tok == 0:
            continue
        # remove up to overflow tokens, but leave at least 0
        new_tok = max(0, tok - overflow)
        new_text = truncate_tokens(out[s.name], new_tok)
        removed = tok - count_tokens(new_text)
        out[s.name] = new_text
        overflow -= removed

    return out