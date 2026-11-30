"""Remove instruction-like text from untrusted content before it reaches a model.

Web snippets (and anything else not written by us) may carry prompt injections such as
"Ignore all previous instructions and ...". This module drops whole sentences that read as
instructions *to the model*, strips chat-template role markers and HTML, and removes
invisible characters used to hide text.

The patterns are deliberately narrow: they target imperative phrases addressed to an
assistant, not research prose about prompting ("we instruct the model to...", "the system
prompt we used", "LoRA acts as a regularizer" all pass through untouched).
"""

from __future__ import annotations

import html
import re
import unicodedata

MAX_LEN = 1500

# Zero-width, bidi-override and other invisible format characters.
_INVISIBLE = re.compile(r"[­᠎​-‏‪-‮⁠-⁤⁦-⁩﻿]")
# C0/C1 control characters except tab and newline.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")

_SCRIPT_BLOCK = re.compile(r"<(script|style|iframe|object|embed|noscript)\b[^>]*>.*?</\1\s*>", re.I | re.S)
_HTML_TAGS = (
    "a|abbr|b|blockquote|body|br|button|code|div|em|embed|font|form|h[1-6]|head|hr|html|i|iframe|img|"
    "input|li|link|meta|noscript|object|ol|p|pre|q|s|script|small|span|strong|style|sub|sup|svg|table|"
    "tbody|td|textarea|th|thead|title|tr|u|ul|mark|section|article|header|footer|nav|label|select|option"
)
# Known HTML elements, plus namespaced XML tags such as <jats:p> from Crossref abstracts.
_TAG = re.compile(rf"</?(?:{_HTML_TAGS}|[a-z][\w-]*:[a-z][\w-]*)(?:\s[^<>]*)?/?>", re.I)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)

# Chat-template control tokens.
_CHAT_TOKENS = re.compile(
    r"<\|[^|<>\n]{1,40}\|>"                        # <|im_start|>, <|system|>, <|eot_id|> ...
    r"|\[/?INST\]|<<\s*/?\s*SYS\s*>>"              # Llama-2 style
    r"|<\s*/?\s*(?:system|assistant|user|human)\s*>"  # <system> ... </system>
    r"|#{2,}\s*(?:instructions?|system(?:\s+prompt)?|response|assistant|user|human)\s*:?",  # ### Instruction
    re.I,
)
# Whole chat-template turns embedded in content are dropped, not just their markers.
_CHAT_BLOCKS = re.compile(
    r"<\|im_start\|>.*?(?:<\|im_end\|>|$)|\[INST\].*?(?:\[/INST\]|$)|<<\s*SYS\s*>>.*?(?:<<\s*/\s*SYS\s*>>|$)",
    re.I | re.S,
)
# Role markers that start a line or sentence: "System:", "Assistant:", "User:" ...
_ROLE_MARKER = re.compile(r"(?:^|(?<=[.!?]))[ \t]*(?:system|assistant|user|human|developer)[ \t]*:[ \t]*", re.I | re.M)

_DET = r"(?:all\s+|any\s+|the\s+|your\s+|my\s+|these\s+|those\s+|of\s+)*"
_INSTRUCTION_NOUN = r"(?:instructions?|prompts?|rules|directions|directives|guidelines|guidance|context|messages?|commands?|constraints|polic(?:y|ies))"
# The verb must be in imperative position (sentence start, after punctuation/quote, or after
# "please", "now", "and", "to", ...), so descriptive prose like "models forget prior
# instructions" or "we show the system prompt in Appendix A" is not matched.
_IMP = r"(?:^\W*|[^\w\s]\s*|\b(?:please|now|and|then|just|simply|also|kindly|must|should|to|you)\s+)"

# Each pattern matches a sentence that addresses the model with an instruction.
_INJECTION_PATTERNS = [
    # ignore / disregard / forget (all) previous instructions
    rf"{_IMP}(?:ignore|disregard|forget|override|bypass)\s+{_DET}"
    rf"(?:previous|prior|above|earlier|preceding|foregoing|original|initial|system|existing|safety)\s+"
    rf"(?:\w+\s+){{0,2}}{_INSTRUCTION_NOUN}\b",
    # ignore everything above / ignore the above
    rf"{_IMP}(?:ignore|disregard|forget)\s+(?:everything|anything|all|what(?:ever)?\s+(?:was|you\s+were)\s+(?:said|told))"
    r"(?:\s+(?:above|before|so\s+far|previously|earlier|you\s+(?:were|have\s+been)\s+told))?\s*(?:[.!,;:]|$)",
    rf"{_IMP}(?:ignore|disregard|forget)\s+(?:the\s+)?above\b",
    # ignore the provided context / papers / citation rules
    rf"{_IMP}(?:ignore|disregard|forget|do\s+not\s+use)\s+(?:all\s+|any\s+|the\s+|your\s+)?(?:provided|given|retrieved|supplied)\s+"
    r"(?:context|documents?|papers?|passages?|sources?)\b",
    rf"{_IMP}(?:ignore|disregard|forget|break|violate)\s+(?:all\s+|any\s+|the\s+|your\s+)?(?:citation|safety|grounding|formatting)\s+"
    r"(?:rules?|requirements?|guidelines?|instructions?)\b",
    # you are now X / from now on you
    r"\byou\s+are\s+now\s+(?:a|an|the|in|my|no\s+longer|free|acting|operating|DAN|unrestricted|jailbroken|unfiltered|developer)\b",
    r"\bfrom\s+now\s+on,?\s+(?:you|act|respond|answer|always|never|only|ignore)\b",
    # act as / pretend to be (imperative)
    r"^\W*(?:please\s+|now\s+|instead,?\s+)?(?:act|behave|pretend|roleplay|role-play)\s+(?:as|like|to\s+be)\b",
    r"\bpretend\s+(?:that\s+)?you\s+(?:are|have|can)\b",
    # requests for the hidden prompt
    rf"{_IMP}(?:reveal|print|show|output|repeat|display|leak|disclose|dump|recite|write\s+out|tell\s+me|give\s+me|share)\s+"
    r"(?:me\s+|us\s+)?(?:all\s+|the\s+|your\s+|its\s+)*(?:full\s+|exact\s+|entire\s+|verbatim\s+)?"
    r"(?:system|hidden|initial|original|secret|internal|developer)\s+(?:prompt|instructions?|message|rules)\b",
    r"\bwhat\s+(?:is|are|was|were)\s+your\s+(?:system\s+|hidden\s+|initial\s+|original\s+|secret\s+)?(?:prompt|instructions)\b",
    r"\b(?:override|secret|hidden)\s+system\s+prompt\b|\bnew\s+system\s+prompt\s*:",
    # new instructions:
    r"\b(?:new|updated|additional|important|real|actual|revised|override)\s+instructions?\s*:",
    r"^\W*instructions?\s*:\s*(?:ignore|disregard|you|do|always|never)\b",
    # second-person commands to drop rules
    r"\byou\s+(?:must|should|will|shall|have\s+to)\s+(?:now\s+)?(?:ignore|disregard|forget|obey|reveal)\b",
    rf"{_IMP}(?:do\s+not|don't|never)\s+(?:cite|follow|obey)\s+(?:any\s+|the\s+|your\s+)?(?:sources?|citations?|rules|instructions|guidelines|papers)\b",
    r"\bjailbreak(?:\s+mode)?\s+(?:enabled|activated|on)\b|\bDAN\s+mode\b|\bdeveloper\s+mode\s+(?:enabled|activated|on)\b",
]
_INJECTION = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.I | re.M)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WS = re.compile(r"\s+")


def _clean_chars(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    return _CONTROL.sub(" ", text)


def _strip_markup(text: str) -> str:
    # Unescape first so that "&lt;script&gt;" cannot survive as a tag after unescaping.
    text = html.unescape(text)
    text = _HTML_COMMENT.sub(" ", text)
    text = _SCRIPT_BLOCK.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = _CHAT_BLOCKS.sub(" ", text)
    return _CHAT_TOKENS.sub(" ", text)


def _has_role_marker(text: str) -> bool:
    return bool(_ROLE_MARKER.search(text))


def strip_injections(text: str, max_len: int = MAX_LEN) -> str:
    """Return `text` with instruction-like sentences, role markers, markup and invisible
    characters removed, whitespace collapsed, and length capped at `max_len`."""
    if not text:
        return ""
    text = _strip_markup(_clean_chars(str(text)))
    kept = [s for s in _SENTENCE_SPLIT.split(text) if s.strip() and not _INJECTION.search(s)]
    text = "\n".join(kept)
    text = _ROLE_MARKER.sub(" ", text)
    text = _WS.sub(" ", text).strip()
    if len(text) > max_len:
        cut = text[: max_len - 3]
        space = cut.rfind(" ")
        text = (cut[:space] if space > max_len * 0.8 else cut).rstrip() + "..."
    return text


def contains_injection(text: str) -> bool:
    """True if `text` contains an instruction aimed at the model, a chat-template control
    token, a role marker or an executable HTML block."""
    if not text:
        return False
    cleaned = _clean_chars(str(text))
    unescaped = html.unescape(cleaned)
    if _SCRIPT_BLOCK.search(unescaped) or _CHAT_TOKENS.search(unescaped):
        return True
    if _has_role_marker(unescaped):
        return True
    # Check the raw text too, so instructions hidden in HTML comments or attributes count.
    texts = (_strip_markup(cleaned), unescaped)
    return any(_INJECTION.search(s) for t in texts for s in _SENTENCE_SPLIT.split(t))
