"""A scripted language model that behaves like a perfect, honest one. For testing the pipeline.

It reads the evidence it is given: if a sentence it was told to look for is present, it answers
with a claim quoting it; otherwise it answers "no". So any failure in a test using it comes from
retrieval, the gate or the verifier, not from the model.
"""

from __future__ import annotations

import html
import json
import re


class OracleLLM:
    model_id = "oracle"

    def __init__(self, wanted: dict[str, tuple[str, ...]]) -> None:
        self.wanted = wanted  # question text -> evidence strings that answer it
        self.calls = 0

    def complete(self, system, user, *, max_tokens=200, temperature=0.0, json_mode=False) -> str:
        self.calls += 1
        question = html.unescape(re.search(r"<question>(.*?)</question>", user, re.S).group(1))
        items = re.findall(r'<item label="(E\d+)"[^>]*>\n(.*?)\n</item>', user, re.S)
        for needle in self.wanted.get(question, ()):
            for label, body in items:
                text = html.unescape(body)
                if needle.casefold() in " ".join(text.split()).casefold():
                    sentence = next(
                        (
                            s
                            for s in re.split(r"(?<=[.!?])\s+", text)
                            if needle.casefold() in s.casefold()
                        ),
                        needle,
                    )
                    return json.dumps(
                        {
                            "answerable": "yes",
                            "claims": [
                                {
                                    "text": sentence.strip(),
                                    "evidence": [label],
                                    "quote": sentence.strip()[:200],
                                }
                            ],
                            "missing": None,
                        }
                    )
        return json.dumps(
            {"answerable": "no", "claims": [], "missing": "The documents do not say."}
        )
