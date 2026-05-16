"""
persona_drift.py  –  Part 1: Adaptive Persona Engine
=====================================================

What it does
------------
1. Treats each CSV row (one conversation) as one "day" of activity.
2. For every day it computes:
   - Mood score   (valence: positive / neutral / negative)
   - Tone score   (formal ↔ casual, assertive ↔ passive, playful ↔ serious)
   - Dominant emotion label
3. Compares each day against the previous one to detect a "drift".
4. When a drift is found it asks: *what triggered it?*
   - Which topic shifted (TF-IDF keyword delta)
   - Which person was newly mentioned
   - Which event keyword appeared

Output  →  List[DaySnapshot]  each with a human-readable label and trigger.

Algorithm
---------
Mood   : lexicon scoring (AFINN-style word lists, ~200 words, zero deps).
Tone   : pattern matching (contraction ratio, punctuation, hedge words,
         exclamation density, question density, politeness markers).
Drift  : Euclidean distance in (mood, formality, energy) 3-D space.
         Threshold = 0.35 (tunable).
Trigger: TF-IDF delta between windows + named-entity heuristics.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# ── Lexicons ──────────────────────────────────────────────────────────────────

_POS_WORDS = {
    "happy","love","great","awesome","excited","good","wonderful","nice",
    "fantastic","enjoy","fun","proud","glad","amazing","brilliant","perfect",
    "fantastic","cheerful","optimistic","joyful","thrilled","delighted",
    "grateful","blessed","fantastic","positive","win","succeed","achieve",
    "confident","hope","beautiful","smile","laugh","celebrate","dream","goal",
    "passion","inspired","motivated","energized","productive","progress",
    "yes","absolutely","definitely","sure","agree","support","help","together",
}

_NEG_WORDS = {
    "sad","hate","terrible","awful","bad","horrible","angry","frustrated",
    "annoyed","upset","worried","scared","afraid","disappointed","miserable",
    "depressed","anxious","stressed","overwhelmed","exhausted","tired","sick",
    "bored","lonely","confused","lost","stuck","failed","mistake","wrong",
    "problem","issue","difficult","hard","struggle","pain","hurt","cry","no",
    "never","nothing","nobody","worthless","hopeless","useless","broken",
    "disaster","crisis","conflict","fight","argument","trouble","regret",
}

_HEDGE_WORDS = {"maybe","perhaps","might","could","possibly","probably","seems",
                "kinda","sort of","kind of","i think","i guess","i suppose"}

_PERSON_PATTERNS = re.compile(
    r"\b(my\s+)?(sister|brother|mom|mum|dad|father|mother|friend|boyfriend|"
    r"girlfriend|husband|wife|partner|boss|colleague|teacher|doctor|therapist|"
    r"[A-Z][a-z]{2,12})\b"
)

_EVENT_KEYWORDS = {
    "birthday","wedding","funeral","job","fired","hired","moved","moving",
    "trip","vacation","holiday","graduation","breakup","divorce","pregnant",
    "baby","died","death","accident","hospital","sick","exam","test","interview",
    "promotion","raise","argument","fight","party","date","anniversary",
}

_CASUAL_MARKERS = {"lol","haha","omg","btw","tbh","idk","imo","ngl","brb","smh","ugh","wow"}
_FORMAL_MARKERS = {"however","furthermore","therefore","consequently","nevertheless",
                   "regarding","sincerely","appreciate","respectfully","accordingly"}

DRIFT_THRESHOLD = 0.30   # Euclidean distance in normalised 3-D space


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class ToneVector:
    mood:      float = 0.0   # -1.0 (very negative) → +1.0 (very positive)
    formality: float = 0.0   # -1.0 (very casual)   → +1.0 (very formal)
    energy:    float = 0.0   # -1.0 (low / passive)  → +1.0 (high / assertive)

    def as_array(self) -> np.ndarray:
        return np.array([self.mood, self.formality, self.energy])

    def distance_to(self, other: "ToneVector") -> float:
        return float(np.linalg.norm(self.as_array() - other.as_array()))


@dataclass
class DriftTrigger:
    type:        str          # "topic" | "person" | "event" | "none"
    description: str
    evidence:    List[str] = field(default_factory=list)


@dataclass
class DaySnapshot:
    day:          int
    row_idx:      int
    label:        str          # human-readable  e.g. "curious & formal"
    tone:         ToneVector
    message_count: int
    drifted:      bool = False
    drift_magnitude: float = 0.0
    trigger:      Optional[DriftTrigger] = None
    top_keywords: List[str] = field(default_factory=list)
    persons_mentioned: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tone"] = asdict(self.tone)
        if self.trigger:
            d["trigger"] = asdict(self.trigger)
        return d


# ── Tone analyser ─────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    return re.sub(r"^User \d+:\s*", "", text, flags=re.IGNORECASE).lower()


def analyse_tone(messages: List[str]) -> ToneVector:
    """Compute ToneVector from a list of messages."""
    if not messages:
        return ToneVector()

    texts = [_clean(m) for m in messages]
    all_text = " ".join(texts)
    words = re.findall(r"\b\w+\b", all_text)
    word_set = set(words)
    n = max(len(messages), 1)

    # ── Mood ──────────────────────────────────────────────────────────────────
    pos = sum(1 for w in words if w in _POS_WORDS)
    neg = sum(1 for w in words if w in _NEG_WORDS)
    total_sentiment = pos + neg
    mood = (pos - neg) / max(total_sentiment, 1)

    # ── Formality ─────────────────────────────────────────────────────────────
    contractions = len(re.findall(r"\b\w+'\w+\b", all_text))
    casual_hits  = sum(1 for w in words if w in _CASUAL_MARKERS)
    formal_hits  = sum(1 for w in words if w in _FORMAL_MARKERS)
    contraction_rate = contractions / max(len(words), 1)
    formality = (
        (formal_hits * 2 - casual_hits * 2 - contraction_rate * 10)
        / max(len(words) / 20, 1)
    )
    formality = float(np.clip(formality, -1.0, 1.0))

    # ── Energy ────────────────────────────────────────────────────────────────
    excl  = all_text.count("!") / n
    quest = all_text.count("?") / n
    hedge = sum(1 for h in _HEDGE_WORDS if h in all_text) / max(len(_HEDGE_WORDS), 1)
    avg_len = np.mean([len(t.split()) for t in texts])
    energy = float(np.clip(excl * 2 + quest - hedge * 3 + (avg_len - 8) / 20, -1.0, 1.0))

    return ToneVector(
        mood      = float(np.clip(mood,      -1.0, 1.0)),
        formality = formality,
        energy    = energy,
    )


def _label_from_tone(tv: ToneVector) -> str:
    """Convert ToneVector → human-readable label."""
    parts = []

    # Mood
    if tv.mood >  0.4: parts.append("positive")
    elif tv.mood > 0.1: parts.append("curious")
    elif tv.mood < -0.4: parts.append("frustrated")
    elif tv.mood < -0.1: parts.append("neutral-negative")
    else: parts.append("neutral")

    # Formality
    if tv.formality >  0.3: parts.append("formal")
    elif tv.formality < -0.3: parts.append("casual")

    # Energy
    if tv.energy >  0.4: parts.append("energetic")
    elif tv.energy >  0.15: parts.append("playful")
    elif tv.energy < -0.4: parts.append("subdued")
    elif tv.energy < -0.15: parts.append("reflective")

    return " & ".join(parts) if parts else "neutral"


# ── Keyword extraction ────────────────────────────────────────────────────────

def _top_keywords(messages: List[str], n: int = 5) -> List[str]:
    texts = [_clean(m) for m in messages]
    try:
        vec = TfidfVectorizer(max_features=200, stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform(texts)
        scores = np.asarray(mat.sum(axis=0)).flatten()
        top = np.argsort(scores)[::-1][:n]
        names = vec.get_feature_names_out()
        return [names[i] for i in top]
    except Exception:
        return []


def _persons_in(messages: List[str]) -> List[str]:
    found = set()
    for m in messages:
        for match in _PERSON_PATTERNS.finditer(m):
            person = match.group(0).strip().lower().replace("my ", "")
            if len(person) > 2:
                found.add(person)
    return sorted(found)[:5]


# ── Trigger detector ──────────────────────────────────────────────────────────

def _detect_trigger(
    prev_msgs: List[str],
    curr_msgs: List[str],
    prev_persons: List[str],
    curr_persons: List[str],
) -> DriftTrigger:
    """Figure out what most likely caused the tone shift."""

    curr_text = " ".join(_clean(m) for m in curr_msgs).lower()

    # 1. New person appeared?
    new_persons = [p for p in curr_persons if p not in prev_persons]
    if new_persons:
        return DriftTrigger(
            type="person",
            description=f"New person mentioned: {', '.join(new_persons)}",
            evidence=new_persons,
        )

    # 2. Event keyword appeared?
    found_events = [e for e in _EVENT_KEYWORDS if e in curr_text]
    if found_events:
        return DriftTrigger(
            type="event",
            description=f"Life event keyword: {', '.join(found_events[:3])}",
            evidence=found_events[:3],
        )

    # 3. Topic shift via TF-IDF keyword delta
    prev_kw = set(_top_keywords(prev_msgs, 8))
    curr_kw = set(_top_keywords(curr_msgs, 8))
    new_kw  = curr_kw - prev_kw
    if new_kw:
        return DriftTrigger(
            type="topic",
            description=f"Topic shift – new keywords: {', '.join(list(new_kw)[:4])}",
            evidence=list(new_kw)[:4],
        )

    return DriftTrigger(type="none", description="No clear trigger detected", evidence=[])


# ── Main engine ───────────────────────────────────────────────────────────────

def build_drift_timeline(
    csv_path: str,
    max_days: int = 50,
    msgs_per_day: int = 1,      # how many CSV rows = 1 "day"
) -> List[DaySnapshot]:
    """
    Read CSV, group rows into days, compute tone per day, detect drifts.

    Parameters
    ----------
    csv_path     : path to conversations.csv
    max_days     : cap at N days for performance
    msgs_per_day : how many CSV rows to merge into one day
    """

    # Load all conversation rows
    all_rows: List[List[str]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            msgs = [
                line.strip()
                for line in row[0].split("\n")
                if line.strip() and (
                    line.strip().startswith("User 1:")
                    or line.strip().startswith("User 2:")
                )
            ]
            if msgs:
                all_rows.append(msgs)
            if len(all_rows) >= max_days * msgs_per_day:
                break

    # Group into days
    day_groups: List[Tuple[int, List[str]]] = []
    for d in range(min(max_days, len(all_rows) // msgs_per_day)):
        start = d * msgs_per_day
        combined: List[str] = []
        for r in all_rows[start: start + msgs_per_day]:
            combined.extend(r)
        day_groups.append((start, combined))

    # Compute snapshots
    snapshots: List[DaySnapshot] = []
    prev_tone: Optional[ToneVector] = None
    prev_persons: List[str] = []
    prev_msgs: List[str] = []

    for day_idx, (row_idx, messages) in enumerate(day_groups):
        tone     = analyse_tone(messages)
        label    = _label_from_tone(tone)
        persons  = _persons_in(messages)
        keywords = _top_keywords(messages)

        drifted = False
        drift_mag = 0.0
        trigger: Optional[DriftTrigger] = None

        if prev_tone is not None:
            drift_mag = tone.distance_to(prev_tone)
            drifted   = drift_mag >= DRIFT_THRESHOLD
            if drifted:
                trigger = _detect_trigger(prev_msgs, messages, prev_persons, persons)

        snap = DaySnapshot(
            day              = day_idx + 1,
            row_idx          = row_idx,
            label            = label,
            tone             = tone,
            message_count    = len(messages),
            drifted          = drifted,
            drift_magnitude  = round(drift_mag, 3),
            trigger          = trigger,
            top_keywords     = keywords,
            persons_mentioned= persons,
        )
        snapshots.append(snap)
        prev_tone    = tone
        prev_persons = persons
        prev_msgs    = messages

    return snapshots


def timeline_report(snapshots: List[DaySnapshot]) -> str:
    """Return a plain-text timeline report."""
    lines = ["=== PERSONA DRIFT TIMELINE ===\n"]
    for s in snapshots:
        drift_mark = " 🔀 DRIFT" if s.drifted else ""
        lines.append(f"Day {s.day:02d} → {s.label}{drift_mark}")
        lines.append(
            f"         mood={s.tone.mood:+.2f}  "
            f"formality={s.tone.formality:+.2f}  "
            f"energy={s.tone.energy:+.2f}"
        )
        if s.drifted and s.trigger:
            lines.append(f"         TRIGGER: [{s.trigger.type}] {s.trigger.description}")
        if s.top_keywords:
            lines.append(f"         keywords: {', '.join(s.top_keywords)}")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/conversations.csv"
    snaps = build_drift_timeline(path, max_days=30, msgs_per_day=2)
    print(timeline_report(snaps))
    out = "data/drift_timeline.json"
    with open(out, "w") as f:
        json.dump([s.to_dict() for s in snaps], f, indent=2)
    print(f"\nSaved {len(snaps)} day snapshots → {out}")
