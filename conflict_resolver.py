"""
conflict_resolver.py  –  Part 3: Conflict Resolution in RAG
=============================================================

The problem
-----------
User asks "Did I mention anything about my sister?"
The word "sister" appears in 3 different topic checkpoints with different
(possibly contradictory) context:
  Checkpoint A (early)  – "my sister is getting married"
  Checkpoint B (middle) – "had a fight with my sister"
  Checkpoint C (recent) – "sister and I made up, we're close again"

A naive top-1 retriever returns only one chunk and misses the full picture.
This module resolves such conflicts by:

Algorithm
---------
1. RETRIEVAL   — fetch ALL chunks mentioning the query entity (not just top-k).
2. SCORING     — rank each chunk by a weighted score:
                   score = 0.5 × recency_score
                         + 0.3 × emotional_weight
                         + 0.2 × tfidf_relevance
3. CONTRADICTION DETECTION
                 — compare adjacent chunks' sentiment polarity.
                 — if polarity flips (pos→neg or neg→pos) between chunks
                   that share the same entity, flag it as a contradiction.
4. MERGE       — build a coherent narrative ordered by time, with
                   contradiction warnings inserted inline.
5. RETURN      — {answer, contradictions, chunks_used, confidence}
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Sentiment lexicons (same as persona_drift) ────────────────────────────────

_POS = {"happy","love","great","wonderful","amazing","excited","glad","proud",
        "good","beautiful","fantastic","joy","celebrate","smile","thanks",
        "made up","reconcile","closer","forgive","forgave","love","wonderful"}

_NEG = {"fight","argument","angry","upset","hurt","sad","terrible","hate",
        "conflict","problem","bad","worried","disappointed","frustrated",
        "broke up","distant","argument","trouble","struggling","cried"}


def _sentiment_score(text: str) -> float:
    """Return -1.0 … +1.0 for a text snippet."""
    words = re.findall(r"\b\w+\b", text.lower())
    p = sum(1 for w in words if w in _POS)
    n = sum(1 for w in words if w in _NEG)
    total = p + n
    return (p - n) / max(total, 1)


def _emotional_weight(text: str) -> float:
    """How emotionally loaded is this chunk? 0.0 (flat) … 1.0 (intense)."""
    words = re.findall(r"\b\w+\b", text.lower())
    hits = sum(1 for w in words if w in _POS or w in _NEG)
    return min(hits / max(len(words), 1) * 5, 1.0)


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class ScoredChunk:
    checkpoint_id:    str
    checkpoint_type:  str
    start_msg_idx:    int
    end_msg_idx:      int
    summary:          str
    key_themes:       List[str]
    messages:         List[str]          # raw messages in this chunk
    tfidf_score:      float = 0.0
    recency_score:    float = 0.0        # 0 = oldest, 1 = newest
    emotional_weight: float = 0.0
    sentiment:        float = 0.0        # -1 … +1
    final_score:      float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class Contradiction:
    between_ids:  Tuple[str, str]
    description:  str
    evidence_a:   str
    evidence_b:   str

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ResolverResult:
    query:          str
    answer:         str
    contradictions: List[Contradiction] = field(default_factory=list)
    chunks_used:    List[ScoredChunk]   = field(default_factory=list)
    confidence:     float = 0.0
    has_conflict:   bool  = False

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["chunks_used"]    = [c.to_dict() for c in self.chunks_used]
        d["contradictions"] = [c.to_dict() for c in self.contradictions]
        return d


# ── Core resolver ─────────────────────────────────────────────────────────────

class ConflictResolver:
    """
    Resolves conflicting information across multiple RAG checkpoints.

    Usage
    -----
    resolver = ConflictResolver(checkpoints, all_messages)
    result = resolver.resolve("Did I mention anything about my sister?")
    """

    # Weights for the composite ranking score
    W_RECENCY   = 0.50
    W_EMOTIONAL = 0.30
    W_TFIDF     = 0.20

    # Sentiment polarity flip threshold to flag contradiction
    CONTRADICTION_THRESHOLD = 0.35

    def __init__(self, checkpoints: List[Dict], all_messages: List[str]):
        self.checkpoints  = checkpoints
        self.all_messages = all_messages
        self._total_msgs  = max(len(all_messages), 1)

    # ── Step 1: Retrieve ALL relevant chunks ──────────────────────────────────

    def _retrieve_all(self, query: str, min_score: float = 0.05) -> List[ScoredChunk]:
        """TF-IDF similarity over all checkpoints – return every hit above threshold."""
        if not self.checkpoints:
            return []

        texts = [f"{cp.get('summary','')} {' '.join(cp.get('key_themes',[]))}"
                 for cp in self.checkpoints]

        try:
            vec = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
            mat = vec.fit_transform(texts)
            q_vec = vec.transform([query])
            sims = cosine_similarity(q_vec, mat)[0]
        except Exception:
            return []

        results: List[ScoredChunk] = []
        n = len(self.checkpoints)

        for i, (cp, sim) in enumerate(zip(self.checkpoints, sims)):
            if sim < min_score:
                continue

            start = cp.get("start_msg_idx", 0)
            end   = cp.get("end_msg_idx",   0)
            msgs  = self.all_messages[start:end]
            summary_text = cp.get("summary", "")
            full_text    = summary_text + " " + " ".join(msgs[:20])

            recency     = start / self._total_msgs          # later = higher
            emo_weight  = _emotional_weight(full_text)
            sentiment   = _sentiment_score(full_text)
            final_score = (
                self.W_RECENCY   * recency
                + self.W_EMOTIONAL * emo_weight
                + self.W_TFIDF     * float(sim)
            )

            results.append(ScoredChunk(
                checkpoint_id   = cp.get("checkpoint_id", f"cp_{i}"),
                checkpoint_type = cp.get("checkpoint_type", "unknown"),
                start_msg_idx   = start,
                end_msg_idx     = end,
                summary         = summary_text,
                key_themes      = cp.get("key_themes", []),
                messages        = msgs[:15],
                tfidf_score     = round(float(sim), 4),
                recency_score   = round(recency, 4),
                emotional_weight= round(emo_weight, 4),
                sentiment       = round(sentiment, 4),
                final_score     = round(final_score, 4),
            ))

        # Sort by final_score descending
        results.sort(key=lambda x: x.final_score, reverse=True)
        return results

    # ── Step 2: Detect contradictions ─────────────────────────────────────────

    def _detect_contradictions(self, chunks: List[ScoredChunk]) -> List[Contradiction]:
        """
        Compare sentiment polarity between pairs of chunks.
        Flag pairs where sentiment flips beyond the threshold.
        """
        contradictions: List[Contradiction] = []
        # Sort by chronological order for comparison
        chrono = sorted(chunks, key=lambda c: c.start_msg_idx)

        for i in range(len(chrono) - 1):
            a = chrono[i]
            b = chrono[i + 1]
            delta = abs(a.sentiment - b.sentiment)
            # Polarity flip: one strongly positive, one strongly negative
            if delta >= self.CONTRADICTION_THRESHOLD and (
                (a.sentiment > 0.1 and b.sentiment < -0.1) or
                (a.sentiment < -0.1 and b.sentiment > 0.1)
            ):
                direction = (
                    "positive → negative" if a.sentiment > b.sentiment
                    else "negative → positive"
                )
                contradictions.append(Contradiction(
                    between_ids = (a.checkpoint_id, b.checkpoint_id),
                    description = (
                        f"Sentiment shift {direction} "
                        f"({a.sentiment:+.2f} → {b.sentiment:+.2f}, delta={delta:.2f}) "
                        f"between msgs {a.start_msg_idx}–{a.end_msg_idx} "
                        f"and msgs {b.start_msg_idx}–{b.end_msg_idx}"
                    ),
                    evidence_a  = a.summary[:200],
                    evidence_b  = b.summary[:200],
                ))

        return contradictions

    # ── Step 3: Build merged coherent answer ──────────────────────────────────

    def _merge_answer(
        self,
        query:          str,
        chunks:         List[ScoredChunk],
        contradictions: List[Contradiction],
    ) -> Tuple[str, float]:
        """
        Produce a merged, coherent text answer from ranked chunks.
        No LLM needed – template-based merge.
        Returns (answer_text, confidence).
        """
        if not chunks:
            return (
                f"No relevant information found for: '{query}'.\n"
                "The topic may not have been discussed in the conversations.",
                0.0,
            )

        # Sort chronologically for narrative order
        chrono = sorted(chunks, key=lambda c: c.start_msg_idx)

        lines: List[str] = []
        lines.append(f"Based on the conversation history, here is what was mentioned:\n")

        for idx, chunk in enumerate(chrono, 1):
            time_label = self._time_label(chunk.start_msg_idx)
            sentiment_label = (
                "positively" if chunk.sentiment > 0.15
                else "negatively" if chunk.sentiment < -0.15
                else "neutrally"
            )
            lines.append(
                f"{idx}. [{time_label}]  {chunk.summary.strip()} "
                f"(Tone: {sentiment_label})"
            )

        if contradictions:
            lines.append("\n⚠️  Contradictions detected:")
            for c in contradictions:
                lines.append(f"   • {c.description}")
                lines.append(f"     Earlier:  \"{c.evidence_a[:120]}\"")
                lines.append(f"     Later:    \"{c.evidence_b[:120]}\"")
            lines.append(
                "\nThe most recent account (highest recency score) is treated as "
                "the most reliable, but earlier context has been preserved above."
            )

        # Confidence: mean tfidf_score of used chunks, penalised by contradictions
        raw_conf = float(np.mean([c.tfidf_score for c in chunks]))
        penalty  = min(len(contradictions) * 0.1, 0.3)
        confidence = round(max(raw_conf - penalty, 0.0), 3)

        return "\n".join(lines), confidence

    def _time_label(self, msg_idx: int) -> str:
        pct = msg_idx / self._total_msgs
        if pct < 0.25: return "Early conversations"
        if pct < 0.5:  return "Mid conversations"
        if pct < 0.75: return "Later conversations"
        return "Recent conversations"

    # ── Public API ────────────────────────────────────────────────────────────

    def resolve(self, query: str, top_k: int = 8) -> ResolverResult:
        """
        Full resolution pipeline.

        Parameters
        ----------
        query  : the user's question
        top_k  : max chunks to include in the answer (after scoring)

        Returns
        -------
        ResolverResult with answer, contradictions, chunks_used, confidence
        """
        # 1. Retrieve
        all_chunks = self._retrieve_all(query)
        top_chunks = all_chunks[:top_k]

        if not top_chunks:
            return ResolverResult(
                query      = query,
                answer     = f"No information found about: {query}",
                confidence = 0.0,
            )

        # 2. Detect contradictions
        contradictions = self._detect_contradictions(top_chunks)

        # 3. Merge
        answer, confidence = self._merge_answer(query, top_chunks, contradictions)

        return ResolverResult(
            query          = query,
            answer         = answer,
            contradictions = contradictions,
            chunks_used    = top_chunks,
            confidence     = confidence,
            has_conflict   = len(contradictions) > 0,
        )


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Simulate checkpoints with contradictory sister mentions
    fake_checkpoints = [
        {
            "checkpoint_id":   "topic_0001",
            "checkpoint_type": "topic",
            "start_msg_idx":   0,
            "end_msg_idx":     50,
            "summary":         "User mentions their sister is getting married and they are very happy and excited for her.",
            "key_themes":      ["sister", "wedding", "happy", "family"],
        },
        {
            "checkpoint_id":   "topic_0005",
            "checkpoint_type": "topic",
            "start_msg_idx":   200,
            "end_msg_idx":     260,
            "summary":         "User had a big fight with their sister and feels hurt and angry. The relationship is strained.",
            "key_themes":      ["sister", "fight", "argument", "hurt", "angry"],
        },
        {
            "checkpoint_id":   "topic_0009",
            "checkpoint_type": "topic",
            "start_msg_idx":   400,
            "end_msg_idx":     450,
            "summary":         "User and sister reconciled. They made up and the user feels relieved and happy to be close again.",
            "key_themes":      ["sister", "reconcile", "made up", "close", "happy"],
        },
    ]
    fake_messages = [f"User 1: message {i}" for i in range(500)]

    resolver = ConflictResolver(fake_checkpoints, fake_messages)
    result   = resolver.resolve("Did I mention anything about my sister?")

    print("=== CONFLICT RESOLVER OUTPUT ===\n")
    print(result.answer)
    print(f"\nContradictions found: {len(result.contradictions)}")
    print(f"Chunks used: {len(result.chunks_used)}")
    print(f"Confidence: {result.confidence:.1%}")
    print(f"Has conflict: {result.has_conflict}")
