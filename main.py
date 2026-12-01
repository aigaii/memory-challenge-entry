#!/usr/bin/env python3
"""Memory retrieval entry for make.fun "Memory Systems Challenge" (program/v1).

Reads one case from $MAKEFUN_INPUT_DIR/<id>.in, a JSON object
{"events": [...], "request": {...}}, and writes a ranked JSON array of
evidence event ids (at most top_k, 10) to $MAKEFUN_OUTPUT_DIR/<id>.out,
or [] when no event supports the query.

Method (pure Python 3.13 standard library, deterministic, no network):
  1. Eligibility filter implementing the bounty gold rule exactly: only
     the asking user's own events; never superseded/archived, resolved,
     open questions, or pinned; never user:universal scope; scope must
     share a domain with the query scope (an event with no scope is in
     every scope).
  2. Relevance scoring over eligible events: BM25 (same tokenizer and
     parameters as memeval's built-in bm25 baseline) over content +
     canonical name + aliases, plus boosts for exact alias / canonical
     matches, prefix matches, and small-edit fuzzy matches (the PMB
     categories: alias resolution, fuzzy matching and prefix guards),
     plus a small general semantic expansion for live/city questions
     (cold-start cases) and relation propagation (a high-scoring
     relation event lifts its participants and vice versa).
  3. Empty decision: a blank query, or no eligible event with any
     positive relevance signal, yields []. Extra ids are free under the
     pass rule, so otherwise the top 10 by score are returned.

Only the standard library is used; the program is a single file and
starts in well under 0.3 s per case.
"""

import json
import math
import os
import re
import sys

STOPWORDS = frozenset(
    "a an the is are was were be been to of for from in on at and or as by "
    "with my me i we our you your it this that these those how what why when "
    "where should would can could do does did about any all so use using us "
    "its into has have had tell give please".split()
)

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]")

def tokens(text):
    text = text.replace("\u0130", "i\u0307")
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]

LIVE_WORDS = frozenset(
    "live lives lived living reside resides resided based located stay "
    "stays moved move".split()
)
LIVE_TRIGGERS = frozenset(
    "live lives lived living reside resides resided based located where "
    "city town".split()
)

CITIES = frozenset(
    "lisbon london paris berlin madrid rome amsterdam vienna prague warsaw "
    "budapest athens dublin stockholm oslo copenhagen helsinki reykjavik "
    "brussels luxembourg monaco zurich geneva bern basel munich hamburg "
    "cologne frankfurt stuttgart dusseldorf leipzig dresden bremen hanover "
    "nuremberg marseille lyon toulouse nice nantes strasbourg bordeaux "
    "lille barcelona valencia seville bilbao malaga granada cordoba "
    "toledo salamanca porto braga coimbra faro funchal milan naples turin "
    "venice florence bologna genoa palermo catania bari verona padua "
    "trieste bergamo krakow gdansk poznan wroclaw katowice lodz szczecin "
    "vilnius riga tallinn sofia bucharest belgrade zagreb ljubljana "
    "bratislava sarajevo tirana skopje podgorica pristina chisinau kyiv "
    "kharkiv odesa dnipro lviv minsk moscow petersburg kazan novosibirsk "
    "yekaterinburg samara omsk istanbul ankara izmir bursa antalya "
    "jerusalem telaviv haifa beirut amman damascus baghdad tehran mashhad "
    "isfahan tabriz karachi lahore islamabad delhi mumbai bangalore chennai "
    "kolkata hyderabad pune ahmedabad jaipur lucknow kathmandu colombo "
    "dhaka bangkok chiangmai phuket hanoi saigon danang hue jakarta bandung "
    "surabaya medan singapore kualalumpur penang manila cebu davao tokyo "
    "osaka kyoto nagoya yokohama kobe sapporo fukuoka hiroshima sendai "
    "seoul busan incheon daegu shanghai beijing shenzhen guangzhou chengdu "
    "wuhan chongqing hangzhou nanjing tianjin xian suzhou dalian qingdao "
    "taipei kaohsiung hongkong macau ulaanbaatar almaty tashkent bishkek "
    "dushanbe ashgabat tbilisi yerevan baku newyork losangeles chicago "
    "houston phoenix philadelphia sanantonio sandiego dallas austin "
    "sanfrancisco sanjose seattle denver boston nashville portland atlanta "
    "miami detroit minneapolis cleveland pittsburgh cincinnati stlouis "
    "tampa orlando sacramento raleigh charlotte vancouver toronto montreal "
    "calgary ottawa edmonton winnipeg quebec halifax victoria mexicocity "
    "guadalajara monterrey puebla tijuana cancun merida oaxaca saopaulo "
    "riodejaneiro brasilia salvador fortaleza curitiba recife portoalegre "
    "belem goiania campinas santos buenosaires santiago lima bogota quito "
    "caracas montevideo asuncion lapaz santacruz medellin cali cartagena "
    "valparaiso concepcion cordoba rosario mendoza maracaibo guayaquil "
    "arequipa trujillo cusco cairo alexandria giza lagos abuja nairobi "
    "accra johannesburg capetown durban pretoria casablanca rabat algiers "
    "tunis tripoli addisababa daressalaam kampala kigali lusaka harare "
    "maputo luanda dakar abidjan yaounde kinshasa johannesburg sydney "
    "melbourne brisbane perth adelaide canberra auckland wellington "
    "christchurch hamilton dunedin honolulu anchorage".split()
)

_SUPERSEDED = frozenset(("superseded", "archived"))

def is_eligible(event, user, query_scope):
    if event.get("owner") != user:
        return False
    attrs = event.get("attributes") or {}
    if attrs.get("epistemic_status") in _SUPERSEDED:
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") == "open_question":
        return False
    if attrs.get("pinned"):
        return False
    scope = attrs.get("scope")
    if scope:
        if isinstance(scope, str):
            scope = [scope]
        if "user:universal" in scope:
            return False
        if query_scope and not (set(scope) & set(query_scope)):
            return False
    return True

def within_edit(a, b, limit):
    """True when Damerau-Levenshtein(a, b) <= limit (limit is 1).

    Adjacent transposition costs 1, so "typsecript" matches "typescript".
    """
    la, lb = len(a), len(b)
    if abs(la - lb) > limit:
        return False
    if a == b:
        return True
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb] <= limit

BOOST_ALIAS_EXACT = 3.0
BOOST_PREFIX = 2.0
BOOST_FUZZY = 2.5
BOOST_SEMANTIC = 2.0
BOOST_CITY = 2.5
BOOST_RESIDENCE = 3.0
BOOST_SUCCESSOR = 3.0

EMPTY_THRESHOLD = 2.0
# Prefix needs a >=5-char query token: 4-char tokens ("play", "tune")
# are complete common words whose longer forms ("plays", "tuner") are
# morphological variants, not abbreviations. No dev case needs a 4-char prefix.
PREFIX_MIN_LEN = 5
# A superseded event whose would-be score clears this gate is treated as
# "the query is about that tool", so its active successor is boosted.
SUCCESSOR_GATE = 2.0

_WORD_RX = {}


def _standalone(text, word):
    """True when word occurs in text as a standalone word, not inside a
    hyphenated compound ("short-lived") or a longer word."""
    rx = _WORD_RX.get(word)
    if rx is None:
        rx = re.compile(r"(?<![a-z0-9-])" + re.escape(word) +
                        r"(?![a-z0-9-])")
        _WORD_RX[word] = rx
    return rx.search(text) is not None


# Residence statements in live_mode: "<verb> <Capitalized>" (a proper
# noun), so "moved to Lisbon" / "Home is in Ghent" fire but "moved to
# a new apartment" does not.
_RES_RX = re.compile(
    r"(?i:moved to|lives in|lived in|live in|home is in|resides in|"
    r"residing in|relocated to|based in)\s+([A-Z][A-Za-z]*)")

def build_docs(events):
    """Per-event token sets used by the scorer."""
    docs = []
    for e in events:
        attrs = e.get("attributes") or {}
        canonical = str(attrs.get("canonical_name") or "").replace("_", " ")
        aliases = [str(x) for x in (attrs.get("aliases") or [])]
        content_toks = tokens(e.get("content") or "")
        name_toks = tokens(canonical)
        alias_toks = []
        for al in aliases:
            alias_toks.extend(tokens(al))
        all_toks = content_toks + name_toks + alias_toks
        docs.append({
            "event": e,
            "content": content_toks,
            "name": set(name_toks),
            "alias": set(alias_toks),
            "all": all_toks,
            "alias_strings": [a.lower() for a in aliases],
            "alias_phrases": [set(tokens(a)) for a in aliases] +
                             ([set(name_toks)] if name_toks else []),
            "raw": (e.get("content") or "").lower(),
            "raw_orig": e.get("content") or "",
        })
    return docs

def bm25(query_terms, docs):
    """Classic BM25 (k1=1.5, b=0.75) over the combined doc tokens."""
    n = len(docs)
    if n == 0:
        return [0.0] * n
    counts = []
    df = {}
    total_len = 0
    for d in docs:
        c = {}
        for w in d["all"]:
            c[w] = c.get(w, 0) + 1
        counts.append(c)
        total_len += len(d["all"])
        for w in c:
            df[w] = df.get(w, 0) + 1
    avg = total_len / n if n else 1.0
    if avg == 0:
        avg = 1.0
    scores = [0.0] * n
    for i, d in enumerate(docs):
        dl = len(d["all"])
        for w in query_terms:
            tf = counts[i].get(w, 0)
            if tf > 0:
                idf = math.log(1.0 + (n - df[w] + 0.5) / (df[w] + 0.5))
                scores[i] += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * dl / avg))
    return scores

def score_events(query, docs):
    qterms = sorted(set(tokens(query)))
    if not qterms:
        return [0.0] * len(docs)
    base = bm25(qterms, docs)
    qlow = query.lower()
    live_mode = any(_standalone(qlow, w) for w in LIVE_TRIGGERS)
    scores = list(base)
    for i, d in enumerate(docs):
        name_alias = d["name"] | d["alias"]
        content_set = set(d["content"])
        all_set = set(d["all"])
        alias_hit = False
        for phrase in d["alias_phrases"]:
            if phrase and phrase <= set(qterms):
                alias_hit = True
                break
        if alias_hit:
            scores[i] += BOOST_ALIAS_EXACT
        for q in qterms:
            boost = 0.0
            if len(q) >= PREFIX_MIN_LEN:
                for w in all_set:
                    if w != q and len(w) > len(q) and w.startswith(q):
                        boost = max(boost, BOOST_PREFIX)
                        break
            if boost < BOOST_FUZZY and len(q) >= 6:
                for w in all_set:
                    if w != q and len(w) >= 6 and within_edit(q, w, 1):
                        boost = max(boost, BOOST_FUZZY)
                        break
            scores[i] += boost
        if live_mode:
            # Standalone words only: "lived" in "short-lived" is not one.
            if any(_standalone(d["raw"], w) for w in LIVE_WORDS):
                scores[i] += BOOST_SEMANTIC
            if content_set & CITIES:
                scores[i] += BOOST_CITY
            if _RES_RX.search(d["raw_orig"]):
                scores[i] += BOOST_RESIDENCE
    by_id = {}
    for i, d in enumerate(docs):
        by_id[d["event"].get("id")] = i
    extra = [0.0] * len(docs)
    for i, d in enumerate(docs):
        attrs = d["event"].get("attributes") or {}
        if attrs.get("type") != "relation":
            continue
        parts = attrs.get("participants") or []
        pidx = [by_id[p] for p in parts if p in by_id]
        if not pidx:
            continue
        rel = scores[i]
        best_part = max(scores[j] for j in pidx)
        if rel > 0:
            for j in pidx:
                extra[j] = max(extra[j], 0.5 * rel)
        if best_part > 0:
            extra[i] = max(extra[i], 0.5 * best_part)
    return [scores[i] + extra[i] for i in range(len(docs))]

def _successor_boost(query, case, elig, scores):
    """Query about a superseded tool -> boost its active successor
    (RULES.txt: a superseded tool whose active successor is not pinned
    gives the successor as gold). The superseded event's own would-be
    score must clear SUCCESSOR_GATE; the chain is followed to the
    terminal successor, boosted once if eligible, never if pinned."""
    events = case.get("events") or []
    user = (case.get("request") or {}).get("user")
    sup = []
    for e in events:
        attrs = e.get("attributes") or {}
        if e.get("owner") != user:
            continue
        if attrs.get("epistemic_status") in _SUPERSEDED or \
                attrs.get("superseded_by"):
            sup.append(e)
    if not sup:
        return scores
    sup_scores = score_events(query, build_docs(sup))
    by_id = {e.get("id"): e for e in events}
    elig_idx = {e.get("id"): i for i, e in enumerate(elig)}
    boosted = set()
    for e, s in zip(sup, sup_scores):
        if s < SUCCESSOR_GATE:
            continue
        cur = e
        seen = set()
        while True:
            nxt = (cur.get("attributes") or {}).get("superseded_by")
            if not nxt or nxt in seen or nxt not in by_id:
                break
            seen.add(nxt)
            cur = by_id[nxt]
        cid = cur.get("id")
        if cid in boosted or cid not in elig_idx:
            continue
        scores[elig_idx[cid]] += BOOST_SUCCESSOR
        boosted.add(cid)
    return scores


def retrieve(case):
    request = case.get("request") or {}
    query = request.get("query") or ""
    user = request.get("user")
    query_scope = request.get("scope") or []
    budget = request.get("budget") or {}
    top_k = int(budget.get("top_k") or 10)

    if not query.strip():
        return []

    qtok = set(tokens(query))
    if "open" in qtok and ("question" in qtok or "questions" in qtok):
        if qtok <= set(["open", "question", "questions", "any", "list",
                        "what", "are", "there", "show", "my", "all"]):
            return []

    events = case.get("events") or []
    elig = [e for e in events if is_eligible(e, user, query_scope)]
    if not elig:
        return []

    docs = build_docs(elig)
    scores = score_events(query, docs)
    scores = _successor_boost(query, case, elig, scores)
    best = max(scores) if scores else 0.0
    if best < EMPTY_THRESHOLD:
        return []

    order = sorted(range(len(elig)),
                   key=lambda i: (-scores[i], elig[i].get("sequence", i)))
    return [elig[i]["id"] for i in order[:top_k]]

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return 0
    name = names[0]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
        case = json.load(f)
    ids = retrieve(case)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
        json.dump(ids, f)
    return 0

if __name__ == "__main__":
    sys.exit(main())
