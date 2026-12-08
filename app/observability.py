from collections import Counter, defaultdict
import re

from app import feedback, releases
from app.errors import BusinessError, Conflict
from app.jsoncodec import digest, load

# Receipts are attributed to the release generation that produced the exposure,
# but monthly adoption numbers are reviewed per answer group: the group key is
# the first paragraph of the answer (首段), and stays stable while that paragraph
# remains published.  Variants split the group by the complete ordered answer so
# review can tell apart query phrasings whose full answer differs.

LINEAGE = """
WITH RECURSIVE chain(generation, parent) AS (
    SELECT generation, parent FROM releases WHERE generation=?
    UNION
    SELECT r.generation, r.parent FROM releases AS r JOIN chain ON r.generation=chain.parent
)
SELECT generation FROM chain ORDER BY generation
"""

CONTROL = re.compile(r"[\x00-\x1f]")


def _invalid(generation):
    return Conflict("Stored observations failed validation", details={"generation": generation})


def _items(value, generation):
    try:
        items = load(value)
    except BusinessError as error:
        raise _invalid(generation) from error
    if not isinstance(items, list):
        raise _invalid(generation)
    seen = set()
    for item in items:
        if (not isinstance(item, str) or not item.strip() or len(item) > 1024
                or CONTROL.search(item) or item in seen):
            raise _invalid(generation)
        seen.add(item)
    return items


def _lineage(db, generation):
    """The measured generation followed by its publication ancestors, oldest first."""
    return [row[0] for row in db.execute(LINEAGE, (generation,))]


def _placeholders(values):
    return ",".join("?" for _ in values)


def _active_items(db, generation):
    return {row[0] for row in db.execute(
        "SELECT document_id FROM release_documents WHERE generation=?", (generation,))}


def _load_impressions(db, lineage):
    """Ordered exposed items per impression, keyed across the whole lineage.

    Impressions are written with their ordered answer in ids, so an old-version
    receipt can be compared with a later release without losing paragraph order.
    Loading once serves both the measured release and its predecessor.
    """
    cache = {}
    rows = db.execute(
        f"SELECT id, generation, ids FROM impressions WHERE generation IN ({_placeholders(lineage)}) "
        "ORDER BY generation, id", tuple(lineage))
    for row in rows:
        cache[row["id"]] = (row["generation"], _items(row["ids"], row["generation"]))
    return cache


def _load_responses(db, lineage):
    mark = _placeholders(lineage)
    return [(row["impression"], row["item"], row["event"]) for row in db.execute(
        f"SELECT impression,item,event FROM responses JOIN impressions ON impressions.id=responses.impression "
        f"WHERE impressions.generation IN ({mark}) ORDER BY impression,item,event", tuple(lineage))]


def _project(exposures, active):
    """Full answers as seen through the measured generation.

    Paragraphs withdrawn in the measured release take no part in the comparison:
    they are dropped from the answer, which may move the group key to the next
    still-published paragraph.  Answers left entirely withdrawn drop out.
    """
    projected = {}
    for impression, items in exposures.items():
        answer = tuple(item for item in items if item in active)
        if answer:
            projected[impression] = answer
    return projected


def _entry():
    return {"impressions": 0, "events": Counter(), "responders": defaultdict(set)}


def _summarize(db, release, lineage, cache, responses):
    generation = release["generation"]
    within = set(lineage)
    exposures = {key: items for key, (source, items) in cache.items() if source in within}
    exposure_items = {key: items for key, (source, items) in cache.items() if source == generation}
    projected = _project(exposures, _active_items(db, generation))
    groups = defaultdict(_entry)
    variants = defaultdict(lambda: defaultdict(_entry))
    counts = Counter()
    responders = defaultdict(set)
    for answer in projected.values():
        groups[answer[0]]["impressions"] += 1
        variants[answer[0]][answer]["impressions"] += 1
    for key, item, event in responses:
        if key not in cache:
            continue  # response belongs to a generation outside this release's lineage
        if event not in feedback.EVENTS or item not in cache[key][1]:
            raise _invalid(generation)
        if cache[key][0] == generation:
            counts[event] += 1
            responders[event].add(key)
        answer = projected.get(key)
        if answer is None or item not in answer:
            continue  # wholly withdrawn answer, or a paragraph withdrawn from the comparison
        lead = answer[0]
        for entry in (groups[lead], variants[lead][answer]):
            entry["events"][event] += 1
            entry["responders"][event].add(key)
    impressions = len(exposure_items)
    nonempty = sum(bool(exposed) for exposed in exposure_items.values())
    distinct = len({item for items in exposure_items.values() for item in items})
    return {"generation": generation, "impressions": impressions, "events": dict(counts),
            "exposures": sum(map(len, exposure_items.values())), "nonempty_impressions": nonempty,
            "distinct_exposed_items": distinct,
            "event_impression_rates": {event: _rate(len(responders[event]), nonempty)
                                       for event in sorted(feedback.EVENTS)},
            "empty_result_rate": _rate(impressions - nonempty, impressions),
            "lineage_generations": lineage,
            "answer_group_impressions": len(projected),
            "answer_groups": _groups_payload(groups, variants)}


def _rate(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def _entry_payload(entry, variants=None):
    payload = {"impressions": entry["impressions"], "events": dict(entry["events"]),
               "event_impression_rates": {event: _rate(len(entry["responders"][event]), entry["impressions"])
                                          for event in sorted(feedback.EVENTS)}}
    if variants is not None:
        payload["variants"] = variants
    return payload


def _groups_payload(groups, variants):
    payload = []
    for lead in sorted(groups):
        rows = [{"signature": digest(list(answer)), "items": list(answer),
                 **_entry_payload(variants[lead][answer])}
                for answer in sorted(variants[lead], key=lambda value: (len(value), value))]
        payload.append({"first_item": lead, **_entry_payload(groups[lead], rows)})
    return payload


def _delta(current, previous):
    old_rates, new_rates = previous["event_impression_rates"], current["event_impression_rates"]
    return {
        "impressions": current["impressions"] - previous["impressions"],
        "exposures": current["exposures"] - previous["exposures"],
        "events": {event: current["events"].get(event, 0) - previous["events"].get(event, 0)
                   for event in sorted(feedback.EVENTS)},
        "event_impression_rates": {event: (round(new - old_rates[event], 6)
                                           if new is not None and old_rates[event] is not None else None)
                                   for event, new in new_rates.items()},
        "answer_groups": _group_delta(current["answer_groups"], previous["answer_groups"]),
    }


def _event_delta(new, old):
    return {event: new.get(event, 0) - old.get(event, 0) for event in sorted(feedback.EVENTS)}


def _group_delta(current, previous):
    new_groups = {group["first_item"]: group for group in current}
    old_groups = {group["first_item"]: group for group in previous}
    result = {}
    for lead in sorted(set(new_groups) | set(old_groups)):
        now, before = new_groups.get(lead), old_groups.get(lead)
        if now is None or before is None:
            result[lead] = {"added": now is not None, "removed": before is not None,
                            "impressions": (now or {}).get("impressions", 0)
                            - (before or {}).get("impressions", 0)}
            continue
        new_variants = {variant["signature"]: variant for variant in now["variants"]}
        old_variants = {variant["signature"]: variant for variant in before["variants"]}
        result[lead] = {
            "added": False, "removed": False,
            "impressions": now["impressions"] - before["impressions"],
            "events": _event_delta(now["events"], before["events"]),
            "variants_added": sorted(set(new_variants) - set(old_variants)),
            "variants_removed": sorted(set(old_variants) - set(new_variants)),
            "variants": {signature: {
                "impressions": new_variants[signature]["impressions"] - old_variants[signature]["impressions"],
                "events": _event_delta(new_variants[signature]["events"], old_variants[signature]["events"]),
            } for signature in sorted(set(new_variants) & set(old_variants))},
        }
    return result


def measurements(db, generation):
    release = releases.get_release(db, generation)
    lineage = _lineage(db, generation)
    cache = _load_impressions(db, lineage)
    responses = _load_responses(db, lineage)
    current = _summarize(db, release, lineage, cache, responses)
    parent = release["parent"]
    if parent is None:
        previous = None
    else:
        previous = _summarize(db, releases.get_release(db, parent), _lineage(db, parent), cache, responses)
    return {**current, "previous": previous, "delta": _delta(current, previous) if previous is not None else None}
