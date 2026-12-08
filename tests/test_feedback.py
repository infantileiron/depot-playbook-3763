from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from app.domain.contracts import POLICY, RECORDS
from app.errors import BusinessError, Conflict, Forbidden
from tests.support import CatalogCase, EDITOR, PUBLISHER, VIEWER, nonempty_example

TEST_POLICY = {**POLICY, "test_feedback_generation": True}

# Two query phrasings resolve to the same first paragraph but differ in the rest
# of the answer: pickup-window alone vs pickup-window followed by pickup-late.
SAME_LEAD = {"text": "pickup late booking"}
LEAD_ONLY = {"text": "booking"}


class FeedbackAndRetryTests(CatalogCase):
    def observe(self, query=None, item=None):
        query = query or nonempty_example()[0]
        result = self.catalog.search(VIEWER, query, observe=True)
        return {"impression_id": result["impression_id"], "item_id": item or result["items"][0]["id"],
                "event": "selected"}

    def answer_groups(self, generation):
        return {group["first_item"]: group for group in
                self.catalog.measurements(PUBLISHER, generation)["answer_groups"]}

    def access_only_publish(self, generation):
        # Internal contact paragraph moves within staff-only scope; the visitor's
        # cited answers for pickup questions are unchanged.
        return self.edit("operate", {"command": "change-access",
                                     "payload": {"id": "intake-inspection", "access": "public",
                                                 "expected_version": 5},
                                     "expected_generation": generation}, "contact-scope")["generation"]

    def test_duplicate_feedback_is_counted_once(self):
        generation = self.seed()
        payload = self.observe()
        self.assertTrue(self.catalog.add_feedback(VIEWER, payload)["recorded"])
        self.assertFalse(self.catalog.add_feedback(VIEWER, payload)["recorded"])
        measurements = self.catalog.measurements(PUBLISHER, generation)
        self.assertEqual(measurements["generation"], generation)
        self.assertEqual(measurements["impressions"], 1)
        self.assertEqual(measurements["events"], {"selected": 1})
        group = self.answer_groups(generation)["pickup-window"]
        self.assertEqual(group["impressions"], 1)
        self.assertEqual(group["events"], {"selected": 1})

    def test_answer_group_survives_access_only_release(self):
        old = self.seed()
        for _ in range(40):
            self.catalog.add_feedback(VIEWER, self.observe())
        new = self.access_only_publish(old, )
        measured = self.catalog.measurements(PUBLISHER, new)
        self.assertEqual(measured["impressions"], 0)  # new receipts are still per generation
        self.assertEqual(measured["previous"]["impressions"], 40)
        group = self.answer_groups(new)["pickup-window"]
        self.assertEqual(group["impressions"], 40)
        self.assertEqual(group["events"], {"selected": 40})
        self.assertEqual(measured["delta"]["answer_groups"]["pickup-window"],
                         {"added": False, "removed": False, "impressions": 0,
                          "events": {"completed": 0, "opened": 0, "rejected": 0, "selected": 0},
                          "variants_added": [], "variants_removed": [],
                          "variants": {group["variants"][0]["signature"]:
                                       {"impressions": 0,
                                        "events": {"completed": 0, "opened": 0, "rejected": 0, "selected": 0}}}})

    def test_same_lead_different_tail_is_a_separate_variant(self):
        generation = self.seed()
        for _ in range(40):
            self.catalog.add_feedback(VIEWER, self.observe(SAME_LEAD, "pickup-window"))
        new = self.access_only_publish(generation)
        for _ in range(6):
            self.catalog.add_feedback(VIEWER, self.observe(LEAD_ONLY, "pickup-window"))
        group = self.answer_groups(new)["pickup-window"]
        self.assertEqual(group["impressions"], 46)
        self.assertEqual(group["events"], {"selected": 46})
        variants = {tuple(variant["items"]): variant for variant in group["variants"]}
        self.assertEqual(set(variants), {("pickup-window", "pickup-late"), ("pickup-window",)})
        self.assertEqual(variants[("pickup-window", "pickup-late")]["impressions"], 40)
        self.assertEqual(variants[("pickup-window",)]["impressions"], 6)
        delta = self.catalog.measurements(PUBLISHER, new)["delta"]["answer_groups"]["pickup-window"]
        self.assertEqual(delta["impressions"], 6)
        self.assertEqual(len(delta["variants_added"]), 1)
        self.assertEqual(delta["variants"][variants[("pickup-window", "pickup-late")]["signature"]]["impressions"], 0)

    def test_withdrawn_paragraph_does_not_take_part_in_comparison(self):
        generation = self.seed()
        self.catalog.add_feedback(VIEWER, self.observe(SAME_LEAD, "pickup-late"))
        self.edit("ingest", {"events": [{"id": "pickup-late", "sequence": 2, "withdrawn": True}]}, "retract")
        new = self.edit("publish", {"expected_generation": generation, "revision": 1}, "retract-publish")["generation"]
        group = self.answer_groups(new)["pickup-window"]
        self.assertEqual(group["impressions"], 1)
        self.assertEqual(group["events"], {})  # the receipt targeted the withdrawn paragraph
        self.assertEqual({tuple(variant["items"]) for variant in group["variants"]},
                         {("pickup-window",)})

    def test_concurrent_receipts_and_publish_keep_the_full_group(self):
        generation = self.seed()
        workers = 20
        gate = Barrier(workers + 1)

        def submit(_):
            gate.wait(timeout=10)
            self.catalog.add_feedback(VIEWER, self.observe())

        with ThreadPoolExecutor(max_workers=workers + 1) as pool:
            receipts = [pool.submit(submit, index) for index in range(workers)]
            publish = pool.submit(self.access_only_publish, generation)
            gate.wait(timeout=10)
            for future in receipts:
                future.result()
            new = publish.result()
        group = self.answer_groups(new)["pickup-window"]
        self.assertEqual(group["impressions"], workers)
        self.assertEqual(group["events"], {"selected": workers})

    def test_failed_publish_keeps_previous_group_and_receipts(self):
        generation = self.seed()
        for _ in range(3):
            self.catalog.add_feedback(VIEWER, self.observe())
        staged = self.edit("stage", {"policy": TEST_POLICY}, "stage")
        with self.assertRaisesRegex(Conflict, "failed requested release checks"):
            self.edit("publish", {"revision": staged["revision"], "expected_generation": generation,
                                  "require_match": True,
                                  "examples": [[nonempty_example()[0], "intentionally-wrong"]]}, "failed")
        self.assertEqual(self.catalog.status()["generation"], generation)
        group = self.answer_groups(generation)["pickup-window"]
        self.assertEqual(group["impressions"], 3)
        self.assertEqual(group["events"], {"selected": 3})

    def test_interrupted_receipt_is_not_lost_by_publication(self):
        generation = self.seed()
        payload = self.observe()
        self.catalog.add_feedback(VIEWER, payload)
        result = self.catalog.search(VIEWER, SAME_LEAD, observe=True)
        self.assertTrue(self.catalog.add_feedback(VIEWER, {"impression_id": result["impression_id"],
                                                           "item_id": "pickup-late", "event": "opened"})["recorded"])
        new = self.access_only_publish(generation)
        self.assertEqual(self.catalog.add_feedback(VIEWER, payload)["generation"], generation)
        measured = self.catalog.measurements(PUBLISHER, new)
        self.assertEqual(measured["previous"]["answer_group_impressions"], 2)
        self.assertEqual(self.answer_groups(new)["pickup-window"]["events"], {"opened": 1, "selected": 1})

    def test_feedback_rejects_cross_actor_and_nonexposed_item(self):
        self.seed()
        payload = self.observe()
        with self.assertRaises(Forbidden):
            self.catalog.add_feedback(EDITOR, payload)
        with self.assertRaisesRegex(BusinessError, "absent"):
            self.catalog.add_feedback(VIEWER, dict(payload, item_id="absent-test-item"))

    def test_feedback_attribution_survives_new_release(self):
        old = self.seed()
        selected = self.observe()
        staged = self.edit("stage", {"policy": TEST_POLICY}, "stage")
        new = self.edit("publish", {"revision": staged["revision"], "expected_generation": old}, "new")["generation"]
        self.assertGreater(new, old)
        self.assertEqual(self.catalog.add_feedback(VIEWER, selected)["generation"], old)
        measured = self.catalog.measurements(PUBLISHER, new)
        self.assertEqual(measured["events"], {})
        self.assertEqual(measured["previous"]["events"], {"selected": 1})
        self.assertEqual(measured["delta"]["events"]["selected"], -1)

    def test_retry_key_cannot_be_used_for_different_content(self):
        self.edit("stage", {"policy": TEST_POLICY}, "reused")
        with self.assertRaises(Conflict):
            self.edit("stage", {"policy": {}}, "reused")

    def test_concurrent_identical_retries_share_response_and_one_audit_event(self):
        self.seed()
        workers = 4
        gate = Barrier(workers)
        payload = {"policy": TEST_POLICY}

        def concurrent_stage(_):
            gate.wait(timeout=5)
            return self.edit("stage", payload, "shared-key")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(concurrent_stage, range(workers)))
        self.assertEqual(results, [results[0]] * workers)
        self.assertEqual([e["action"] for e in self.catalog.events(PUBLISHER)].count("stage"), 1)

    def test_concurrent_publish_only_one_wins_expected_generation(self):
        before = self.seed()
        one = self.edit("stage", {"policy": TEST_POLICY}, "one")["revision"]
        two = self.edit("stage", {"policy": {**TEST_POLICY, "marker": 2}}, "two")["revision"]
        gate = Barrier(2)

        def publish(revision):
            gate.wait(timeout=5)
            try:
                updated = self.edit("publish", {"revision": revision, "expected_generation": before}, f"pub-{revision}")
                return updated["generation"]
            except Conflict:
                return "conflict"

        with ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(publish, [one, two]))
        self.assertEqual(result.count("conflict"), 1)
        self.assertEqual(self.catalog.status()["generation"], before + 1)
