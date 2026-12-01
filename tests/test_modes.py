import unittest

import modes


class ModeCycleTest(unittest.TestCase):
    def test_order_and_wrap(self):
        self.assertEqual(modes.next_mode("chat"), "research")
        self.assertEqual(modes.next_mode("research"), "plan")
        self.assertEqual(modes.next_mode("plan"), "build")
        self.assertEqual(modes.next_mode("build"), "auto")
        self.assertEqual(modes.next_mode("auto"), "chat")

    def test_unknown_mode_starts_the_cycle(self):
        self.assertEqual(modes.next_mode("nonsense"), "chat")

    def test_normalize(self):
        self.assertEqual(modes.normalize(" BUILD "), "build")
        self.assertIsNone(modes.normalize("turbo"))
        self.assertTrue(modes.is_mode("auto"))
        self.assertFalse(modes.is_mode("yolo"))

    def test_every_mode_is_described(self):
        self.assertEqual(set(modes.MODE_DESCRIPTIONS), set(modes.MODE_ORDER))


class ApprovalTest(unittest.TestCase):
    def test_plan_approvals(self):
        for text in ("build it", "go ahead", "Approved", "yes", "do it.", "proceed"):
            self.assertTrue(modes.is_approval(text), text)

    def test_not_an_approval(self):
        for text in ("build the parser", "yes but change the schema", "", "no"):
            self.assertFalse(modes.is_approval(text), text)


class PermissionQuestionTest(unittest.TestCase):
    def test_detects_permission_questions(self):
        for text in ("Would you like me to add tests?",
                     "Shall I continue with the build?",
                     "Let me know if you want the report.",
                     "Awaiting your approval before I touch the header."):
            self.assertTrue(modes.asks_permission(text), text)

    def test_does_not_flag_normal_finish(self):
        for text in ("Done. Tests pass: 212 OK.", "The build is complete and verified.", ""):
            self.assertFalse(modes.asks_permission(text), text)


if __name__ == "__main__":
    unittest.main()
