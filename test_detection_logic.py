import unittest

import detect as D


class DetectionLogicTests(unittest.TestCase):
    def test_yawn_counts_after_duration_and_only_once_while_mouth_stays_open(self):
        timers = D.Timers()

        timers.update(10.0, False, 0.7, mar_limit=0.6, yawn_seconds=1.5)
        timers.update(11.4, False, 0.7, mar_limit=0.6, yawn_seconds=1.5)
        self.assertEqual(timers.yawns, 0)

        timers.update(11.5, False, 0.7, mar_limit=0.6, yawn_seconds=1.5)
        timers.update(13.0, False, 0.7, mar_limit=0.6, yawn_seconds=1.5)
        self.assertEqual(timers.yawns, 1)
        self.assertTrue(timers.counted)

    def test_new_yawn_can_be_counted_after_mouth_closes(self):
        timers = D.Timers()
        timers.update(0.0, False, 0.7, mar_limit=0.6, yawn_seconds=1.0)
        timers.update(1.0, False, 0.7, mar_limit=0.6, yawn_seconds=1.0)
        timers.update(1.1, False, 0.2, mar_limit=0.6, yawn_seconds=1.0)
        timers.update(2.0, False, 0.7, mar_limit=0.6, yawn_seconds=1.0)
        timers.update(3.0, False, 0.7, mar_limit=0.6, yawn_seconds=1.0)
        self.assertEqual(timers.yawns, 2)

    def test_eye_mode_uses_per_session_ear_threshold(self):
        self.assertTrue(D.eyes_closed("EAR", 0.12, None, ear_limit=0.13))
        self.assertFalse(D.eyes_closed("EAR", 0.12, None, ear_limit=0.11))

    def test_calibration_rejects_too_few_samples_and_clamps_threshold(self):
        self.assertEqual(D.calibrated_ear_limit([0.3, 0.31]), D.EAR_LIMIT)
        self.assertEqual(D.calibrated_ear_limit([0.3, 0.31], fallback=0.14), 0.14)
        self.assertEqual(D.calibrated_ear_limit([0.4] * 5), 0.2)


if __name__ == "__main__":
    unittest.main()
