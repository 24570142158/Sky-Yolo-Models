"""Offline tests for release selection, source tracking and retry safety."""
import hashlib
import json
import unittest
from unittest.mock import patch

import release_rgb as rgb


def asset(name, data):
    return {"id": len(data), "name": name, "state": "uploaded",
            "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            "browser_download_url": "https://example.org/" + name}


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.source = asset("sky.onnx", b"original")
        self.output = asset("sky-1280x768-rgb-v2.1.5.onnx", b"rgb")
        self.release = {"tag_name": "v2.1.5", "body": "保留原有说明", "id": 42,
                        "assets": [self.source], "draft": False}

    def test_filter_and_name(self):
        self.assertEqual(rgb.plan(self.release), (self.source, self.output["name"], None))
        self.release["assets"].append(asset("README.txt", b"info"))
        self.assertTrue(rgb.plan(self.release))
        self.release["assets"].append(asset("other.onnx", b"unknown"))
        self.assertIsNone(rgb.plan(self.release))
        self.release["assets"].pop(0)
        self.assertIsNone(rgb.plan(self.release))

    def test_existing_and_replaced(self):
        self.release["assets"].append(self.output)
        self.release["body"] += rgb.notes(self.source, self.output)
        self.assertIsNone(rgb.plan(self.release))
        self.release["assets"][0] = asset("sky.onnx", b"changed")
        with self.assertRaisesRegex(ValueError, "原版已更换"):
            rgb.plan(self.release)
        self.release["assets"][0] = self.source
        self.release["assets"][1] = asset(self.output["name"], b"changed")
        with self.assertRaisesRegex(ValueError, "RGB 校验值"):
            rgb.plan(self.release)

    def test_bad_tag_and_incomplete_upload(self):
        self.release["tag_name"] = "../bad"
        with self.assertRaises(ValueError):
            rgb.plan(self.release)
        self.release["tag_name"] = "v1.2"
        self.source["state"] = "starter"
        with self.assertRaises(ValueError):
            rgb.plan(self.release)

    @patch("release_rgb.build")
    @patch("release_rgb.gh")
    def test_upload_then_repair_notes_without_reupload(self, gh, build):
        uploads = []
        build.return_value = rgb.digest(self.output)

        def fake(*args, data=None):
            if args[0] == "release":
                uploads.append(args)
                self.release["assets"].append(self.output)
            elif "/assets/" in args[1]:
                return b"original"
            elif data:
                self.release.update(json.loads(data))
            return json.dumps(self.release).encode()

        gh.side_effect = fake
        for _ in range(2):
            self.release["body"] = "保留原有说明"
            rgb.publish(self.release, *rgb.plan(self.release))
            self.assertTrue(self.release["body"].startswith("保留原有说明"))
            self.assertIsNone(rgb.plan(self.release))
        self.assertEqual(len(uploads), 1)
        self.assertNotIn("--clobber", uploads[0])

    @patch("release_rgb.gh")
    def test_source_replaced_during_conversion(self, gh):
        changed = dict(self.release, assets=[asset("sky.onnx", b"new")])
        gh.return_value = json.dumps(changed).encode()
        with self.assertRaisesRegex(ValueError, "原版模型变化"):
            rgb.refresh(self.release, self.source)


if __name__ == "__main__":
    unittest.main()
