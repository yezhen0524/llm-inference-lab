import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gate


class Tests(unittest.TestCase):
    def test_prepare_and_verify(self):
        data = {n: ("fixture:" + n).encode() for n in gate.FILES}
        def fetch(url, timeout):
            if "/api/" in url:
                siblings = []
                for n, b in data.items():
                    git = hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
                    siblings.append(dict(rfilename=n, size=len(b), blobId=git))
                return io.BytesIO(json.dumps(dict(id=gate.MODEL, sha=gate.REV, siblings=siblings)).encode())
            return io.BytesIO(data[url.rsplit("/", 1)[1]])
        with tempfile.TemporaryDirectory() as d, patch.object(gate, "urlopen", fetch):
            dest = Path(d)/"snapshot"
            with self.assertRaisesRegex(ValueError, "weight digest"):
                gate.prepare(dest)
            self.assertFalse(dest.exists())
            with patch.object(gate, "SHA", hashlib.sha256(data[gate.WEIGHT]).hexdigest()):
                gate.prepare(dest)
                gate.verify(dest)
                with self.assertRaisesRegex(ValueError, "already exists"):
                    gate.prepare(dest)
                (dest/"tokenizer.json").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Changed snapshot"):
                    gate.verify(dest)

    def test_logits(self):
        self.assertTrue(gate.assess([5,2], [5.0001,2])["passed"])
        self.assertFalse(gate.assess([5,2], [6,2])["passed"])
        self.assertFalse(gate.assess([1,1.00001], [1.00001,1])["passed"])
        self.assertFalse(gate.assess([1,2], [1,float("nan")])["passed"])
        with self.assertRaises(ValueError):
            gate.assess([1,2], [1,2,3])

    def test_cache_trace(self):
        calls = []
        def forward(ids, cached, past):
            prefix = list(past or []) + ids
            calls.append((cached, list(ids)))
            idx = (sum(prefix)+1)%5
            return [int(i==idx) for i in range(5)], prefix if cached else None
        r = gate.trace_case([2,4], 3, 99, forward)
        self.assertTrue(r["passed"])
        self.assertEqual(r["generated"], [2,4,3])
        self.assertEqual(calls, [(False,[2,4]),(True,[2,4]),(False,[2,4,2]),(True,[2]),(False,[2,4,2,4]),(True,[4])])
        self.assertEqual(gate.trace_case([2,4], 3, 2, forward)["stop"], "eos")

    def test_mismatch_and_absent_cache(self):
        def divergent(ids,cached,past):
            return ([2,1] if cached else [1,2]), list(ids)
        r = gate.trace_case([0], 8, 99, divergent)
        self.assertFalse(r["passed"])
        self.assertEqual(len(r["rows"]), 1)
        with self.assertRaisesRegex(ValueError,"no KV"):
            gate.trace_case([0],8,99,lambda *args: ([2,1], None))


if __name__ == "__main__":
    unittest.main()
