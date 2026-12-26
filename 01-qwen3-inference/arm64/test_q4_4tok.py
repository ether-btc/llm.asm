#!/usr/bin/env python3
"""Compare four-token Q4 matmul with the established two-token kernel."""
import ctypes
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
P = ctypes.c_void_p
U = ctypes.c_uint64


class Q4FourTokenTest(unittest.TestCase):
    def test_parity(self):
        variants = [("baseline", [])]
        if "asimddp" in Path("/proc/cpuinfo").read_text().split():
            variants.append(("dotprod", ["-march=armv8.2-a+dotprod", "-Wa,--defsym,DOTPROD=1"]))
        with tempfile.TemporaryDirectory() as tmp:
            for name, flags in variants:
                with self.subTest(variant=name):
                    library = Path(tmp) / (name + ".so")
                    subprocess.run([os.environ.get("CC", "cc"), "-shared", "-fPIC",
                                    *flags, "-I", str(HERE), str(HERE / "q4.S"),
                                    "-o", str(library)], check=True)
                    lib = ctypes.CDLL(str(library))
                    two = lib.matmul_q4_0_2tok
                    two.argtypes = [P, P, P, P, P, U, U, U]
                    two.restype = None
                    four = lib.matmul_q4_0_4tok
                    four.argtypes = [P, P, P, P, P, P, P, P, U, U, U, P]
                    four.restype = None
                    for k in (64, 128, 192, 256):
                        for rows in (0, 1, 3, 7):
                            with self.subTest(k=k, rows=rows):
                                self.compare(two, four, k, rows)

    def compare(self, two, four, k, rows):
        rng = random.Random(10000 * k + rows)
        weights = bytearray()
        for _ in range(max(rows, 1)):
            weights.extend(rng.randrange(256) for _ in range(k // 2))
            for _ in range(k // 32):
                weights.extend(struct.pack("<e", rng.uniform(-2, 2)))
        w = ctypes.create_string_buffer(bytes(weights))
        inputs = []
        for _ in range(4):
            data = bytes(rng.randrange(256) for _ in range(k))
            scales = b"".join(struct.pack("<f", rng.uniform(-1, 1))
                              for _ in range(k // 32))
            inputs.append(ctypes.create_string_buffer(data + scales))
        # Extra elements catch stores beyond the requested row count, including zero.
        array = ctypes.c_float * (rows + 2)
        reference = [array(*([12345.0] * (rows + 2))) for _ in range(4)]
        actual = [array(*([12345.0] * (rows + 2))) for _ in range(4)]
        for i in (0, 2):
            two(w, inputs[i], inputs[i + 1], reference[i], reference[i + 1], rows, k, 1)
        four(w, *inputs, *actual[:3], rows, k, 1, actual[3])
        for token in range(4):
            self.assertEqual(bytes(actual[token]), bytes(reference[token]),
                             f"token={token}, K={k}, rows={rows}")


if __name__ == "__main__":
    unittest.main()
