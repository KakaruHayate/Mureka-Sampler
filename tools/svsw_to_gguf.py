"""Convert an SVSW .bin to GGUF (F16 weights, merged gate_up/qkv kept as-is)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gguf_writer import svsw_to_gguf  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="SVSW .bin produced by export_svs.py or repack_svsw.py")
    ap.add_argument("dst", nargs="?", help="output .gguf (default: src with .gguf)")
    a = ap.parse_args()
    dst = a.dst or (os.path.splitext(a.src)[0] + ".gguf")
    svsw_to_gguf(a.src, dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
