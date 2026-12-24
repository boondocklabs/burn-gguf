"""Run against a reviewed wordlab executable with python3 check.py /path/to/wordlab."""
import subprocess
import sys

exe = sys.argv[1]
mask = 2**32 - 1


def rotations(x):
    return [(x << 1 & mask) | (x >> 31), (x >> 1) | ((x & 1) << 31)]


for a, b in [(0, 0), (1, mask), (mask, 1), (0x80000000, 31), (10, 12), (mask, mask), (42, 0)]:
    output = subprocess.check_output([exe, f"{a:#_x}", f"{b:#_b}"], text=True)
    rows = output.splitlines()[2:]
    expected = [
        a, b, a & b, a | b, a ^ b, mask ^ (a & b), mask ^ (a | b), mask ^ (a ^ b),
        mask - a, mask - b, *rotations(a), *rotations(b),
        (a + b) & mask, min(mask, a + b), (a - b) & mask, max(0, a - b),
        min(a, b), max(a, b), abs(a - b), 32 - a.bit_length(),
        (a & -a).bit_length() - 1 if a else 32, bin(a).count("1"), int(f"{a:032b}"[::-1], 2),
    ]
    assert len(rows) == len(expected)
    for row, value in zip(rows, expected):
        _, decimal, hex_value, bits = row.split("|")
        assert value == int(decimal) == int(hex_value, 16) == int(bits, 2), (row, value)

for invalid in ["xyz", "4294967296", "0b102"]:
    result = subprocess.run([exe, invalid, "1"], capture_output=True)
    assert result.stderr and not result.stdout
print("175 rows verified and 3 invalid operands reported")
