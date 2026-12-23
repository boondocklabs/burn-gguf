"""Create never-before-seen Rust libraries and score blind generation."""
import json
import os
from pathlib import Path
import secrets
import string
import subprocess
import sys
import tempfile

from evaluate import compile_rs, run


def prepare(folder):
    dep = folder / "opaque"
    (dep / "src").mkdir(parents=True)
    (folder / "src").mkdir()
    (folder / "src/lib.rs").touch()
    manifest = '[package]\nname="{}"\nversion="0.1.0"\nedition="2024"\n'
    (folder / "Cargo.toml").write_text(manifest.format("alias-example") +
                                       '[dependencies]\nnovel={package="opaque",path="opaque"}\n')
    (dep / "Cargo.toml").write_text(manifest.format("opaque"))
    def suffix():
        if os.environ.get("NORTH_NOVEL_NAMES") == "letters":
            return "".join(secrets.choice(string.ascii_lowercase) for _ in range(14))
        return secrets.token_hex(8)

    names = ["f_" + suffix() for _ in range(5)]
    (folder / "names.json").write_text(json.dumps(names))
    a, b, c, d, e = names
    (dep / "src/lib.rs").write_text(f"""
pub fn {a}(x:u32)->u16 {{ (x.rotate_left(7) as u16) ^ 51703 }}
pub fn {b}(x:u16)->u64 {{ (x as u64) * 6359 + 913 }}
pub fn {c}(x:u64)->u8 {{ (x ^ (x >> 11)) as u8 }}
pub fn {d}(x:u32)->u32 {{ x.wrapping_mul(2) }}
pub fn {e}(x:u32)->u32 {{ x.wrapping_mul(3) }}
""")
    env = dict(os.environ, CARGO_TARGET_DIR=str(folder / "target"))
    for args in [["build"], ["doc"], ["metadata", "--format-version", "1"]]:
        r = subprocess.run(["cargo", args[0], "--offline", *args[1:]], cwd=folder,
                           env=env, check=True, stdout=subprocess.PIPE)
        if args[0] == "metadata":
            (folder / "metadata.json").write_bytes(r.stdout)


def score(folder, source_dir):
    a, b, c, d, e = json.loads((folder / "names.json").read_text())
    library = ("novel", next((folder / "target/debug/deps").glob("libopaque-*.rlib")))
    for task, expected in [("open", [a, b, c]), ("typed", [a, b, c]),
                           ("double", [d]), ("triple", [e])]:
        path = source_dir / (task + ".rs")
        print(folder.name, source_dir.name, task, end=" ")
        if not path.exists():
            print("incomplete")
            continue
        source = path.read_text()
        called = [name for name in [a, b, c, d, e] if name in source]
        print("symbols", len(set(expected) & set(called)), "/", len(expected), end=" ")
        oracle = "x"
        for name in expected:
            oracle = f"novel::{name}({oracle})"
        harness = """
fn main() {
    let mut cases = vec![0u32, 1, 2, 255, 65535, u32::MAX, 1 << 31];
    cases.extend((0..256u32).map(|i| i.wrapping_mul(2654435761).wrapping_add(19)));
    for x in cases {
        assert_eq!(generated::transform(x), ORACLE);
    }
    println!("verified");
}
""".replace("ORACLE", oracle)
        with tempfile.TemporaryDirectory() as work:
            try:
                compile_rs(work, source, "--crate-type=lib", library=library)
                Path(work, "candidate").rename(Path(work, "libcandidate.rlib"))
                compile_rs(work, harness, "--extern", "generated=/work/libcandidate.rlib",
                           library=library)
            except RuntimeError as err:
                lines = str(err).splitlines()
                print("compile failed", next((s for s in lines if s.startswith("error")), lines[0])[:120])
                continue
            result = run(work)
            print("pass" if result == (0, "verified\n", "") else "behavior failed")


if __name__ == "__main__":
    root = Path(os.environ["NORTH_NOVEL_DIR"]).resolve()
    if sys.argv[1] == "prepare":
        root.mkdir()
        (root / "plain").mkdir()
        for i in range(3):
            prepare(root / f"api{i}")
    elif sys.argv[1] == "score":
        for i in range(3):
            folder = root / f"api{i}"
            score(folder, root / "plain")
            score(folder, folder)
            if (folder / "locals").exists():
                score(folder, folder / "locals")
