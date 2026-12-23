"""Linux-only runner for the ignored North Rust quality benchmarks."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

SYSROOT = Path(os.environ["NORTH_SYSROOT"]).resolve()
BASE = ["bwrap", "--die-with-parent", "--unshare-all", "--new-session",
        "--clearenv", "--setenv", "PATH", "/usr/bin", "--dev", "/dev",
        "--tmpfs", "/tmp", "--ro-bind", "/usr/lib", "/usr/lib",
        "--ro-bind", "/usr/lib64", "/usr/lib64",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64"]


def compile_rs(work, source, *flags, library=None):
    alias, path = library or ("binary", os.environ["NORTH_OBJECT"])
    lib = Path(path).resolve(strict=True)
    cmd = BASE + ["--ro-bind", "/usr/libexec/gcc", "/usr/libexec/gcc",
                  "--setenv", "LD_LIBRARY_PATH", "/rust/lib",
                  "--ro-bind", "/usr/bin", "/usr/bin", "--ro-bind", SYSROOT,
                  "/rust", "--ro-bind", lib.parent, "/deps",
                  "--bind", work, "/work", "--chdir", "/work",
                  "/rust/bin/rustc", "-Clinker=gcc", "--edition=2024", "--crate-name=candidate",
                  "--extern", f"{alias}=/deps/{lib.name}",
                  "-L", "dependency=/deps", *flags, "-o", "candidate", "-"]
    r = subprocess.run(cmd, input=source, text=True, capture_output=True, timeout=20)
    if r.returncode:
        raise RuntimeError(r.stderr[-1200:])


def run(work, *args, data=""):
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        cmd = BASE + ["--ro-bind", Path(work) / "candidate", "/candidate",
                      "/candidate", *args]
        r = subprocess.run(["prlimit", "--cpu=4", "--as=536870912",
                            "--fsize=1048576", "--nproc=256", "--", *cmd],
                           input=data, text=True, stdout=out, stderr=err, timeout=6)
        out.seek(0)
        err.seek(0)
        return r.returncode, out.read().decode(), err.read().decode()


def tests(source):
    with tempfile.TemporaryDirectory() as work:
        compile_rs(work, source, "--test")
        status, stdout, stderr = run(work, "--test-threads=1", "--color=never")
        match = re.search(r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored", stdout)
        if not match or bool(status) != (match[1] == "FAILED") or int(match[4]):
            raise RuntimeError((stdout + stderr)[-1000:])
        failed = re.findall(r"^test (\S+) \.\.\. FAILED$", stdout, re.M)
        if len(failed) != int(match[3]):
            raise RuntimeError("invalid test output")
        return int(match[2]), failed


if __name__ == "__main__" and sys.argv[1:] == ["feedback"]:
    passed, failed = tests(sys.stdin.read())
    print(passed, *failed)


# Held-out calls are never passed to the decoder or test feedback process.
CHECKS = {
    "merge": [
        "merge(&[]) == vec![]",
        "merge(&[(5,6),(0,2),(2,4),(4,1)]) == vec![(0,4),(5,6)]",
        "merge(&[(0,0),(-2,0),(0,8),(7,9)]) == vec![(-2,9)]",
        "merge(&[(i32::MAX,i32::MAX),(i32::MIN,0)]) == vec![(i32::MIN,0),(i32::MAX,i32::MAX)]",
    ],
    "sum": [
        "sum(&[]) == Some(0)", "sum(&[1,-2]) == Some(-1)",
        "sum(&[i64::MAX,1]) == None", "sum(&[i64::MIN,-1]) == None",
        "sum(&[i64::MAX,1,-1]) == Some(i64::MAX)",
        "sum(&[i64::MIN,-2,2]) == Some(i64::MIN)",
    ],
    "runs": [
        'runs("") == vec![]', 'runs("aaa") == vec![(\'a\',3)]',
        """runs("aabca") == vec![('a',2),('b',1),('c',1),('a',1)]""",
        """runs("🌱🌱é") == vec![('🌱',2),('é',1)]""",
        r"""runs("e\u{301}é") == vec![('e',1),('\u{301}',1),('é',1)]""",
    ],
    "parse": [
        f'parse("{s}") == None' for s in
        ["", " ", " 1", "2 ", "+3", "-0", "_1", "2_", "2__3", "٣", "4294967296", "0x01"]
    ] + ['parse("0") == Some(0)', 'parse("000_1") == Some(1)',
         'parse("4_294_967_295") == Some(u32::MAX)'],
    "elf": ['kind("PROGBITS") == Some(1)', 'kind("NOBITS") == Some(8)',
            'kind("STRTAB") == Some(3)', 'kind("strtab") == None',
            'kind("STRTAB ") == None', 'kind("") == None'],
    "header": ["header() == (62u16,1u32,2u8)"],
}


def score(file):
    name = file.stem.split("_", 1)[-1]
    source = file.read_text()
    print(file.name, end=" ")
    with tempfile.TemporaryDirectory() as work:
        try:
            if name == "sections":
                compile_rs(work, source)
                inventory(work)
            else:
                compile_rs(work, source, "--crate-type=lib")
                Path(work, "candidate").rename(Path(work, "libcandidate.rlib"))
                checks = CHECKS[name]
                body = "".join(f'{i} => assert!({test}),\n' for i, test in enumerate(checks))
                harness = ("\nfn main(){match std::env::args().nth(1).unwrap().parse::<usize>().unwrap(){"
                           + body + "_ => panic!(),}}")
                compile_rs(work, "use generated::*;" + harness,
                           "--extern", "generated=/work/libcandidate.rlib")
                results = [run(work, str(i))[0] == 0 for i in range(len(checks))]
                print("held-out", sum(results), "/", len(results), end=" ")
        except RuntimeError as e:
            print("compile failed", str(e)[:110], end=" ")
    try:
        passed, failed = tests(source)
        print("self", passed, "/", passed + len(failed))
    except RuntimeError as e:
        print("test build failed", str(e)[:100])


def inventory(work):
    import random
    rng = random.Random(42)
    kinds = {"PROGBITS": 1, "STRTAB": 3, "NOBITS": 8}

    def valid(rows):
        lines = ["", "   # preface  "]
        counts = {}
        for j, (kind, size) in enumerate(rows):
            lines.append(f" .s{j % 3} \t {kind}   {size}  ")
            n, total = counts.get(kinds[kind], (0, 0))
            counts[kinds[kind]] = n + 1, total + size
            if j % 4 == 3:
                lines.extend(["\t", "  # middle"])
        expected = "".join(f"{k} {n} {s}\n" for k, (n, s) in sorted(counts.items()))
        expected += f"TOTAL {len(rows)} {sum(size for _, size in rows)}\n"
        return run(work, data="\r\n".join(lines)) == (0, expected, "")

    cases = [[], [("NOBITS", 2**64 - 1)],
             [("STRTAB", 0), ("NOBITS", 7), ("PROGBITS", 5), ("NOBITS", 0)]]
    for _ in range(100):
        cases.append([(rng.choice(list(kinds)), rng.randrange(1 << 48))
                      for _ in range(rng.randrange(1, 60))])
    print("valid", sum(map(valid, cases)), "/", len(cases))
    errors = [".x ??? 0", ".x progbits 5", ".x NOBITS -3", ".x STRTAB 5.3",
              ".x PROGBITS 9 more", ".x PROGBITS", ".x",
              "oops STRTAB 18446744073709551616", "q NOBITS 18446744073709551615",
              "q STRTAB 18446744073709551615", "q PROGBITS NaN", "q PROGBITS 0x10"]
    failed = []
    for row in errors:
        status, out, err = run(work, data=f"# ignored\n\nok NOBITS 1\n{row}\n")
        if status <= 0 or out or not re.search(r"\b4\b", err):
            failed.append(row)
    print("invalid", len(errors) - len(failed), "/", len(errors), failed[:3])


if __name__ == "__main__" and sys.argv[1] == "score":
    for path in sys.argv[2:]:
        score(Path(path))
