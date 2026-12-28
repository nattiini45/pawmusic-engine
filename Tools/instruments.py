"""Build, probe and install the instruments. Nothing here deletes or replaces a file.

build NAME    VST3 in the next free build/NAME, build/NAME-2, ... then probe it. The sample instruments
              keep their bank in build/NAME.bank-HASH, keyed by the bank recipe, so only a changed recipe rebuilds it.
test NAME     probe the installed binary
install NAME  copy the last probed build into the runtime; refuses to replace an installed instrument
"""

import argparse
import hashlib
import shutil
from child_process import run_child
import sys

from layout import ROOT, D, plugin, source_fingerprint
from restore import json, lock, verify

OLD = {"Flint": "sg", "Copper": "picks"}  # bank built inside the build folder
names = sorted(d.name for d in (ROOT / "plugins").iterdir() if (d / (d.name + ".cpp")).is_file())
p = argparse.ArgumentParser()
p.add_argument("action", choices=["build", "test", "install"])
p.add_argument("name", choices=names)
args = p.parse_args()
name = args.name
src = ROOT / "plugins" / name
common = ROOT / "plugins/common"
out = ROOT / "build"
binary = plugin(name)
inside = binary.relative_to(D / name)
mark = out / (name + ".latest")


def probe(target):
    run_child([sys.executable, "-B", src / "probe.py", target], check=True, timeout=900)


if args.action == "build":
    from studio_dist import MARK, check

    if (D / MARK).is_file():
        check()
        if name == "Flint":
            verify(D, {"Flint/Source/emily.zip": json.loads(lock.read_text(encoding="utf-8"))["files"]["Flint/Source/emily.zip"]})
    else:
        verify(D, json.loads(lock.read_text(encoding="utf-8"))["files"])
    sdk = D / "Copper/vendor/DPF"
    out.mkdir(exist_ok=True)
    folder = next(f for f in (out / (name + ("-%d" % i if i > 1 else "")) for i in range(1, 1000)) if not f.exists())
    folder.mkdir()
    binary = folder / inside
    binary.parent.mkdir(parents=True)
    bank = OLD.get(name, name.lower())
    if name in OLD:
        where = folder
    else:
        inputs = [src / "bank.py", common / "bankkit.py"]
        if name in {"Axle", "Breaker"}:
            from sources import verify_source

            verify_source(name, out / "Sources" / name)
            inputs.extend([common / "pickup_bank.py", src / "samples.json"])
        recipe = hashlib.sha256(b"".join(path.read_bytes() for path in inputs)).hexdigest()[:8]
        where = out / ("%s.bank-%s" % (name, recipe))

    built_from = source_fingerprint(name)  # before compiling: an edit made during the build is not in it

    def run(*cmd, cwd=folder, timeout=140):
        run_child(cmd, cwd=cwd, check=True, timeout=timeout)

    if not (where / (bank + ".o")).is_file():
        where.mkdir(exist_ok=True)
        run(sys.executable, "-B", src / "bank.py", cwd=where, timeout=1700)
        run(
            "objcopy",
            "-I",
            "binary",
            "-O",
            "pe-x86-64",
            "-B",
            "i386:x86-64",
            "--rename-section",
            ".data=.rdata,alloc,load,readonly,data,contents",
            bank + ".bin",
            bank + ".o",
            cwd=where,
            timeout=600,
        )
    for file in ("DistrhoPluginInfo.h", name + ".cpp"):
        shutil.copyfile(src / file, folder / file)
    flags = ["g++", "-std=c++17", "-DNDEBUG", "-I.", "-I" + str(where), "-I" + str(common), "-I" + str(sdk / "distrho")]
    # DPF diagnostics embed __FILE__. Do not publish workstation paths in bundles.
    flags.extend([f"-ffile-prefix-map={D}=runtime", f"-ffile-prefix-map={ROOT}=."])
    run(
        *flags,
        "-O2",
        "-DDISTRHO_PLUGIN_TARGET_VST3",
        "-c",
        sdk / "distrho/DistrhoPluginMain.cpp",
        "-o",
        "dpf.o",
    )
    run(
        *flags,
        "-O3",
        "-static",
        "-shared",
        "-Wl,--no-insert-timestamp",  # with these two, the same source and compiler give the same file
        "-Wl,--disable-auto-image-base",  # which would otherwise follow the output folder's name
        name + ".cpp",
        "dpf.o",
        where / (bank + ".o"),
        sdk / "utils/symbols/vst3.def",
        "-lole32",
        "-luuid",
        "-lwinmm",
        "-lcomdlg32",
        "-lgdi32",
        "-o",
        binary,
        timeout=900,
    )
    probe(binary)
    mark.write_text(json.dumps(dict(folder=folder.name, bank=where.name, sources=built_from)), encoding="utf-8")
    print("built", binary)
elif args.action == "install":
    home = D / name
    if (home / (name + ".vst3")).exists():
        raise FileExistsError("%s is installed; move it aside yourself before installing a new build" % name)
    last = json.loads(mark.read_text(encoding="utf-8"))
    built = out / last["folder"] / inside
    probe(built)
    home.mkdir(exist_ok=True)
    shutil.copytree(out / last["folder"] / (name + ".vst3"), home / (name + ".vst3"))
    for extra in ("NOTICE.txt", "sources.json"):
        if (out / last["bank"] / extra).is_file():
            shutil.copyfile(out / last["bank"] / extra, home / extra)
    probe(binary)
    print("installed", binary)
else:
    newest = plugin(name, None)
    probe(newest if newest.is_file() else binary)
print("PASS", name, args.action)
