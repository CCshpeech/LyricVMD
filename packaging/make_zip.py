"""Package the portable directory with order and timestamps independent of the build machine."""
from pathlib import Path
import shutil
import sys
import zipfile

root, destination = map(Path, sys.argv[1:3])
with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            name = (Path("LyricVMD_Portable") / path.relative_to(root)).as_posix()
            entry = zipfile.ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            with path.open("rb") as source, archive.open(entry, "w") as output:
                shutil.copyfileobj(source, output)
