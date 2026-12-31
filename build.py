# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

root = Path(__file__).resolve().parent
with ZipFile('vork_blender.zip', 'w') as archive:
    for path in sorted((root / 'vork_blender').iterdir()):
        if path.is_file() and (path.suffix in {'.py', '.slang', '.md', '.txt', '.svg'} or path.name == 'LICENSE'):
            entry = ZipInfo(path.relative_to(root).as_posix())
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, path.read_bytes(), ZIP_DEFLATED)
