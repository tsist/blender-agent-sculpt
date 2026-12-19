# Licensing and scope

SPDX-License-Identifier: GPL-3.0-or-later

Copyright © 2026 tsist and contributors.

The source, companion skill, documentation and synthetic tests in this distribution are available under the GNU General Public License, version 3 or any later version. See [LICENSE](LICENSE). Keep these notices with redistributed copies. The extension and skill archives contain readable sources. The complete corresponding source and build instructions for the initial release are available in [the tagged repository](https://github.com/tsist/blender-agent-sculpt/tree/v0.2.0).

The main branch includes a read-only subset of the authors’ hard-surface selection and object-user lookup routines and the viewport RGB writer. The portable launcher uses a sculpt-specific subset of the authors’ Blender CLI code. It is independent of a full production workspace. Blender, CPython, NumPy, PowerShell, the operating system and any input assets remain separately supplied under their own terms. No executables, model weights, character references, project files or third-party artwork are bundled. Blender is a trademark of the Blender Foundation. This project is independent of the Blender Foundation.

This software is provided without warranty. Work on disposable copies. Keep job folders private. They may contain unsaved work, absolute paths and geometry.

The Linux read-only file guard in `tools/blenderctl/linux_file_guard.py` is reused from
[blenderctl at 9f545954](https://github.com/tsist/blenderctl/blob/9f545954c2ef33eb4db25c025ee3fd2e571028d4/tools/blenderctl/linux_file_guard.py)
under GPL-3.0-or-later.
