#!/usr/bin/env python
# SPDX-License-Identifier: BSD-3-Clause

from phonopy.cui.phonopy_script import main


def run():
    """Run phonopy-load script."""
    # REMOVE-AT-V5: print that phonopy-load was removed in v5.0 and that
    # phonopy takes the same arguments, then exit with status 1.
    argparse_control = {
        "load_phonopy_yaml": True,
        "mode": "run",
        "deprecated_command": "phonopy-load",
    }
    main(**argparse_control)
