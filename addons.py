#!/usr/bin/env python3
"""
PyIMAnalisys Add-on System
==========================

addons.py

Standalone add-on development, packaging, inspection, installation,
documentation, dependency management, and launching utility.

Package format:

addon-name.zip
|
|-- CONTENT/
|-- files/
|-- requirements.txt
|-- optional.txt
|-- init.sh
|
|-- app/
|   |-- __launch__.py
|   |-- main.py
|
|-- INFO/
    |-- _appinfo_.json
    |-- README.md
    |-- LICENSE.md

Commands:

    python3 addons.py init
    python3 addons.py build
    python3 addons.py install addon-name.zip
    python3 addons.py uninstall addon-name
    python3 addons.py launch addon-name
    python3 addons.py list
    python3 addons.py inspect addon-name.zip

    python3 addons.py addon-name genreadme
    python3 addons.py addon-name genreadme --autovi
    python3 addons.py addon-name license

    python3 addons.py addon-name view
    python3 addons.py addon-name view info
    python3 addons.py addon-name view readme
    python3 addons.py addon-name view license
    python3 addons.py addon-name view files
    python3 addons.py addon-name view requirements
    python3 addons.py addon-name view init
    python3 addons.py addon-name view launch
    python3 addons.py addon-name view main

Python 3.10+
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import zipfile

from pathlib import Path
from typing import Any, Optional


# ============================================================
# APPLICATION CONSTANTS
# ============================================================

PROGRAM_NAME = "PyIMAnalisys Add-on Manager"

PROGRAM_VERSION = "1.0.0"

ADDON_FORMAT_VERSION = "1"

ADDON_API_VERSION = "1"

PYTHON_MINIMUM = (3, 10)

DEFAULT_INSTALL_DIRECTORY = (
    Path.home()
    / ".local"
    / "share"
    / "pyimanalisys"
    / "addons"
)

DEFAULT_CACHE_DIRECTORY = (
    Path.home()
    / ".cache"
    / "pyimanalisys"
    / "addons"
)

CONFIG_DIRECTORY = (
    Path.home()
    / ".config"
    / "pyimanalisys"
)

CONFIG_FILE = CONFIG_DIRECTORY / "addons.json"

MAX_ARCHIVE_SIZE = 1024 * 1024 * 1024

MAX_EXTRACTED_SIZE = 2 * 1024 * 1024 * 1024

MAX_FILE_COUNT = 10000

MAX_METADATA_SIZE = 1024 * 1024

SUPPORTED_LICENSES = {
    "MIT",
    "Apache-2.0",
    "GPL-3.0",
    "BSD-3-Clause",
    "BSD-2-Clause",
    "MPL-2.0",
    "Unlicense",
    "ISC",
    "LGPL-3.0",
    "AGPL-3.0",
    "CC0-1.0",
}

REQUIRED_DIRECTORIES = (
    "app",
    "INFO",
)

OPTIONAL_DIRECTORIES = (
    "CONTENT",
    "files",
)

REQUIRED_FILES = (
    "init.sh",
    "app/__launch__.py",
    "app/main.py",
    "INFO/_appinfo_.json",
)

OPTIONAL_FILES = (
    "requirements.txt",
    "optional.txt",
    "INFO/README.md",
    "INFO/LICENSE.md",
)

VIEWABLE_FILES = {
    "info": "INFO/_appinfo_.json",
    "readme": "INFO/README.md",
    "license": "INFO/LICENSE.md",
    "requirements": "requirements.txt",
    "optional": "optional.txt",
    "init": "init.sh",
    "launch": "app/__launch__.py",
    "main": "app/main.py",
}


# ============================================================
# TERMINAL OUTPUT
# ============================================================

class Colors:

    ENABLED = (
        sys.stdout.isatty()
        and os.environ.get("NO_COLOR") is None
    )

    RESET = "\033[0m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"
    BOLD = "\033[1m"


def color(value: str, selected: str) -> str:

    if not Colors.ENABLED:
        return value

    return selected + value + Colors.RESET


def print_banner() -> None:

    print()

    print(color(
        "PyIMAnalisys Add-on Manager",
        Colors.BOLD + Colors.CYAN
    ))

    print(color(
        "Standalone Add-on Development and Installation System",
        Colors.GRAY
    ))

    print(
        f"Version {PROGRAM_VERSION}"
    )

    print()


def success(message: str) -> None:

    print(
        color("[SUCCESS] ", Colors.GREEN)
        + message
    )


def warning(message: str) -> None:

    print(
        color("[WARNING] ", Colors.YELLOW)
        + message
    )


def error(message: str) -> None:

    print(
        color("[ERROR] ", Colors.RED)
        + message,
        file=sys.stderr
    )


def info(message: str) -> None:

    print(
        color("[INFO] ", Colors.CYAN)
        + message
    )


def section(message: str) -> None:

    print()

    print(
        color(message, Colors.BOLD + Colors.BLUE)
    )

    print("-" * min(len(message), 72))


def ask(
    message: str,
    default: Optional[str] = None
) -> str:

    if default is not None:

        result = input(
            f"{message} [{default}]: "
        ).strip()

        return result or default

    return input(
        f"{message}: "
    ).strip()


def confirm(
    message: str,
    default: bool = False
) -> bool:

    suffix = "Y/n" if default else "y/N"

    answer = input(
        f"{message} [{suffix}]: "
    ).strip().lower()

    if not answer:
        return default

    return answer in (
        "y",
        "yes",
        "true",
        "1",
    )


# ============================================================
# GENERAL UTILITIES
# ============================================================

def check_python_version() -> None:

    current = sys.version_info[:2]

    if current < PYTHON_MINIMUM:

        raise RuntimeError(
            "Python 3.10 or newer is required."
        )


def normalize_identifier(value: str) -> str:

    value = value.strip().lower()

    value = re.sub(
        r"[^a-z0-9_-]+",
        "-",
        value
    )

    value = value.strip("-_")

    if not value:
        raise ValueError(
            "Invalid add-on identifier."
        )

    if len(value) > 80:
        raise ValueError(
            "Add-on identifier is too long."
        )

    return value


def safe_display(value: Any) -> str:

    if value is None:
        return "Not specified"

    return str(value)


def read_text(
    path: Path,
    maximum: int = 5 * 1024 * 1024
) -> str:

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.stat().st_size > maximum:
        raise ValueError(
            f"File is too large: {path}"
        )

    return path.read_text(
        encoding="utf-8"
    )


def write_text(
    path: Path,
    content: str
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        content,
        encoding="utf-8"
    )


def calculate_sha256(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        while True:

            chunk = handle.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def human_size(size: int) -> str:

    units = (
        "B",
        "KB",
        "MB",
        "GB",
        "TB",
    )

    value = float(size)

    for unit in units:

        if value < 1024:
            return f"{value:.2f} {unit}"

        value /= 1024

    return f"{value:.2f} PB"


def get_timestamp() -> str:

    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()


def ensure_directory(path: Path) -> None:

    path.mkdir(
        parents=True,
        exist_ok=True
    )


def safe_remove(path: Path) -> None:

    if path.is_symlink() or path.is_file():

        path.unlink()

    elif path.is_dir():

        shutil.rmtree(path)


# ============================================================
# CONFIGURATION
# ============================================================

class Configuration:

    def __init__(self) -> None:

        self.data = {
            "install_directory": str(
                DEFAULT_INSTALL_DIRECTORY
            ),
            "cache_directory": str(
                DEFAULT_CACHE_DIRECTORY
            ),
            "install_dependencies_by_default": False,
            "allow_optional_dependencies": False,
        }

        self.load()

    def load(self) -> None:

        if not CONFIG_FILE.exists():
            return

        try:

            content = read_text(
                CONFIG_FILE,
                256 * 1024
            )

            loaded = json.loads(content)

            if isinstance(loaded, dict):

                self.data.update(loaded)

        except (
            OSError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:

            warning(
                f"Could not load configuration: {exc}"
            )

    def save(self) -> None:

        ensure_directory(CONFIG_DIRECTORY)

        write_text(
            CONFIG_FILE,
            json.dumps(
                self.data,
                indent=4
            )
        )

    @property
    def install_directory(self) -> Path:

        return Path(
            self.data["install_directory"]
        ).expanduser().resolve()

    @property
    def cache_directory(self) -> Path:

        return Path(
            self.data["cache_directory"]
        ).expanduser().resolve()


CONFIG = Configuration()


# ============================================================
# ADD-ON PROJECT DISCOVERY
# ============================================================

def is_addon_project(path: Path) -> bool:

    metadata = (
        path
        / "INFO"
        / "_appinfo_.json"
    )

    main = (
        path
        / "app"
        / "main.py"
    )

    return (
        metadata.is_file()
        and main.is_file()
    )


def locate_addon_project(
    identifier: str,
    base_directory: Optional[Path] = None
) -> Path:

    identifier = normalize_identifier(
        identifier
    )

    base = (
        base_directory
        or Path.cwd()
    ).resolve()

    candidates = [
        base / identifier,
        base,
    ]

    for candidate in candidates:

        if is_addon_project(candidate):

            metadata = load_metadata(candidate)

            metadata_id = normalize_identifier(
                metadata["id"]
            )

            if metadata_id == identifier:

                return candidate

    raise FileNotFoundError(
        f"Could not locate add-on project: {identifier}"
    )


def load_metadata(
    project_directory: Path
) -> dict[str, Any]:

    metadata_path = (
        project_directory
        / "INFO"
        / "_appinfo_.json"
    )

    if not metadata_path.is_file():

        raise FileNotFoundError(
            "Missing INFO/_appinfo_.json"
        )

    if metadata_path.stat().st_size > MAX_METADATA_SIZE:

        raise ValueError(
            "Metadata file exceeds size limit."
        )

    metadata = json.loads(
        read_text(
            metadata_path,
            MAX_METADATA_SIZE
        )
    )

    if not isinstance(metadata, dict):

        raise ValueError(
            "Metadata must contain a JSON object."
        )

    required = (
        "id",
        "name",
        "version",
        "author",
        "description",
    )

    for field in required:

        if not metadata.get(field):

            raise ValueError(
                f"Missing metadata field: {field}"
            )

    metadata["id"] = normalize_identifier(
        metadata["id"]
    )

    return metadata


# ============================================================
# PROJECT TEMPLATES
# ============================================================

def create_metadata_template(
    identifier: str,
    name: str,
    author: str,
    email: str,
    description: str,
    license_name: str
) -> dict[str, Any]:

    return {
        "id": identifier,
        "name": name,
        "version": "1.0.0",
        "author": author,
        "email": email,
        "description": description,
        "license": license_name,
        "api_version": ADDON_API_VERSION,
        "format_version": ADDON_FORMAT_VERSION,
        "entry_point": "app/main.py",
        "python_requires": ">=3.10",
        "created": get_timestamp(),
        "website": "",
        "repository": "",
        "keywords": [],
    }


LAUNCH_TEMPLATE = '''#!/usr/bin/env python3
"""
PyIMAnalisys Add-on Launcher.

This file is generated by addons.py.

It starts the add-on main.py entry point.
"""

from pathlib import Path
import runpy
import sys


APP_DIRECTORY = Path(__file__).resolve().parent

PROJECT_DIRECTORY = APP_DIRECTORY.parent

MAIN_FILE = APP_DIRECTORY / "main.py"


def main():

    if not MAIN_FILE.is_file():

        raise FileNotFoundError(
            f"Missing add-on main file: {MAIN_FILE}"
        )

    project_path = str(PROJECT_DIRECTORY)

    if project_path not in sys.path:

        sys.path.insert(
            0,
            project_path
        )

    sys.argv[0] = str(MAIN_FILE)

    runpy.run_path(
        str(MAIN_FILE),
        run_name="__main__"
    )


if __name__ == "__main__":

    main()
'''


MAIN_TEMPLATE = '''#!/usr/bin/env python3
"""
Example PyIMAnalisys Add-on.

Replace this example with your application.
"""

from pathlib import Path


ADDON_DIRECTORY = Path(__file__).resolve().parent.parent

CONTENT_DIRECTORY = ADDON_DIRECTORY / "CONTENT"

FILES_DIRECTORY = ADDON_DIRECTORY / "files"


def main():

    print("Hello from your PyIMAnalisys add-on!")

    print(
        f"Add-on directory: {ADDON_DIRECTORY}"
    )

    print(
        "Your application is running successfully."
    )


if __name__ == "__main__":

    main()
'''


INIT_TEMPLATE = '''#!/bin/sh

# PyIMAnalisys Add-on Initialization Script
#
# This script is included in the add-on package.
# It is not automatically executed during installation.
#
# Add your own initialization instructions below.

set -eu

ADDON_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

echo "Initializing add-on..."

echo "Add-on directory: $ADDON_ROOT"

echo "Initialization completed."
'''


# ============================================================
# ADD-ON INITIALIZATION
# ============================================================

def initialize_addon(
    identifier: Optional[str] = None
) -> Path:

    section("Initialize a new add-on")

    if identifier is None:

        identifier = ask(
            "Add-on identifier"
        )

    identifier = normalize_identifier(
        identifier
    )

    name = ask(
        "Application name",
        identifier.replace("-", " ").title()
    )

    author = ask(
        "Author",
        "Developer"
    )

    email = ask(
        "Email",
        ""
    )

    description = ask(
        "Description",
        "A PyIMAnalisys add-on."
    )

    license_name = ask(
        "License",
        "MIT"
    )

    destination = (
        Path.cwd()
        / identifier
    ).resolve()

    if destination.exists():

        raise FileExistsError(
            f"Directory already exists: {destination}"
        )

    metadata = create_metadata_template(
        identifier=identifier,
        name=name,
        author=author,
        email=email,
        description=description,
        license_name=license_name,
    )

    ensure_directory(destination)

    for directory in (
        "CONTENT",
        "files",
        "app",
        "INFO",
    ):

        ensure_directory(
            destination / directory
        )

    write_text(
        destination / "INFO" / "_appinfo_.json",
        json.dumps(
            metadata,
            indent=4
        )
    )

    write_text(
        destination / "app" / "__launch__.py",
        LAUNCH_TEMPLATE
    )

    write_text(
        destination / "app" / "main.py",
        MAIN_TEMPLATE
    )

    write_text(
        destination / "init.sh",
        INIT_TEMPLATE
    )

    write_text(
        destination / "requirements.txt",
        "# Required application dependencies.\n"
    )

    write_text(
        destination / "optional.txt",
        "# Optional application dependencies.\n"
    )

    success(
        f"Created add-on project: {destination}"
    )

    info(
        "The generated project is ready for customization."
    )

    print()

    print(
        "Project structure:"
    )

    display_tree(destination)

    return destination


# ============================================================
# DIRECTORY TREE
# ============================================================

def display_tree(
    directory: Path,
    prefix: str = "",
    depth: int = 0,
    maximum_depth: int = 8
) -> None:

    if depth >= maximum_depth:
        return

    try:

        entries = sorted(
            directory.iterdir(),
            key=lambda item: (
                not item.is_dir(),
                item.name.lower()
            )
        )

    except OSError:

        return

    entries = [
        entry
        for entry in entries
        if entry.name != "__pycache__"
    ]

    for index, entry in enumerate(entries):

        final = index == len(entries) - 1

        connector = (
            "└── "
            if final
            else "├── "
        )

        print(
            prefix
            + connector
            + entry.name
            + ("/" if entry.is_dir() else "")
        )

        if entry.is_dir():

            next_prefix = (
                prefix
                + ("    " if final else "│   ")
            )

            display_tree(
                entry,
                next_prefix,
                depth + 1,
                maximum_depth
            )


# ============================================================
# DOCUMENTATION GENERATION
# ============================================================

def generate_readme_content(
    metadata: dict[str, Any]
) -> str:

    name = metadata["name"]

    identifier = metadata["id"]

    version = metadata["version"]

    author = metadata["author"]

    description = metadata["description"]

    license_name = metadata.get(
        "license",
        "Not specified"
    )

    email = metadata.get(
        "email",
        ""
    )

    keywords = metadata.get(
        "keywords",
        []
    )

    keyword_text = ", ".join(
        str(item)
        for item in keywords
    )

    lines = [
        f"# {name}",
        "",
        f"> {description}",
        "",
        "## Application Information",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Name | {name} |",
        f"| ID | `{identifier}` |",
        f"| Version | {version} |",
        f"| Author | {author} |",
        f"| License | {license_name} |",
        f"| API version | {metadata.get('api_version', '1')} |",
        f"| Python | {metadata.get('python_requires', '>=3.10')} |",
        "",
    ]

    if email:

        lines.extend([
            f"| Email | {email} |",
            "",
        ])

    if keyword_text:

        lines.extend([
            f"**Keywords:** {keyword_text}",
            "",
        ])

    lines.extend([
        "## Overview",
        "",
        description,
        "",
        "## Installation",
        "",
        "Install this add-on using the PyIMAnalisys Add-on Manager:",
        "",
        "```bash",
        f"python3 addons.py install {identifier}.zip",
        "```",
        "",
        "## Launching",
        "",
        "```bash",
        f"python3 addons.py launch {identifier}",
        "```",
        "",
        "You can also run the generated launcher directly:",
        "",
        "```bash",
        "python3 app/__launch__.py",
        "```",
        "",
        "## Dependencies",
        "",
        "Required dependencies are listed in `requirements.txt`.",
        "",
        "Optional dependencies are listed in `optional.txt`.",
        "",
        "Install dependencies only after reviewing their contents.",
        "",
        "## Directory Structure",
        "",
        "```text",
        f"{identifier}/",
        "|-- CONTENT/",
        "|-- files/",
        "|-- init.sh",
        "|-- requirements.txt",
        "|-- optional.txt",
        "|",
        "|-- app/",
        "|   |-- __launch__.py",
        "|   |-- main.py",
        "|",
        "|-- INFO/",
        "|   |-- _appinfo_.json",
        "|   |-- README.md",
        "|   |-- LICENSE.md",
        "```",
        "",
        "## Configuration",
        "",
        "Application metadata is stored in:",
        "",
        "`INFO/_appinfo_.json`",
        "",
        "## Development",
        "",
        "Modify `app/main.py` to implement your application.",
        "",
        "The generated `app/__launch__.py` starts the main application.",
        "",
        "## License",
        "",
        f"This project is distributed under the {license_name} license.",
        "",
        "See `LICENSE.md` for the complete license text.",
        "",
        "---",
        "",
        f"Generated by {PROGRAM_NAME}.",
        "",
    ])

    return "\n".join(lines)


def open_default_editor(path: Path) -> bool:

    path = path.resolve()

    system = platform.system().lower()

    candidates = []

    if system == "windows":

        candidates.append([
            "cmd",
            "/c",
            "start",
            "",
            str(path),
        ])

    elif system == "darwin":

        candidates.append([
            "open",
            str(path),
        ])

    else:

        candidates.append([
            "xdg-open",
            str(path),
        ])

    for command in candidates:

        executable = shutil.which(
            command[0]
        )

        if executable is None:
            continue

        try:

            subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

            return True

        except OSError:
            continue

    return False


def generate_readme(
    identifier: str,
    auto_view: bool = False
) -> None:

    project = locate_addon_project(
        identifier
    )

    metadata = load_metadata(
        project
    )

    readme = (
        project
        / "INFO"
        / "README.md"
    )

    if readme.exists():

        if not confirm(
            "README already exists. Overwrite it?"
        ):

            warning(
                "README generation cancelled."
            )

            return

    content = generate_readme_content(
        metadata
    )

    write_text(
        readme,
        content
    )

    success(
        f"README generated: {readme}"
    )

    if auto_view:

        if open_default_editor(readme):

            success(
                "Opened README using the default editor."
            )

        else:

            warning(
                "Could not open the default editor."
            )


# ============================================================
# LICENSE GENERATION
# ============================================================

LICENSE_TEXTS = {

    "MIT": """MIT License

Copyright (c) {year} {author}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
""",

    "BSD-2-Clause": """BSD 2-Clause License

Copyright (c) {year}, {author}

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED.
""",

    "BSD-3-Clause": """BSD 3-Clause License

Copyright (c) {year}, {author}

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED.
""",

    "ISC": """ISC License

Copyright (c) {year} {author}

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES.
""",

    "Unlicense": """This is free and unencumbered software released into the public domain.

Anyone is free to copy, modify, publish, use, compile, sell, or distribute
this software, either in source code form or as a compiled binary, for any
purpose, commercial or non-commercial, and by any means.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
""",

}


def generate_license(
    identifier: str,
    license_name: Optional[str] = None
) -> None:

    project = locate_addon_project(
        identifier
    )

    metadata = load_metadata(
        project
    )

    section("License generator")

    if not license_name:

        print(
            "Available built-in licenses:"
        )

        for item in sorted(SUPPORTED_LICENSES):

            print(
                f"  - {item}"
            )

        license_name = ask(
            "License identifier",
            metadata.get("license", "MIT")
        )

    license_name = license_name.strip()

    if license_name not in SUPPORTED_LICENSES:

        raise ValueError(
            f"Unsupported license: {license_name}"
        )

    if license_name not in LICENSE_TEXTS:

        warning(
            "This license template is not bundled."
        )

        info(
            "Use the official license text from its publisher."
        )

        return

    destination = (
        project
        / "INFO"
        / "LICENSE.md"
    )

    if destination.exists():

        if not confirm(
            "LICENSE.md already exists. Overwrite it?"
        ):

            warning(
                "License generation cancelled."
            )

            return

    content = LICENSE_TEXTS[
        license_name
    ].format(
        year=datetime.datetime.now().year,
        author=metadata["author"],
    )

    write_text(
        destination,
        content
    )

    metadata["license"] = license_name

    write_text(
        project / "INFO" / "_appinfo_.json",
        json.dumps(
            metadata,
            indent=4
        )
    )

    success(
        f"Generated {license_name} license."
    )

    info(
        f"Saved to {destination}"
    )


# ============================================================
# PROJECT VIEWING
# ============================================================

def print_file(
    path: Path,
    title: str
) -> None:

    section(title)

    if not path.is_file():

        warning(
            f"File does not exist: {path}"
        )

        return

    try:

        content = read_text(path)

    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
    ) as exc:

        warning(
            f"Could not read file: {exc}"
        )

        return

    print(content)


def view_info(
    project: Path
) -> None:

    metadata = load_metadata(
        project
    )

    section("Add-on information")

    for key, value in metadata.items():

        if isinstance(value, (dict, list)):

            value = json.dumps(
                value,
                ensure_ascii=False
            )

        print(
            f"{key:20} : {value}"
        )


def view_readme(
    project: Path
) -> None:

    print_file(
        project / "INFO" / "README.md",
        "README"
    )


def view_license(
    project: Path
) -> None:

    print_file(
        project / "INFO" / "LICENSE.md",
        "LICENSE"
    )


def view_files(
    project: Path
) -> None:

    section("Add-on files")

    display_tree(project)


def view_requirements(
    project: Path
) -> None:

    print_file(
        project / "requirements.txt",
        "Required dependencies"
    )

    print_file(
        project / "optional.txt",
        "Optional dependencies"
    )


def view_init(
    project: Path
) -> None:

    print_file(
        project / "init.sh",
        "Initialization script"
    )


def view_launch(
    project: Path
) -> None:

    print_file(
        project / "app" / "__launch__.py",
        "Add-on launcher"
    )


def view_main(
    project: Path
) -> None:

    print_file(
        project / "app" / "main.py",
        "Main application"
    )


def view_overview(
    project: Path
) -> None:

    view_info(project)

    section("Project files")

    display_tree(project)

    section("Dependencies")

    for filename in (
        "requirements.txt",
        "optional.txt",
    ):

        path = project / filename

        if path.is_file():

            print()
            print(f"[{filename}]")
            print(read_text(path))


def view_addon(
    identifier: str,
    target: Optional[str] = None
) -> None:

    project = locate_addon_project(
        identifier
    )

    if not target:

        view_overview(project)

        return

    actions = {
        "info": view_info,
        "readme": view_readme,
        "license": view_license,
        "files": view_files,
        "requirements": view_requirements,
        "init": view_init,
        "launch": view_launch,
        "main": view_main,
    }

    action = actions.get(
        target.lower()
    )

    if action is None:

        raise ValueError(
            f"Unknown view target: {target}"
        )

    action(project)


# ============================================================
# PACKAGE VALIDATION
# ============================================================

def validate_project(
    project: Path
) -> list[str]:

    issues = []

    for directory in REQUIRED_DIRECTORIES:

        path = project / directory

        if not path.is_dir():

            issues.append(
                f"Missing required directory: {directory}"
            )

    for filename in REQUIRED_FILES:

        path = project / filename

        if not path.is_file():

            issues.append(
                f"Missing required file: {filename}"
            )

    if is_addon_project(project):

        try:

            metadata = load_metadata(
                project
            )

            if metadata.get("entry_point") != "app/main.py":

                issues.append(
                    "Unsupported entry point. Expected app/main.py."
                )

        except Exception as exc:

            issues.append(
                f"Invalid metadata: {exc}"
            )

    return issues


def validate_addon_project(
    project: Path
) -> dict[str, Any]:

    if not project.is_dir():

        raise NotADirectoryError(project)

    issues = validate_project(project)

    if issues:

        raise ValueError(
            "Add-on validation failed:\n"
            + "\n".join(
                f"- {issue}"
                for issue in issues
            )
        )

    metadata = load_metadata(
        project
    )

    return metadata


# ============================================================
# ZIP PACKAGE BUILDING
# ============================================================

def should_skip_build_file(
    path: Path
) -> bool:

    ignored = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".idea",
        ".vscode",
    }

    if any(
        part in ignored
        for part in path.parts
    ):

        return True

    if path.name.endswith((
        ".pyc",
        ".pyo",
        ".swp",
        ".swo",
        "~",
    )):

        return True

    return False


def collect_project_files(
    project: Path
) -> list[Path]:

    files = []

    for path in project.rglob("*"):

        if should_skip_build_file(path.relative_to(project)):

            continue

        if path.is_symlink():

            warning(
                f"Skipping symbolic link: {path}"
            )

            continue

        if path.is_file():

            files.append(path)

    return sorted(files)


def build_addon(
    project: Optional[Path] = None,
    output: Optional[Path] = None
) -> Path:

    if project is None:

        project = Path.cwd()

    project = project.resolve()

    metadata = validate_addon_project(
        project
    )

    identifier = metadata["id"]

    if output is None:

        output = (
            project.parent
            / f"{identifier}.zip"
        )

    output = output.expanduser().resolve()

    if output.exists():

        if not confirm(
            f"{output.name} exists. Overwrite?"
        ):

            raise FileExistsError(
                "Build cancelled."
            )

    files = collect_project_files(
        project
    )

    if not files:

        raise ValueError(
            "The add-on project contains no files."
        )

    temporary = output.with_name(
        output.name + ".tmp"
    )

    try:

        with zipfile.ZipFile(
            temporary,
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as archive:

            for path in files:

                relative = path.relative_to(
                    project
                )

                archive_name = (
                    f"{identifier}/{relative.as_posix()}"
                )

                archive.write(
                    path,
                    archive_name
                )

        temporary.replace(output)

    except Exception:

        if temporary.exists():

            temporary.unlink()

        raise

    success(
        f"Built add-on package: {output}"
    )

    info(
        f"Package size: {human_size(output.stat().st_size)}"
    )

    info(
        f"Files packaged: {len(files)}"
    )

    info(
        f"SHA-256: {calculate_sha256(output)}"
    )

    return output


# ============================================================
# ZIP ARCHIVE SAFETY
# ============================================================

def validate_zip_member(
    member: zipfile.ZipInfo,
    expected_root: Optional[str] = None
) -> str:

    name = member.filename

    if not name:

        raise ValueError(
            "Archive contains an empty filename."
        )

    if "\x00" in name:

        raise ValueError(
            "Archive contains a null byte in a filename."
        )

    normalized = name.replace("\\", "/")

    if normalized.startswith("/"):

        raise ValueError(
            f"Absolute archive path rejected: {name}"
        )

    parts = Path(normalized).parts

    if any(
        part in ("..", "")
        for part in parts
    ):

        raise ValueError(
            f"Unsafe archive path rejected: {name}"
        )

    if re.match(
        r"^[A-Za-z]:",
        normalized
    ):

        raise ValueError(
            f"Windows absolute path rejected: {name}"
        )

    mode = member.external_attr >> 16

    if stat.S_ISLNK(mode):

        raise ValueError(
            f"Symbolic link rejected: {name}"
        )

    if expected_root:

        if not parts or parts[0] != expected_root:

            raise ValueError(
                f"Unexpected archive root: {name}"
            )

    return "/".join(parts)


def inspect_zip(
    archive_path: Path
) -> dict[str, Any]:

    archive_path = archive_path.resolve()

    if not archive_path.is_file():

        raise FileNotFoundError(
            archive_path
        )

    if archive_path.stat().st_size > MAX_ARCHIVE_SIZE:

        raise ValueError(
            "Archive exceeds maximum compressed size."
        )

    with zipfile.ZipFile(
        archive_path,
        "r"
    ) as archive:

        members = archive.infolist()

        if len(members) > MAX_FILE_COUNT:

            raise ValueError(
                "Archive contains too many entries."
            )

        total_size = sum(
            member.file_size
            for member in members
        )

        if total_size > MAX_EXTRACTED_SIZE:

            raise ValueError(
                "Archive exceeds maximum extracted size."
            )

        roots = set()

        files = []

        for member in members:

            safe_name = validate_zip_member(
                member
            )

            parts = safe_name.split("/")

            roots.add(parts[0])

            files.append({
                "name": safe_name,
                "size": member.file_size,
                "compressed_size": member.compress_size,
                "directory": member.is_dir(),
            })

            if member.file_size > 0:

                ratio = (
                    member.file_size
                    / max(member.compress_size, 1)
                )

                if ratio > 1000:

                    raise ValueError(
                        f"Suspicious compression ratio: {safe_name}"
                    )

        if len(roots) != 1:

            raise ValueError(
                "Add-on archive must contain exactly one root directory."
            )

        root = next(iter(roots))

        metadata_name = (
            f"{root}/INFO/_appinfo_.json"
        )

        try:

            metadata_info = archive.getinfo(
                metadata_name
            )

        except KeyError:

            raise ValueError(
                "Missing INFO/_appinfo_.json in archive."
            )

        if metadata_info.file_size > MAX_METADATA_SIZE:

            raise ValueError(
                "Archive metadata is too large."
            )

        metadata = json.loads(
            archive.read(metadata_name).decode("utf-8")
        )

        if not isinstance(metadata, dict):

            raise ValueError(
                "Invalid add-on metadata."
            )

        identifier = normalize_identifier(
            metadata.get("id", "")
        )

        if identifier != root:

            raise ValueError(
                "Archive root does not match metadata ID."
            )

        names = {
            item["name"]
            for item in files
        }

        for required in REQUIRED_FILES:

            expected = f"{root}/{required}"

            if expected not in names:

                raise ValueError(
                    f"Missing required package file: {required}"
                )

        return {
            "archive": archive_path,
            "root": root,
            "metadata": metadata,
            "files": files,
            "total_size": total_size,
            "compressed_size": archive_path.stat().st_size,
            "file_count": len(files),
            "sha256": calculate_sha256(archive_path),
        }


# ============================================================
# PACKAGE INSPECTION
# ============================================================

def inspect_command(
    archive_path: Path
) -> None:

    details = inspect_zip(
        archive_path
    )

    metadata = details["metadata"]

    section("Add-on package inspection")

    print(
        f"Archive:       {details['archive']}"
    )

    print(
        f"Name:          {safe_display(metadata.get('name'))}"
    )

    print(
        f"ID:            {details['root']}"
    )

    print(
        f"Version:       {safe_display(metadata.get('version'))}"
    )

    print(
        f"Author:        {safe_display(metadata.get('author'))}"
    )

    print(
        f"Description:   {safe_display(metadata.get('description'))}"
    )

    print(
        f"License:       {safe_display(metadata.get('license'))}"
    )

    print(
        f"Files:         {details['file_count']}"
    )

    print(
        f"Extracted:     {human_size(details['total_size'])}"
    )

    print(
        f"Compressed:    {human_size(details['compressed_size'])}"
    )

    print(
        f"SHA-256:       {details['sha256']}"
    )

    section("Package contents")

    for item in details["files"]:

        marker = (
            "[DIR] "
            if item["directory"]
            else "[FILE]"
        )

        print(
            f"{marker:7} {item['name']} "
            f"({human_size(item['size'])})"
        )

    success(
        "Package validation completed."
    )


# ============================================================
# ZIP EXTRACTION
# ============================================================

def extract_validated_archive(
    archive_path: Path,
    destination: Path,
    expected_root: str
) -> Path:

    details = inspect_zip(
        archive_path
    )

    if details["root"] != expected_root:

        raise ValueError(
            "Archive identifier mismatch."
        )

    destination = destination.resolve()

    ensure_directory(destination)

    final_project = (
        destination
        / expected_root
    )

    if final_project.exists():

        raise FileExistsError(
            f"Installation already exists: {final_project}"
        )

    with tempfile.TemporaryDirectory(
        prefix="pyiman_addon_",
        dir=str(destination)
    ) as temporary_directory:

        temporary_root = Path(
            temporary_directory
        )

        extraction_root = (
            temporary_root
            / expected_root
        )

        ensure_directory(
            extraction_root
        )

        with zipfile.ZipFile(
            archive_path,
            "r"
        ) as archive:

            for member in archive.infolist():

                safe_name = validate_zip_member(
                    member,
                    expected_root
                )

                relative = Path(
                    safe_name
                )

                target = (
                    temporary_root
                    / relative
                ).resolve()

                if not target.is_relative_to(
                    temporary_root.resolve()
                ):

                    raise ValueError(
                        "Archive extraction path escaped destination."
                    )

                if member.is_dir():

                    ensure_directory(
                        target
                    )

                    continue

                ensure_directory(
                    target.parent
                )

                with archive.open(member, "r") as source:

                    with target.open("wb") as output:

                        shutil.copyfileobj(
                            source,
                            output
                        )

        issues = validate_project(
            extraction_root
        )

        if issues:

            raise ValueError(
                "Extracted add-on failed validation:\n"
                + "\n".join(issues)
            )

        extracted_metadata = load_metadata(
            extraction_root
        )

        if extracted_metadata["id"] != expected_root:

            raise ValueError(
                "Extracted metadata identifier mismatch."
            )

        shutil.move(
            str(extraction_root),
            str(final_project)
        )

    return final_project


# ============================================================
# ADD-ON INSTALLATION
# ============================================================

def install_dependencies(
    project: Path,
    optional: bool = False
) -> None:

    filename = (
        "optional.txt"
        if optional
        else "requirements.txt"
    )

    requirements = (
        project
        / filename
    )

    if not requirements.is_file():

        warning(
            f"No {filename} file found."
        )

        return

    content = read_text(
        requirements
    )

    dependencies = [
        line.strip()
        for line in content.splitlines()
        if line.strip()
        and not line.strip().startswith("#")
    ]

    if not dependencies:

        info(
            f"No dependencies listed in {filename}."
        )

        return

    section(
        f"Dependencies from {filename}"
    )

    for dependency in dependencies:

        print(
            f"  {dependency}"
        )

    if not confirm(
        "Install these dependencies?"
    ):

        warning(
            "Dependency installation skipped."
        )

        return

    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-r",
        str(requirements),
    ]

    result = subprocess.run(
        command,
        check=False
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"Dependency installation failed: {filename}"
        )

    success(
        f"Dependencies installed from {filename}."
    )


def install_addon(
    archive_path: Path,
    with_dependencies: bool = False,
    with_optional: bool = False
) -> Path:

    archive_path = archive_path.expanduser().resolve()

    details = inspect_zip(
        archive_path
    )

    metadata = details["metadata"]

    identifier = details["root"]

    destination = CONFIG.install_directory

    ensure_directory(destination)

    section("Install add-on")

    print(
        f"Name:    {metadata.get('name')}"
    )

    print(
        f"ID:      {identifier}"
    )

    print(
        f"Version: {metadata.get('version')}"
    )

    print(
        f"Author:  {metadata.get('author')}"
    )

    print(
        f"Source:  {archive_path}"
    )

    if not confirm(
        "Install this add-on?"
    ):

        warning(
            "Installation cancelled."
        )

        return destination / identifier

    project = extract_validated_archive(
        archive_path,
        destination,
        identifier
    )

    success(
        f"Installed {identifier}."
    )

    info(
        f"Installation directory: {project}"
    )

    if with_dependencies:

        install_dependencies(
            project,
            optional=False
        )

    if with_optional:

        install_dependencies(
            project,
            optional=True
        )

    return project


# ============================================================
# INSTALLED ADD-ON DISCOVERY
# ============================================================

def get_installed_addons() -> list[dict[str, Any]]:

    directory = CONFIG.install_directory

    if not directory.is_dir():

        return []

    installed = []

    for child in sorted(
        directory.iterdir(),
        key=lambda item: item.name.lower()
    ):

        if not child.is_dir():
            continue

        if not is_addon_project(child):
            continue

        try:

            metadata = load_metadata(
                child
            )

            installed.append({
                "directory": child,
                "metadata": metadata,
            })

        except Exception as exc:

            warning(
                f"Skipping invalid add-on {child.name}: {exc}"
            )

    return installed


def locate_installed_addon(
    identifier: str
) -> Path:

    identifier = normalize_identifier(
        identifier
    )

    directory = (
        CONFIG.install_directory
        / identifier
    ).resolve()

    base = CONFIG.install_directory.resolve()

    if not directory.is_relative_to(base):

        raise ValueError(
            "Invalid installation path."
        )

    if not is_addon_project(directory):

        raise FileNotFoundError(
            f"Installed add-on not found: {identifier}"
        )

    metadata = load_metadata(
        directory
    )

    if metadata["id"] != identifier:

        raise ValueError(
            "Installed add-on identifier mismatch."
        )

    return directory


# ============================================================
# INSTALLED ADD-ON LIST
# ============================================================

def list_addons() -> None:

    installed = get_installed_addons()

    section("Installed add-ons")

    if not installed:

        info(
            "No add-ons are currently installed."
        )

        print(
            f"Installation directory: {CONFIG.install_directory}"
        )

        return

    print(
        f"{'NAME':25} {'VERSION':12} {'ID':25} {'AUTHOR'}"
    )

    print(
        "-" * 85
    )

    for item in installed:

        metadata = item["metadata"]

        print(
            f"{metadata.get('name', '')[:24]:25} "
            f"{metadata.get('version', '')[:11]:12} "
            f"{metadata.get('id', '')[:24]:25} "
            f"{metadata.get('author', '')}"
        )

    print()

    print(
        f"Total installed: {len(installed)}"
    )


# ============================================================
# ADD-ON UNINSTALLATION
# ============================================================

def uninstall_addon(
    identifier: str,
    force: bool = False
) -> None:

    identifier = normalize_identifier(
        identifier
    )

    project = locate_installed_addon(
        identifier
    )

    metadata = load_metadata(
        project
    )

    section("Uninstall add-on")

    print(
        f"Name: {metadata['name']}"
    )

    print(
        f"ID:   {identifier}"
    )

    print(
        f"Path: {project}"
    )

    if not force:

        if not confirm(
            "Permanently remove this add-on?"
        ):

            warning(
                "Uninstallation cancelled."
            )

            return

    safe_remove(
        project
    )

    success(
        f"Uninstalled {identifier}."
    )


# ============================================================
# ADD-ON LAUNCHING
# ============================================================

def launch_addon(
    identifier: str,
    arguments: Optional[list[str]] = None
) -> int:

    project = locate_installed_addon(
        identifier
    )

    launcher = (
        project
        / "app"
        / "__launch__.py"
    )

    main = (
        project
        / "app"
        / "main.py"
    )

    if not launcher.is_file():

        raise FileNotFoundError(
            "Missing app/__launch__.py"
        )

    if not main.is_file():

        raise FileNotFoundError(
            "Missing app/main.py"
        )

    metadata = load_metadata(
        project
    )

    section(
        f"Launching {metadata['name']}"
    )

    print(
        f"Version: {metadata['version']}"
    )

    print(
        f"Directory: {project}"
    )

    command = [
        sys.executable,
        str(launcher),
    ]

    if arguments:

        command.extend(arguments)

    environment = os.environ.copy()

    environment["PYIMAN_ADDON_ID"] = metadata["id"]

    environment["PYIMAN_ADDON_NAME"] = metadata["name"]

    environment["PYIMAN_ADDON_VERSION"] = metadata["version"]

    environment["PYIMAN_ADDON_DIR"] = str(project)

    result = subprocess.run(
        command,
        cwd=project,
        env=environment,
        check=False
    )

    return result.returncode


# ============================================================
# ADD-ON DETAILS
# ============================================================

def show_addon_details(
    identifier: str
) -> None:

    project = locate_installed_addon(
        identifier
    )

    metadata = load_metadata(
        project
    )

    section("Installed add-on details")

    for key, value in metadata.items():

        print(
            f"{key:20}: {safe_display(value)}"
        )

    print()

    print(
        f"Directory: {project}"
    )

    print(
        f"Size: {human_size(directory_size(project))}"
    )


def directory_size(
    directory: Path
) -> int:

    total = 0

    for path in directory.rglob("*"):

        if path.is_file() and not path.is_symlink():

            try:

                total += path.stat().st_size

            except OSError:

                continue

    return total


# ============================================================
# PACKAGE CHECKSUM
# ============================================================

def verify_checksum(
    archive_path: Path,
    expected_hash: str
) -> bool:

    actual_hash = calculate_sha256(
        archive_path
    )

    return actual_hash.lower() == expected_hash.lower()


def create_checksum_file(
    archive_path: Path
) -> Path:

    digest = calculate_sha256(
        archive_path
    )

    checksum_path = archive_path.with_suffix(
        archive_path.suffix + ".sha256"
    )

    write_text(
        checksum_path,
        f"{digest}  {archive_path.name}\n"
    )

    success(
        f"Checksum created: {checksum_path}"
    )

    return checksum_path


# ============================================================
# REQUIREMENTS INSPECTION
# ============================================================

def parse_requirements(
    path: Path
) -> list[str]:

    if not path.is_file():
        return []

    requirements = []

    for line in read_text(path).splitlines():

        line = line.strip()

        if not line:
            continue

        if line.startswith("#"):
            continue

        requirements.append(line)

    return requirements


def inspect_dependencies(
    project: Path
) -> None:

    section("Dependency information")

    for filename in (
        "requirements.txt",
        "optional.txt",
    ):

        path = project / filename

        print()
        print(filename)

        requirements = parse_requirements(
            path
        )

        if not requirements:

            print(
                "  No dependencies listed."
            )

            continue

        for requirement in requirements:

            print(
                f"  - {requirement}"
            )


# ============================================================
# PACKAGE CONTENT CHECKS
# ============================================================

def check_project_files(
    project: Path
) -> None:

    section("Project validation")

    issues = validate_project(
        project
    )

    if issues:

        for issue in issues:

            error(issue)

        raise ValueError(
            "Project validation failed."
        )

    success(
        "Required package files are present."
    )

    for optional in OPTIONAL_FILES:

        if not (project / optional).exists():

            warning(
                f"Optional file not found: {optional}"
            )


# ============================================================
# PROJECT SUMMARY
# ============================================================

def project_summary(
    project: Path
) -> None:

    metadata = load_metadata(
        project
    )

    section("Add-on summary")

    print(
        f"Name:        {metadata['name']}"
    )

    print(
        f"Identifier:  {metadata['id']}"
    )

    print(
        f"Version:     {metadata['version']}"
    )

    print(
        f"Author:      {metadata['author']}"
    )

    print(
        f"Description: {metadata['description']}"
    )

    print(
        f"License:     {metadata.get('license', 'Unknown')}"
    )

    print(
        f"Directory:   {project}"
    )

    print(
        f"Size:        {human_size(directory_size(project))}"
    )


# ============================================================
# PACKAGE MANIFEST
# ============================================================

def generate_manifest(
    project: Path
) -> Path:

    metadata = load_metadata(
        project
    )

    entries = []

    for path in collect_project_files(project):

        relative = path.relative_to(
            project
        )

        entries.append({
            "path": relative.as_posix(),
            "size": path.stat().st_size,
            "sha256": calculate_sha256(path),
        })

    manifest = {
        "format_version": ADDON_FORMAT_VERSION,
        "generated": get_timestamp(),
        "addon": metadata,
        "files": entries,
    }

    destination = (
        project
        / "INFO"
        / "_manifest_.json"
    )

    write_text(
        destination,
        json.dumps(
            manifest,
            indent=4
        )
    )

    return destination


# ============================================================
# MANIFEST VERIFICATION
# ============================================================

def verify_manifest(
    project: Path
) -> bool:

    manifest_path = (
        project
        / "INFO"
        / "_manifest_.json"
    )

    if not manifest_path.is_file():

        warning(
            "No package manifest found."
        )

        return False

    manifest = json.loads(
        read_text(manifest_path)
    )

    valid = True

    for entry in manifest.get("files", []):

        relative = Path(
            entry["path"]
        )

        if relative.is_absolute() or ".." in relative.parts:

            warning(
                f"Unsafe manifest entry: {relative}"
            )

            valid = False

            continue

        path = (
            project
            / relative
        ).resolve()

        if not path.is_relative_to(project.resolve()):

            valid = False

            continue

        if not path.is_file():

            warning(
                f"Missing file: {relative}"
            )

            valid = False

            continue

        actual = calculate_sha256(
            path
        )

        if actual != entry["sha256"]:

            warning(
                f"Checksum mismatch: {relative}"
            )

            valid = False

    return valid


# ============================================================
# HELP TEXT
# ============================================================

def print_general_help() -> None:

    print_banner()

    print(
        """
Usage:

  addons.py init
      Initialize a new add-on project.

  addons.py build
      Build the current project into a ZIP package.

  addons.py build --output package.zip
      Choose the output package filename.

  addons.py install package.zip
      Install an add-on package.

  addons.py install package.zip --with-deps
      Install and request required dependencies.

  addons.py install package.zip --with-optional
      Install and request optional dependencies.

  addons.py uninstall addon-name
      Uninstall an installed add-on.

  addons.py uninstall addon-name --force
      Uninstall without confirmation.

  addons.py launch addon-name
      Launch an installed add-on.

  addons.py list
      List installed add-ons.

  addons.py inspect package.zip
      Inspect and validate a ZIP package.

  addons.py addon-name genreadme
      Generate the add-on README.

  addons.py addon-name genreadme --autovi
      Generate README and open the default editor.

  addons.py addon-name license
      Generate a license file.

  addons.py addon-name view
      Display a complete add-on overview.

  addons.py addon-name view info
      Display application metadata.

  addons.py addon-name view readme
      Display README.

  addons.py addon-name view license
      Display LICENSE.

  addons.py addon-name view files
      Display the project file tree.

  addons.py addon-name view requirements
      Display dependency lists.

  addons.py addon-name view init
      Display init.sh.

  addons.py addon-name view launch
      Display __launch__.py.

  addons.py addon-name view main
      Display main.py.

  addons.py details addon-name
      Display installed add-on information.

  addons.py config
      Display configuration.

  addons.py version
      Display version information.
"""
    )


# ============================================================
# ARGUMENT PARSING
# ============================================================

def build_argument_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="addons.py",
        description=PROGRAM_NAME,
        add_help=True,
    )

    parser.add_argument(
        "--version",
        action="store_true",
        help="Display version information."
    )

    subparsers = parser.add_subparsers(
        dest="command"
    )

    init_parser = subparsers.add_parser(
        "init",
        help="Initialize a new add-on."
    )

    init_parser.add_argument(
        "name",
        nargs="?",
        help="Optional add-on identifier."
    )

    build_parser = subparsers.add_parser(
        "build",
        help="Build an add-on ZIP package."
    )

    build_parser.add_argument(
        "--output",
        type=Path,
        help="Output ZIP filename."
    )

    install_parser = subparsers.add_parser(
        "install",
        help="Install an add-on ZIP package."
    )

    install_parser.add_argument(
        "archive",
        type=Path
    )

    install_parser.add_argument(
        "--with-deps",
        action="store_true"
    )

    install_parser.add_argument(
        "--with-optional",
        action="store_true"
    )

    uninstall_parser = subparsers.add_parser(
        "uninstall",
        help="Uninstall an add-on."
    )

    uninstall_parser.add_argument(
        "name"
    )

    uninstall_parser.add_argument(
        "--force",
        action="store_true"
    )

    launch_parser = subparsers.add_parser(
        "launch",
        help="Launch an installed add-on."
    )

    launch_parser.add_argument(
        "name"
    )

    list_parser = subparsers.add_parser(
        "list",
        help="List installed add-ons."
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect a ZIP package."
    )

    inspect_parser.add_argument(
        "archive",
        type=Path
    )

    details_parser = subparsers.add_parser(
        "details",
        help="Display installed add-on details."
    )

    details_parser.add_argument(
        "name"
    )

    subparsers.add_parser(
        "config",
        help="Display configuration."
    )

    subparsers.add_parser(
        "version",
        help="Display version."
    )

    return parser


# ============================================================
# CONFIGURATION DISPLAY
# ============================================================

def show_configuration() -> None:

    section("Add-on manager configuration")

    print(
        f"Install directory: {CONFIG.install_directory}"
    )

    print(
        f"Cache directory:   {CONFIG.cache_directory}"
    )

    print(
        f"Configuration:     {CONFIG_FILE}"
    )

    print(
        f"Python executable: {sys.executable}"
    )

    print(
        f"Python version:    {platform.python_version()}"
    )


# ============================================================
# VERSION DISPLAY
# ============================================================

def show_version() -> None:

    print(
        f"{PROGRAM_NAME} {PROGRAM_VERSION}"
    )

    print(
        f"Add-on format: {ADDON_FORMAT_VERSION}"
    )

    print(
        f"Add-on API: {ADDON_API_VERSION}"
    )

    print(
        f"Python: {platform.python_version()}"
    )


# ============================================================
# LEGACY-STYLE ADD-ON COMMAND HANDLER
# ============================================================

def handle_addon_command(
    arguments: list[str]
) -> int:

    if not arguments:

        print_general_help()

        return 0

    identifier = arguments[0]

    if len(arguments) < 2:

        try:

            project = locate_addon_project(
                identifier
            )

            view_overview(project)

            return 0

        except FileNotFoundError:

            print_general_help()

            return 1

    action = arguments[1].lower()

    remaining = arguments[2:]

    if action == "genreadme":

        auto_view = (
            "--autovi" in remaining
        )

        generate_readme(
            identifier,
            auto_view=auto_view
        )

        return 0

    if action == "license":

        license_name = None

        if remaining:

            license_name = remaining[0]

        generate_license(
            identifier,
            license_name
        )

        return 0

    if action == "view":

        target = (
            remaining[0]
            if remaining
            else None
        )

        view_addon(
            identifier,
            target
        )

        return 0

    raise ValueError(
        f"Unknown add-on action: {action}"
    )


# ============================================================
# MAIN COMMAND HANDLER
# ============================================================

def run_command(
    arguments: list[str]
) -> int:

    if not arguments:

        print_general_help()

        return 0

    if arguments[0] == "--version":

        show_version()

        return 0

    if arguments[0] in (
        "init",
        "build",
        "install",
        "uninstall",
        "launch",
        "list",
        "inspect",
        "details",
        "config",
        "version",
    ):

        parser = build_argument_parser()

        args = parser.parse_args(
            arguments
        )

        if args.command == "init":

            initialize_addon(
                args.name
            )

            return 0

        if args.command == "build":

            build_addon(
                output=args.output
            )

            return 0

        if args.command == "install":

            install_addon(
                args.archive,
                with_dependencies=args.with_deps,
                with_optional=args.with_optional,
            )

            return 0

        if args.command == "uninstall":

            uninstall_addon(
                args.name,
                force=args.force
            )

            return 0

        if args.command == "launch":

            return launch_addon(
                args.name
            )

        if args.command == "list":

            list_addons()

            return 0

        if args.command == "inspect":

            inspect_command(
                args.archive
            )

            return 0

        if args.command == "details":

            show_addon_details(
                args.name
            )

            return 0

        if args.command == "config":

            show_configuration()

            return 0

        if args.command == "version":

            show_version()

            return 0

    return handle_addon_command(
        arguments
    )


# ============================================================
# ERROR HANDLING
# ============================================================

def main() -> int:

    try:

        check_python_version()

        return run_command(
            sys.argv[1:]
        )

    except KeyboardInterrupt:

        print()

        warning(
            "Operation interrupted."
        )

        return 130

    except FileNotFoundError as exc:

        error(
            str(exc)
        )

        return 2

    except FileExistsError as exc:

        error(
            str(exc)
        )

        return 3

    except PermissionError as exc:

        error(
            f"Permission denied: {exc}"
        )

        return 4

    except zipfile.BadZipFile:

        error(
            "The supplied file is not a valid ZIP archive."
        )

        return 5

    except json.JSONDecodeError as exc:

        error(
            f"Invalid JSON: {exc}"
        )

        return 6

    except (
        ValueError,
        RuntimeError,
    ) as exc:

        error(
            str(exc)
        )

        return 7

    except OSError as exc:

        error(
            f"Operating system error: {exc}"
        )

        return 8

    except Exception as exc:

        error(
            f"Unexpected error: {type(exc).__name__}: {exc}"
        )

        return 1


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    raise SystemExit(
        main()
    )
