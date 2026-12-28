"""Build the API docs with a benchmark shortcut in Doxygen's navigation."""

from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET


def main():
    # Keep the installed Doxygen version's full API layout and navigation.
    with tempfile.TemporaryDirectory() as directory:
        layout = Path(directory) / "layout.xml"
        subprocess.run(["doxygen", "-l", layout], check=True)
        tree = ET.parse(layout)
        nav = tree.find("navindex")
        pages = nav.find("tab[@type='pages']")
        link = ET.Element("tab", type="user", visible="yes",
                          title="Performance benchmarks",
                          url="https://akreon.ai/akreon-linalg/benchmarks/")
        nav.insert(list(nav).index(pages) + 1, link)
        tree.write(layout, encoding="utf-8")
        config = Path("Doxyfile").read_text() + f'\nLAYOUT_FILE = "{layout}"\n'
        subprocess.run(["doxygen", "-"], input=config, text=True, check=True)


if __name__ == "__main__":
    main()
