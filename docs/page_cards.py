"""Render a grid of sphinx-design cards from their destination pages' metadata."""

import json

from docutils import nodes
from docutils.parsers.rst import directives
from myst_parser.config.main import read_topmatter
from sphinx.application import Sphinx
from sphinx.util import docname_join
from sphinx.util.docutils import SphinxDirective


class PageCards(SphinxDirective):
    has_content = True
    option_spec = {"toctree": directives.flag}

    def run(self) -> list[nodes.Node]:
        self.assert_has_content()
        entries = [line.strip() for line in self.content if line.strip()]
        cards = []
        for entry in entries:
            target = docname_join(self.env.docname, entry)
            source = self.env.doc2path(target)
            self.env.note_dependency(source)
            if not source.is_file():
                raise self.error(f"Card destination does not exist: {target}")
            with source.open(encoding="utf-8") as stream:
                if source.suffix == ".ipynb":
                    metadata = json.load(stream)["metadata"]
                else:
                    metadata = read_topmatter(stream) or {}
            card = metadata.get("card")
            if not isinstance(card, dict):
                raise self.error(f"{target} requires card metadata")
            card.setdefault("description", "")
            for key in ("title", "image", "alt", "subtitle", "description"):
                if not isinstance(card.get(key), str):
                    raise self.error(f"{target} requires a string in card.{key}")
            cards.append(
                f""":::{{grid-item-card}}
:class-card: nomad-start-card
:shadow: none

{{doc}}`{card["title"]} </{target}>`
^^^
```{{only}} not latex
![{card["alt"]}]({card["image"]})
```
+++
**{card["subtitle"]}**

{card["description"]}
:::"""
            )

        grid = """::::{grid} 1 1 2 2
:gutter: 3
:class-container: nomad-start-grid
:class-row: sd-align-major-center"""
        markup = "\n\n".join([grid, *cards, "::::"])
        if "toctree" in self.options:
            markup += "\n\n```{toctree}\n:hidden:\n:maxdepth: 1\n\n"
            markup += "\n".join(entries) + "\n```"
        return self.parse_text_to_nodes(markup)


def setup(app: Sphinx) -> dict[str, bool]:
    app.add_directive("page-cards", PageCards)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
