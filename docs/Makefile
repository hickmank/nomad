SPHINXBUILD ?= sphinx-build
SPHINXOPTS  ?= -W --keep-going
SOURCEDIR   = .
BUILDDIR    = _build
DOCS_PORT   ?= 8080

.PHONY: html versioned latexpdf check clean livehtml liveversioned

html:
	uv run --no-dev --group docs $(SPHINXBUILD) $(SPHINXOPTS) -b html $(SOURCEDIR) $(BUILDDIR)/html

versioned:
	uv run --no-dev --group docs sphinx-polyversion poly.py $(BUILDDIR)/versioned --sequential -v

latexpdf:
	uv run --no-dev --group docs $(SPHINXBUILD) $(SPHINXOPTS) -b latex $(SOURCEDIR) $(BUILDDIR)/latex
	cd $(BUILDDIR)/latex && tectonic -X compile --keep-logs nomad-scifm.tex

clean:
	rm -rf $(BUILDDIR)

livehtml:
	uv run --no-dev --group docs sphinx-autobuild --port $(DOCS_PORT) $(SOURCEDIR) $(BUILDDIR)/html

liveversioned:
	uv run --no-dev --group docs sphinx-polyversion poly.py $(BUILDDIR)/live-versioned --sequential -v --override LIVE_PORT=$(DOCS_PORT)
