set shell := ["bash", "-cu"]

default:
    @just --list

lint:
    uv run --group lint prek run --all-files

check-uv-locks:
    #!/usr/bin/env bash
    set -euo pipefail
    while IFS= read -r -d '' lockfile; do
        echo "Checking ${lockfile}"
        uv lock --project "$(dirname "${lockfile}")" --check
    done < <(git ls-files -z -- ':(glob)**/uv.lock')

test *FLAGS:
    uv run --extra otel --group test pytest --quiet --durations=0 {{ FLAGS }}

test-compat:
    uv run --with huggingface-hub==0.34.0 --extra otel --group test \
        pytest --quiet test/test_truststore.py -k legacy_huggingface_session

build-image:
    #!/usr/bin/env bash
    build_args=()
    if [[ -n "${NOMAD_CA_CERT_PATH:-}" ]]; then
        build_args+=(--secret "id=nomad_build_ca,src=${NOMAD_CA_CERT_PATH}")
    fi
    docker buildx build "${build_args[@]}" \
        --tag nomad-demo:latest \
        --file ./container/demo/Dockerfile \
        .

act workflow="" image="catthehacker/ubuntu:act-latest":
    set -- pull_request \
        --concurrent-jobs 1 \
        --platform "ubuntu-latest={{image}}"; \
    if [ "$(uname -o)" = "Darwin" ]; then \
        set -- "$@" --container-architecture linux/amd64; \
    fi; \
    if [ -n "{{workflow}}" ]; then \
        path=".github/workflows/{{workflow}}.yml"; \
        if [ ! -f "${path}" ]; then \
            echo "Workflow not found: ${path}" >&2; \
            exit 1; \
        fi; \
        set -- "$@" --workflows "${path}"; \
    fi; \
    command act "$@"

[arg("live", long="live", value="true")]
[arg("versioned", long="versioned", value="true")]
[arg("format", long="format")]
[positional-arguments]
docs live="false" versioned="false" format="html":
    #!/usr/bin/env bash
    set -eu
    case "$3/$1/$2" in
        html/false/false) target=html ;;
        html/true/false) target=livehtml ;;
        html/false/true) target=versioned ;;
        html/true/true) target=liveversioned ;;
        pdf/false/false) target=latexpdf ;;
        pdf/*) echo "--live and --versioned require HTML output" >&2; exit 2 ;;
        *) echo "Expected --format html or --format pdf" >&2; exit 2 ;;
    esac
    if [[ "$target" == html || "$target" == livehtml ]]; then
        uv sync --directory ./container/demo
    fi
    exec make -C docs "$target"
