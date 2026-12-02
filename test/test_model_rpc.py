from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from fastmcp import FastMCP
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, Field, ValidationError

from nomad.config import ToolManagerConfig
from nomad.jsonrpc import METHOD_NOT_FOUND
from nomad.model_env import ModelEnvironment
from nomad.model_rpc import (
    ModelProcess,
    ModelRPCError,
    RemoteModel,
    inspect_remote_model,
)
from nomad.model_worker import ModelWorker
from nomad.model_worker import main as model_worker_main
from nomad.torch_tool_manager import TorchModelToolManager


@dataclass(frozen=True)
class ExistingEnvironment:
    python: Path
    checksum: str = "existing"

    def ensure(self) -> Path:
        return self.python


def test_model_process_json_rpc_round_trip(monkeypatch, tmp_path: Path):
    module = tmp_path / "isolated_fixture.py"
    module.write_text(
        """
import os
import torch
from pydantic import BaseModel
from nomad.fm_base_tool import TorchModuleTool

class Input(BaseModel):
    value: int

class Output(BaseModel):
    value: int

class Tool(TorchModuleTool):
    name: str | None = "isolated"
    description: str = "isolated fixture"
    args_schema: type[Input] = Input
    output_schema: type[Output] = Output
    batch_size: int = 2

    @classmethod
    def from_pretrained(cls, source):
        print("model stdout is not protocol output")
        os.write(1, b"native model stdout is not protocol output\\n")
        return cls(fm=torch.nn.Identity())

    def preprocess(self, inputs):
        return inputs

    def _forward(self, inputs):
        return inputs

    def postprocess(self, inputs):
        for item in inputs:
            yield Output(value=item.value + 1)
""",
        encoding="utf-8",
    )
    current_pythonpath = str(tmp_path)
    if inherited := os.environ.get("PYTHONPATH"):
        current_pythonpath += os.pathsep + inherited
    monkeypatch.setenv("PYTHONPATH", current_pythonpath)
    environment = ExistingEnvironment(Path(sys.executable))

    remote = inspect_remote_model(
        environment=environment,  # type: ignore[arg-type]
        model_class="isolated_fixture.Tool",
        source="weights",
        tool_name=None,
        batch_size=None,
    )

    assert remote.name == "isolated"
    assert remote.args_schema["properties"]["value"]["type"] == "integer"
    with ModelProcess(environment) as process:  # type: ignore[arg-type]
        process.load(remote, "cpu")
        assert process.run_batch(remote, "cpu", [{"value": 2}], batch_size=1) == [
            {"value": 3}
        ]


def test_model_worker_validates_outputs_against_declared_schema():
    class Input(BaseModel):
        value: int

    class Output(BaseModel):
        value: int

    class InvalidOutputTool:
        args_schema = Input
        output_schema = Output
        device = torch.device("cpu")

        @staticmethod
        def batch_as_completed(inputs, max_concurency=None):
            return [{"unexpected": item.value} for item in inputs]

    model = {"model_class": "fixture.Tool", "source": "weights", "device": "cpu"}
    worker = ModelWorker()
    # Pretend the tool was loaded from ``model`` so run_batch does not reload it.
    worker.tool = InvalidOutputTool()
    worker._loaded_key = ("fixture.Tool", "weights", None)

    with pytest.raises(ValidationError, match="value"):
        worker.run_batch({"model": model, "inputs": [{"value": 2}], "batch_size": 1})


class AliasedInput(BaseModel):
    value: int = Field(alias="inValue")


class AliasedOutput(BaseModel):
    result: int = Field(alias="outValue")


def test_model_worker_dumps_outputs_by_alias():
    class AliasedTool:
        args_schema = AliasedInput
        output_schema = AliasedOutput
        device = torch.device("cpu")

        @staticmethod
        def batch_as_completed(inputs, max_concurency=None):
            return [AliasedOutput(outValue=item.value + 1) for item in inputs]

    model = {"model_class": "fixture.Tool", "source": "weights", "device": "cpu"}
    worker = ModelWorker()
    # Pretend the tool was loaded from ``model`` so run_batch does not reload it.
    worker.tool = AliasedTool()
    worker._loaded_key = ("fixture.Tool", "weights", None)

    # The output keys must match the advertised schema, which uses aliases.
    assert "outValue" in AliasedOutput.model_json_schema()["properties"]
    assert worker.run_batch(
        {"model": model, "inputs": [{"inValue": 2}], "batch_size": 1}
    ) == [{"outValue": 3}]


def test_model_worker_run_batch_reloads_after_unload_and_offload(
    monkeypatch, tmp_path: Path
):
    module = tmp_path / "reload_fixture.py"
    module.write_text(
        """
from typing import ClassVar
import torch
from pydantic import BaseModel
from nomad.fm_base_tool import TorchModuleTool

class Input(BaseModel):
    value: int

class Output(BaseModel):
    value: int

class Tool(TorchModuleTool):
    description: str = "reload fixture"
    args_schema: type[Input] = Input
    output_schema: type[Output] = Output
    loads: ClassVar[int] = 0

    @classmethod
    def from_pretrained(cls, source):
        cls.loads += 1
        return cls(fm=torch.nn.Identity(), device=torch.device("cpu"))

    def preprocess(self, inputs):
        return inputs

    def _forward(self, inputs):
        return inputs

    def postprocess(self, inputs):
        for item in inputs:
            yield Output(value=item.value + 1)
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    from reload_fixture import Tool  # type: ignore[import-not-found]

    # "meta" stands in for an accelerator so the offload/restore move is visible
    # on CPU-only hosts.
    model = {
        "model_class": "reload_fixture.Tool",
        "source": "weights",
        "tool_name": "reload",
        "batch_size": 1,
        "device": "meta",
    }
    request = {"model": model, "inputs": [{"value": 1}], "batch_size": 1}
    worker = ModelWorker()

    # run_batch with nothing loaded loads the model itself.
    assert worker.run_batch(request) == [{"value": 2}]
    assert Tool.loads == 1

    # After offload the same model is moved back, not reloaded.
    worker.offload()
    assert worker.tool.device == torch.device("cpu")
    assert worker.run_batch(request) == [{"value": 2}]
    assert worker.tool.device == torch.device("meta")
    assert Tool.loads == 1

    # After unload the model is reloaded on demand.
    worker._discard_tool()
    assert worker.tool is None
    assert worker.run_batch(request) == [{"value": 2}]
    assert Tool.loads == 2

    # A different model replaces the loaded one.
    other = {**request, "model": {**model, "source": "other-weights"}}
    assert worker.run_batch(other) == [{"value": 2}]
    assert Tool.loads == 3


def test_model_worker_main_speaks_json_rpc_until_shutdown():
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "missing", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "offload", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "shutdown", "params": {}},
        {"jsonrpc": "2.0", "id": 4, "method": "shutdown", "params": {}},
    ]
    stdin = io.StringIO("".join(json.dumps(request) + "\n" for request in requests))
    stdout = io.StringIO()

    assert model_worker_main(stdin, stdout) == 0

    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [response["id"] for response in responses] == [1, 2, 3]
    assert responses[0]["error"]["code"] == METHOD_NOT_FOUND
    # Offloading an empty worker is a no-op rather than an error.
    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": None}
    assert responses[2] == {"jsonrpc": "2.0", "id": 3, "result": None}


@pytest.mark.asyncio
async def test_slot_reuses_worker_for_same_environment_and_replaces_for_new_one(
    monkeypatch,
):
    created = []

    class FakeProcess:
        def __init__(self, environment, *, timeout_seconds):
            self.environment = environment
            self.timeout_seconds = timeout_seconds
            self.alive = True
            self.closed = False
            self.pid = len(created) + 1
            self.requests = []
            created.append(self)

        def load(self, remote, device):
            self.remote = remote
            return {}

        def run_batch(self, remote, device, inputs, *, batch_size):
            return [{"value": item["value"] + 1} for item in inputs]

        def request(self, method, params=None):
            self.requests.append(method)
            return None

        def close(self):
            self.closed = True
            self.alive = False

    monkeypatch.setattr("nomad.torch_tool_manager.ModelProcess", FakeProcess)
    first_env = ModelEnvironment(("same",))
    second_env = ModelEnvironment(("different",))

    def remote(name: str, environment: ModelEnvironment) -> RemoteModel:
        schema = {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
        }
        return RemoteModel(
            environment=environment,
            model_class="fixture.Tool",
            source=name,
            name=name,
            description=name,
            batch_size=1,
            args_schema=schema,
            output_schema=schema,
        )

    manager = TorchModelToolManager(
        ToolManagerConfig(
            idle_seconds=None,
            disk_idle_seconds=30,
            gc_idle_seconds=30,
            venv_idle_seconds=30,
            rpc_timeout_seconds=12,
        ),
        device_provider=lambda: [torch.device("cpu")],
    )
    manager.register_remote_tool(remote("first", first_env))
    manager.register_remote_tool(remote("second", first_env))
    manager.register_remote_tool(remote("third", second_env))

    fast_tools = manager.add_to_fastmcp(FastMCP())
    assert await fast_tools["first"].fn(value=1) == {"value": 2}
    first_process = created[0]
    assert first_process.timeout_seconds == 12
    assert await manager.call_tool("second", {"value": 2}) == {"value": 3}
    assert created == [first_process]
    assert not first_process.closed

    assert await manager.call_tool("third", {"value": 3}) == {"value": 4}
    assert first_process.closed
    assert len(created) == 2

    dead_process = created[-1]
    dead_process.alive = False
    assert await manager.call_tool("third", {"value": 4}) == {"value": 5}
    assert dead_process.closed
    assert len(created) == 3

    slot = manager._device_slots[0]
    await manager._clear_cache_if_server_idle(now=manager._last_server_activity + 31)
    assert "clear_cache" in created[-1].requests

    await manager._offload_slot(0, expected_tool_name="third")
    state = manager._tools["third"]
    await manager._evict_disk_idle_tools(now=state.last_used + 31)
    assert "unload" in created[-1].requests
    assert slot.worker_tool is None
    assert slot.worker is created[-1]

    await manager._evict_idle_workers(now=slot.last_used + 31)
    assert created[-1].closed
    assert slot.worker is None
    await manager.aclose()


def _validation_remote(name: str, args_schema: dict) -> RemoteModel:
    return RemoteModel(
        environment=ModelEnvironment(("validation",)),
        model_class="fixture.Tool",
        source=name,
        name=name,
        description=name,
        batch_size=1,
        args_schema=args_schema,
        output_schema={"type": "object"},
    )


@pytest.mark.asyncio
async def test_remote_tool_input_is_validated_before_queueing(monkeypatch):
    batches = []

    class FakeProcess:
        def __init__(self, environment, *, timeout_seconds):
            self.alive = True
            self.pid = 1

        def load(self, remote, device):
            return {}

        def run_batch(self, remote, device, inputs, *, batch_size):
            batches.append(list(inputs))
            return [{} for _ in inputs]

        def request(self, method, params=None):
            return None

        def close(self):
            self.alive = False

    monkeypatch.setattr("nomad.torch_tool_manager.ModelProcess", FakeProcess)
    manager = TorchModelToolManager(device_provider=lambda: [torch.device("cpu")])
    manager.register_remote_tool(
        _validation_remote(
            "required",
            {
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "required": ["value"],
            },
        )
    )
    manager.register_remote_tool(
        _validation_remote(
            "optional",
            {"type": "object", "properties": {"value": {"type": "integer"}}},
        )
    )

    try:
        with pytest.raises(ValueError, match=r"\$\.value.*not of type 'integer'"):
            await manager.call_tool("required", {"value": "one"})
        with pytest.raises(ValueError, match="'value' is a required property"):
            await manager.call_tool("required")
        # Rejected requests never reach the worker, so they cannot fail a batch.
        assert batches == []

        # An empty payload is valid when the schema requires nothing.
        assert await manager.call_tool("optional") == {}
        assert batches == [[{}]]
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_remote_tool_serializes_model_input_by_alias(monkeypatch):
    batches = []

    class FakeProcess:
        def __init__(self, environment, *, timeout_seconds):
            self.alive = True
            self.pid = 1

        def load(self, remote, device):
            return {}

        def run_batch(self, remote, device, inputs, *, batch_size):
            batches.append(list(inputs))
            return [{"outValue": item["inValue"] + 1} for item in inputs]

        def request(self, method, params=None):
            return None

        def close(self):
            self.alive = False

    monkeypatch.setattr("nomad.torch_tool_manager.ModelProcess", FakeProcess)
    manager = TorchModelToolManager(device_provider=lambda: [torch.device("cpu")])
    manager.register_remote_tool(
        _validation_remote("aliased", AliasedInput.model_json_schema())
    )

    try:
        # A model instance is sent under its aliases, which is what both the
        # advertised schema and the worker's model_validate expect.
        result = await manager.call_tool("aliased", AliasedInput(inValue=2))
        assert result == {"outValue": 3}
        assert batches == [[{"inValue": 2}]]
    finally:
        await manager.aclose()


def test_register_remote_tool_rejects_invalid_schema():
    manager = TorchModelToolManager(device_provider=lambda: [torch.device("cpu")])

    with pytest.raises(SchemaError):
        manager.register_remote_tool(
            _validation_remote("broken", {"type": "not-a-type"})
        )
    assert "broken" not in manager._tools


def test_device_memory_includes_host_and_model_worker(monkeypatch):
    manager = TorchModelToolManager(
        device_provider=lambda: [torch.device("cpu")],
    )
    device = torch.device("cuda:0")
    manager._device_slots[0].device = device

    class MemoryProcess:
        alive = True
        pid = 123
        request_count = 0

        def request(self, method, params=None):
            self.request_count += 1
            assert method == "device_memory"
            assert params == {"device": "cuda:0"}
            return {"allocated": 7, "reserved": 13}

    manager._device_slots[0].worker = MemoryProcess()  # type: ignore[assignment]
    monkeypatch.setattr(
        manager,
        "_host_device_memory_value",
        lambda requested_device, kind: {"allocated": 5, "reserved": 11}[kind],
    )

    assert manager._device_memory_value(device, "allocated") == 12
    assert manager._device_memory_value(device, "reserved") == 24
    assert manager._device_slots[0].worker.request_count == 1  # type: ignore[union-attr]


def test_concurrent_device_memory_metrics_share_worker_snapshot(monkeypatch):
    monkeypatch.setattr(
        "nomad.torch_tool_manager._DEVICE_MEMORY_SNAPSHOT_SECONDS", 0.01
    )
    manager = TorchModelToolManager(
        device_provider=lambda: [torch.device("cpu")],
    )
    device = torch.device("cuda:0")
    manager._device_slots[0].device = device
    request_entered = threading.Event()
    release_request = threading.Event()
    request_count = 0
    request_count_lock = threading.Lock()

    class MemoryProcess:
        alive = True
        pid = 123

        def request(self, method, params=None):
            nonlocal request_count
            with request_count_lock:
                request_count += 1
            request_entered.set()
            assert release_request.wait(timeout=2)
            return {"allocated": 7, "reserved": 13}

    manager._device_slots[0].worker = MemoryProcess()  # type: ignore[assignment]
    monkeypatch.setattr(manager, "_host_device_memory_value", lambda *args: 0)
    started = threading.Barrier(3)

    def read(kind: str) -> int | None:
        started.wait()
        return manager._device_memory_value(device, kind)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(read, kind) for kind in ("allocated", "reserved")]
        started.wait()
        assert request_entered.wait(timeout=2)
        time.sleep(0.05)
        assert request_count == 1
        release_request.set()
        assert [future.result(timeout=2) for future in futures] == [7, 13]
        assert request_count == 1


def test_close_terminates_worker_blocked_in_rpc(monkeypatch, tmp_path: Path):
    module = tmp_path / "blocking_fixture.py"
    module.write_text(
        """
import time
import torch
from pydantic import BaseModel
from nomad.fm_base_tool import TorchModuleTool

class Input(BaseModel):
    value: int

class Output(BaseModel):
    value: int

class Tool(TorchModuleTool):
    name: str | None = "blocking"
    description: str = "blocking fixture"
    args_schema: type[Input] = Input
    output_schema: type[Output] = Output

    @classmethod
    def from_pretrained(cls, source):
        return cls(fm=torch.nn.Identity())

    def preprocess(self, inputs):
        return inputs

    def _forward(self, inputs):
        time.sleep(60)
        return inputs

    def postprocess(self, inputs):
        return []
""",
        encoding="utf-8",
    )
    pythonpath = str(tmp_path)
    if inherited := os.environ.get("PYTHONPATH"):
        pythonpath += os.pathsep + inherited
    monkeypatch.setenv("PYTHONPATH", pythonpath)
    environment = ExistingEnvironment(Path(sys.executable))
    remote = inspect_remote_model(
        environment=environment,  # type: ignore[arg-type]
        model_class="blocking_fixture.Tool",
        source="weights",
        tool_name=None,
        batch_size=None,
    )
    process = ModelProcess(environment)  # type: ignore[arg-type]
    process.load(remote, "cpu")
    errors: list[Exception] = []

    def run_blocking_request() -> None:
        try:
            process.run_batch(remote, "cpu", [{"value": 1}], batch_size=1)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    request_thread = threading.Thread(target=run_blocking_request)
    request_thread.start()
    time.sleep(0.1)
    started = time.monotonic()
    process.close()
    request_thread.join(timeout=3)

    assert time.monotonic() - started < 3
    assert not request_thread.is_alive()
    assert not process.alive
    assert errors

    with ModelProcess(
        environment,  # type: ignore[arg-type]
        timeout_seconds=5,
    ) as timed_process:
        timed_process.load(remote, "cpu")
        timed_process.timeout_seconds = 0.1
        with pytest.raises(ModelRPCError, match="timed out after 0.1 seconds"):
            timed_process.run_batch(remote, "cpu", [{"value": 1}], batch_size=1)
        assert not timed_process.alive


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group behavior")
@pytest.mark.parametrize("crash_worker", [False, True])
def test_close_terminates_model_spawned_child(
    monkeypatch, tmp_path: Path, crash_worker: bool
):
    module = tmp_path / "child_fixture.py"
    module.write_text(
        """
import subprocess
import sys
from pathlib import Path
import torch
from pydantic import BaseModel
from nomad.fm_base_tool import TorchModuleTool

class Input(BaseModel):
    value: int

class Output(BaseModel):
    value: int

class Tool(TorchModuleTool):
    name: str | None = "child"
    description: str = "child fixture"
    args_schema: type[Input] = Input
    output_schema: type[Output] = Output

    @classmethod
    def from_pretrained(cls, source):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        Path(source).write_text(str(child.pid))
        return cls(fm=torch.nn.Identity())

    def preprocess(self, inputs):
        return inputs

    def _forward(self, inputs):
        return inputs

    def postprocess(self, inputs):
        return []
""",
        encoding="utf-8",
    )
    pythonpath = str(tmp_path)
    if inherited := os.environ.get("PYTHONPATH"):
        pythonpath += os.pathsep + inherited
    monkeypatch.setenv("PYTHONPATH", pythonpath)
    environment = ExistingEnvironment(Path(sys.executable))
    pid_file = tmp_path / "child.pid"
    schema = {"type": "object", "properties": {"value": {"type": "integer"}}}
    remote = RemoteModel(
        environment=environment,  # type: ignore[arg-type]
        model_class="child_fixture.Tool",
        source=str(pid_file),
        name="child",
        description="child fixture",
        batch_size=1,
        args_schema=schema,
        output_schema=schema,
    )
    process = ModelProcess(environment)  # type: ignore[arg-type]
    process.load(remote, "cpu")
    child_pid = int(pid_file.read_text())

    if crash_worker:
        process._process.kill()
        process._process.wait()
    process.close()

    deadline = time.monotonic() + 2
    while _process_exists(child_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _process_exists(child_pid)


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.is_file() and stat.read_text().split()[2] == "Z":
        return False
    return True


def test_model_process_runs_in_existing_interpreter(monkeypatch, tmp_path: Path):
    from nomad import model_env

    module = tmp_path / "existing_fixture.py"
    module.write_text(
        """
import io
import json
import os
import sys
import torch
from pydantic import BaseModel
from nomad.fm_base_tool import TorchModuleTool

class Input(BaseModel):
    value: int

class Output(BaseModel):
    cwd: str
    virtual_env: str | None
    pythonpath: str | None

class Tool(TorchModuleTool):
    name: str | None = "existing"
    description: str = "existing interpreter fixture"
    args_schema: type[Input] = Input
    output_schema: type[Output] = Output

    @classmethod
    def from_pretrained(cls, source):
        return cls(fm=torch.nn.Identity())

    def preprocess(self, inputs):
        return inputs

    def _forward(self, inputs):
        return inputs

    def postprocess(self, inputs):
        for _ in inputs:
            yield Output(
                cwd=os.getcwd(),
                virtual_env=os.environ.get("VIRTUAL_ENV"),
                pythonpath=os.environ.get("PYTHONPATH"),
            )
""",
        encoding="utf-8",
    )
    # PYTHONPATH is stripped for isolated interpreters, so the fixture must be
    # importable from the working directory (base_dir) instead.
    monkeypatch.setenv("PYTHONPATH", "/should/not/leak")
    monkeypatch.setenv("VIRTUAL_ENV", "/should/not/leak")
    environment = model_env.ExistingEnvironment(
        python=Path(sys.executable).absolute(), base_dir=tmp_path
    )

    remote = inspect_remote_model(
        environment=environment,
        model_class="existing_fixture.Tool",
        source="weights",
        tool_name=None,
        batch_size=None,
    )
    with ModelProcess(environment) as process:
        process.load(remote, "cpu")
        [output] = process.run_batch(remote, "cpu", [{"value": 1}], batch_size=1)

    assert Path(output["cwd"]).resolve() == tmp_path.resolve()
    assert output["pythonpath"] is None
    expected_venv = str(environment.prefix) if environment.is_venv else None
    assert output["virtual_env"] == expected_venv
