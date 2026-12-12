"""Deterministic unit tests for torch_backend, onnx_backend, and onnx_export."""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from jeff.backends import onnx_backend, onnx_export, torch_backend
from jeff.core.backend import Group


class _FakeAttnModule(torch.nn.Module):
    def __init__(self, attn_kernel: str = "eager"):
        super().__init__()
        self.attn_kernel = attn_kernel


class _FakeEncoder(torch.nn.Module):
    def __init__(self, attn_kernel: str = "eager"):
        super().__init__()
        self.attn_kernel = attn_kernel
        self.model = torch.nn.Linear(2, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.float32) * 0.5 + attention_mask.to(torch.float32)


class _FakeTokenRepLayer(torch.nn.Module):
    def __init__(self, *, bert_layer: Any = None, text_encoder: Any = None):
        super().__init__()
        self.bert_layer = bert_layer
        self.text_encoder = text_encoder

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.float32) * 0.5 + attention_mask.to(torch.float32)


class _FakeGLiFormerModel(torch.nn.Module):
    def __init__(self, encoder_layout: str = "bert_layer", attn_kernel: str = "eager", has_attn: bool = True):
        super().__init__()
        if has_attn:
            self.attn_probe = _FakeAttnModule(attn_kernel=attn_kernel)
        if encoder_layout == "bert_layer":
            self.token_rep_layer: Any = _FakeTokenRepLayer(bert_layer=_FakeEncoder(attn_kernel=attn_kernel))
        elif encoder_layout == "nested":
            self.token_rep_layer = _FakeTokenRepLayer(
                text_encoder=SimpleNamespace(bert_layer=_FakeEncoder(attn_kernel=attn_kernel))
            )
        else:
            self.token_rep_layer = _FakeTokenRepLayer()


class _FakeTokenizer:
    def __init__(self):
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.custom_flag = True

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((args, kwargs))
        return {"called": True, **kwargs}

    def __len__(self) -> int:
        return 42


def _make_fake_gliformer_cls(
    *,
    encoder_layout: str = "bert_layer",
    attn_kernel: str = "eager",
    has_attn: bool = True,
    with_collator_cls: bool = True,
    missing_label: bool = False,
):
    load_calls: list[tuple[str, str, dict[str, Any]]] = []

    class _FakeCollator:
        def __init__(self, config: Any, data_processor: Any, return_tokens: bool, prepare_labels: bool):
            self.config = config
            self.data_processor = data_processor
            self.return_tokens = return_tokens
            self.prepare_labels = prepare_labels

        def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
            masks = [[1] * max(1, len(item["tokenized_text"])) for item in batch]
            width = max(len(m) for m in masks)
            padded = [m + [0] * (width - len(m)) for m in masks]
            return {"attention_mask": torch.tensor(padded, dtype=torch.long)}

    class _FakeGLiFormer:
        @classmethod
        def from_pretrained(cls, model_path: str, map_location: str, **kwargs: Any) -> _FakeGLiFormer:
            load_calls.append((model_path, map_location, kwargs))
            return cls()

        def __init__(self):
            self.model = _FakeGLiFormerModel(
                encoder_layout=encoder_layout,
                attn_kernel=attn_kernel,
                has_attn=has_attn,
            )
            self.config = {"model": "fake"}
            self.data_processor = SimpleNamespace(transformer_tokenizer=_FakeTokenizer())
            self.data_collator_class = _FakeCollator if with_collator_cls else None
            self.floating_dtype = torch.float32

        def to(self, device: str) -> _FakeGLiFormer:
            return self

        def eval(self) -> _FakeGLiFormer:
            return self

        def _model_floating_dtype(self) -> torch.dtype:
            return self.floating_dtype

        def prepare_inputs(self, texts: list[str]) -> tuple[list[list[str]], None, None]:
            return ([t.split() for t in texts], None, None)

        def _process_multitask_batches(
            self,
            loader: Any,
            threshold: float,
            flag_a: bool,
            flag_b: bool,
            decoder_kwargs: Any = None,
        ) -> tuple[dict[str, list[list[list[dict[str, Any]]]]], None]:
            all_preds = []
            for batch in loader:
                batch_len = int(batch["attention_mask"].shape[0])
                for _ in range(batch_len):
                    preds = [{"class_name": "yes", "score": 0.9}]
                    if not missing_label:
                        preds.append({"class_name": "no", "score": 0.1})
                    all_preds.append([preds])
            return {"classification": all_preds}, None

    return _FakeGLiFormer, _FakeCollator, load_calls


def _install_fake_gliformer(monkeypatch: pytest.MonkeyPatch, fake_cls: Any, collator_cls: Any) -> dict[str, Any]:
    d2_mod: Any = types.ModuleType("gliformer.backbones.deberta_2d")

    def flash_attention_disentangled(*args: Any, **kwargs: Any) -> str:
        return "disentangled"

    def flash_attention_bias(*args: Any, **kwargs: Any) -> str:
        return "bias"

    d2_mod.flash_attention_disentangled = flash_attention_disentangled
    d2_mod.flash_attention_bias = flash_attention_bias

    gliformer_pkg: Any = types.ModuleType("gliformer")
    gliformer_pkg.GLiFormer = fake_cls

    gliformer_sub: Any = types.ModuleType("gliformer.gliformer")
    gliformer_sub.resolve_gliformer_collator_class = lambda _cfg: collator_cls

    backbones_pkg: Any = types.ModuleType("gliformer.backbones")
    backbones_pkg.deberta_2d = d2_mod

    monkeypatch.setitem(sys.modules, "gliformer", gliformer_pkg)
    monkeypatch.setitem(sys.modules, "gliformer.gliformer", gliformer_sub)
    monkeypatch.setitem(sys.modules, "gliformer.backbones", backbones_pkg)
    monkeypatch.setitem(sys.modules, "gliformer.backbones.deberta_2d", d2_mod)
    return {"d2": d2_mod}


def _install_fake_onnx_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    session_outputs: list[np.ndarray] | None = None,
    graph_node_names: list[tuple[str, str]] | None = None,
    quantize_hook: Any = None,
) -> dict[str, Any]:
    created_sessions: list[Any] = []
    quant_calls: list[dict[str, Any]] = []

    class _FakeSessionOptions:
        def __init__(self):
            self.graph_optimization_level = None
            self.intra_op_num_threads = None

    class _FakeInferenceSession:
        def __init__(self, path: str, sess_options: Any = None, providers: list[str] | None = None):
            self.path = path
            self.sess_options = sess_options
            self.providers = providers or ["CPUExecutionProvider"]
            self.feeds_seen: list[dict[str, Any]] = []
            created_sessions.append(self)

        def get_providers(self) -> list[str]:
            return list(self.providers)

        def run(self, _output_names: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.feeds_seen.append(feeds)
            if session_outputs is not None:
                return session_outputs
            return [feeds["input_ids"].astype(np.float32)]

    ort_mod: Any = types.ModuleType("onnxruntime")
    ort_mod.SessionOptions = _FakeSessionOptions
    ort_mod.GraphOptimizationLevel = SimpleNamespace(ORT_ENABLE_ALL="all")
    ort_mod.InferenceSession = _FakeInferenceSession

    nodes = [
        SimpleNamespace(op_type=op_type, name=name)
        for op_type, name in (
            graph_node_names
            or [
                ("MatMul", "/encoder/mlp/output/dense/MatMul"),
                ("MatMul", "/encoder/attention/self/query/MatMul"),
                ("Add", "/encoder/add"),
            ]
        )
    ]
    onnx_mod: Any = types.ModuleType("onnx")
    onnx_mod.load = lambda _path, load_external_data=False: SimpleNamespace(graph=SimpleNamespace(node=nodes))

    def _quantize_dynamic(*args: Any, **kwargs: Any) -> None:
        quant_calls.append({"args": args, "kwargs": kwargs})
        if quantize_hook is not None:
            quantize_hook(*args, **kwargs)
        else:
            Path(args[1]).write_bytes(b"int8-onnx")

    ort_quant_mod: Any = types.ModuleType("onnxruntime.quantization")
    ort_quant_mod.QuantType = SimpleNamespace(QInt8="qint8")
    ort_quant_mod.quantize_dynamic = _quantize_dynamic

    monkeypatch.setitem(sys.modules, "onnxruntime", ort_mod)
    monkeypatch.setitem(sys.modules, "onnx", onnx_mod)
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", ort_quant_mod)
    return {"sessions": created_sessions, "quant_calls": quant_calls}


def test_torch_backend_init_invalid_kernel():
    with pytest.raises(ValueError, match="attn_kernel must be one of"):
        torch_backend.TorchBackend("fake-model", attn_kernel="bad")


def test_torch_backend_eager_compile_bucketing_warmup_and_score(monkeypatch: pytest.MonkeyPatch, caplog):
    fake_cls, collator_cls, load_calls = _make_fake_gliformer_cls(
        encoder_layout="bert_layer",
        attn_kernel="flash",
        with_collator_cls=False,
        missing_label=True,
    )
    mods = _install_fake_gliformer(monkeypatch, fake_cls, collator_cls)
    monkeypatch.setattr(torch, "compile", lambda module, mode=None, dynamic=None: module)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    with caplog.at_level(logging.INFO, logger="jeff.torch"):
        backend = torch_backend.TorchBackend(
            "models/fake",
            device="cpu",
            dtype="float16",
            attn_kernel="eager",
            compile_model=True,
            compile_mode="reduce-overhead",
            pad_multiple=8,
            warmup=True,
            batch_size=2,
        )

    assert load_calls[0][1] == "cpu"
    assert load_calls[0][2]["dtype"] == "float16"
    assert load_calls[0][2]["_attn_implementation"] == "eager"
    assert backend.compiled is True
    assert backend.attn_kernel == "eager"
    assert backend.info()["backend"] == "torch"
    assert backend.info()["pad_multiple"] == 8

    # _BucketingTokenizer paths: longest padding + max_length alignment + attr delegation
    tok = backend.model.data_processor.transformer_tokenizer
    aligned = tok("hello", padding="longest", max_length=13)
    assert aligned["pad_to_multiple_of"] == 8
    assert aligned["max_length"] == 8
    exact_mult = tok("hello", padding="longest", max_length=16)
    assert exact_mult["max_length"] == 16
    untouched = tok("hello", padding="max_length", max_length=10, pad_to_multiple_of=4)
    assert untouched["pad_to_multiple_of"] == 4
    assert untouched["max_length"] == 10
    assert tok.custom_flag is True
    tok.extra_attr = "ok"
    assert tok.extra_attr == "ok"
    assert len(tok) == 42

    # Score missing label fallback -> 0.0
    out = backend.score(["alpha beta"], [[Group(key="q", labels=("yes", "no"), name="Q?")]])
    assert out[0].input_tokens == 2
    assert out[0].scores == {"q": [0.9, 0.0]}

    # Direct flash kernel exclusion helper coverage + idempotency
    torch_backend._exclude_flash_kernels_from_compile()
    torch_backend._exclude_flash_kernels_from_compile()
    assert getattr(mods["d2"].flash_attention_disentangled, "_jeff_nocompile", False) is True
    assert getattr(mods["d2"].flash_attention_bias, "_jeff_nocompile", False) is True


def test_torch_backend_flash_compile_fallback_and_device_selection(monkeypatch: pytest.MonkeyPatch, caplog):
    fake_cls, collator_cls, load_calls = _make_fake_gliformer_cls(
        encoder_layout="nested",
        attn_kernel="flash",
        has_attn=True,
    )
    _install_fake_gliformer(monkeypatch, fake_cls, collator_cls)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch, "compile", lambda module, mode=None, dynamic=None: module)

    backend = torch_backend.TorchBackend("models/cuda", attn_kernel="auto", compile_model=True)
    assert backend.device == "cuda"
    assert load_calls[0][2]["dtype"] == "bfloat16"
    assert load_calls[0][2]["_attn_implementation"] == "flash"
    assert backend.attn_kernel == "flash"

    # Compiled warmup failure triggers _uncompile() fallback and succeeds on retry
    calls = {"n": 0}
    orig_score = backend.score

    def flaky_score(texts, groups):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("compiled failure")
        return orig_score(texts, groups)

    monkeypatch.setattr(backend, "score", flaky_score)
    backend.warmup(seq_lens=(32,), batch_sizes=(1,))
    assert backend.compiled is False
    assert calls["n"] == 2

    # Uncompiled warmup failure must propagate
    monkeypatch.setattr(backend, "score", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("eager failure")))
    with pytest.raises(RuntimeError, match="eager failure"):
        backend.warmup(seq_lens=(32,), batch_sizes=(1,))

    # Flash requested when model stays eager -> warning logged
    eager_cls, eager_collator, _ = _make_fake_gliformer_cls(encoder_layout="none", attn_kernel="eager", has_attn=False)
    _install_fake_gliformer(monkeypatch, eager_cls, eager_collator)
    with caplog.at_level(logging.WARNING, logger="jeff.torch"):
        no_encoder_backend = torch_backend.TorchBackend(
            "models/noenc",
            device="cpu",
            attn_kernel="flash",
            compile_model=True,
        )
    assert no_encoder_backend.attn_kernel == "unknown"
    assert no_encoder_backend.compiled is False
    assert "flash attention requested but not active" in caplog.text
    assert "torch.compile skipped" in caplog.text

    # Remaining _default_device branches (mps / cpu)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert torch_backend._default_device() == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert torch_backend._default_device() == "cpu"


def test_torch_backend_from_env(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, Any] = {}

    class _StubBackend:
        def __init__(self, **kwargs: Any):
            captured.update(kwargs)

    monkeypatch.setattr(torch_backend, "TorchBackend", _StubBackend)
    monkeypatch.setenv("JEFF_MODEL", "models/custom")
    monkeypatch.setenv("JEFF_DEVICE", "cpu")
    monkeypatch.setenv("JEFF_DTYPE", "float32")
    monkeypatch.setenv("JEFF_ATTN", "eager")
    monkeypatch.setenv("JEFF_COMPILE", "1")
    monkeypatch.setenv("JEFF_COMPILE_MODE", "max-autotune")
    monkeypatch.setenv("JEFF_PAD_MULTIPLE", "32")
    monkeypatch.setenv("JEFF_WARMUP", "1")
    monkeypatch.setenv("JEFF_MAX_BATCH", "8")

    torch_backend.from_env()
    assert captured == {
        "model_path": "models/custom",
        "device": "cpu",
        "dtype": "float32",
        "attn_kernel": "eager",
        "compile_model": True,
        "compile_mode": "max-autotune",
        "pad_multiple": 32,
        "warmup": True,
        "batch_size": 8,
    }


def test_onnx_backend_paths_validation_auto_export_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_cls, collator_cls, _ = _make_fake_gliformer_cls()
    _install_fake_gliformer(monkeypatch, fake_cls, collator_cls)
    rt = _install_fake_onnx_runtime(monkeypatch)

    with pytest.raises(ValueError, match="quant must be one of"):
        onnx_backend.OnnxBackend(str(tmp_path), quant="fp16")

    with pytest.raises(FileNotFoundError, match="not found"):
        onnx_backend.OnnxBackend(str(tmp_path), quant="fp32", export_if_missing=False)

    # Auto-export missing file -> OnnxBackend loads and replaces token_rep_layer
    export_calls: list[tuple[str, Path, bool]] = []

    def fake_export_encoder(model_path: str, out_dir: Path, int8: bool = False) -> Path:
        export_calls.append((model_path, out_dir, int8))
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / "encoder.int8.onnx"
        target.write_bytes(b"fake-onnx")
        return target

    monkeypatch.setattr(onnx_export, "export_encoder", fake_export_encoder)
    thread_calls: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", lambda n: thread_calls.append(n))

    backend = onnx_backend.OnnxBackend(
        str(tmp_path),
        quant="int8",
        threads=4,
        providers=["CPUExecutionProvider"],
        batch_size=12,
        export_if_missing=True,
    )
    assert export_calls == [(str(tmp_path), tmp_path / "onnx", True)]
    assert thread_calls == [4]
    assert backend.quant == "int8"
    assert backend.attn_kernel == "onnx"
    info = backend.info()
    assert info["backend"] == "onnx"
    assert info["quant"] == "int8"
    assert info["providers"] == ["CPUExecutionProvider"]

    # Exercise _OrtEncoder.forward directly
    ids = torch.tensor([[1, 2]], dtype=torch.int64)
    mask = torch.tensor([[1, 1]], dtype=torch.int64)
    out = backend._ort(ids, mask)
    assert torch.equal(out, torch.tensor([[1.0, 2.0]], dtype=torch.float32))
    assert rt["sessions"][0].sess_options.intra_op_num_threads == 4

    # Explicit onnx_path when file already exists -> no export, no threads
    explicit = tmp_path / "custom.onnx"
    explicit.write_bytes(b"explicit")
    backend2 = onnx_backend.OnnxBackend(str(tmp_path), onnx_path=str(explicit), export_if_missing=False)
    assert backend2._ort.onnx_path == explicit

    # from_env coverage
    captured: dict[str, Any] = {}
    monkeypatch.setattr(onnx_backend, "OnnxBackend", lambda *args, **kwargs: captured.update(kwargs) or kwargs)
    monkeypatch.setenv("JEFF_MODEL", str(tmp_path))
    monkeypatch.setenv("JEFF_QUANT", "fp32")
    monkeypatch.setenv("JEFF_ONNX_PATH", str(explicit))
    monkeypatch.setenv("JEFF_THREADS", "2")
    monkeypatch.setenv("JEFF_MAX_BATCH", "6")
    onnx_backend.from_env()
    assert captured["quant"] == "fp32"
    assert captured["onnx_path"] == str(explicit)
    assert captured["threads"] == 2
    assert captured["batch_size"] == 6


def test_onnx_export_parity_mismatch_and_quantize_int8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_cls, collator_cls, _ = _make_fake_gliformer_cls()
    _install_fake_gliformer(monkeypatch, fake_cls, collator_cls)

    def _fake_torch_onnx_export(_mod: Any, _inputs: Any, onnx_file: str, **_kwargs: Any) -> None:
        Path(onnx_file).write_bytes(b"onnx-fp32")

    monkeypatch.setattr(torch.onnx, "export", _fake_torch_onnx_export)

    # _size_mb with and without .data companion file
    p = tmp_path / "model.onnx"
    p.write_bytes(b"a" * 1000)
    assert onnx_export._size_mb(p) == pytest.approx(0.001)
    p.with_suffix(".onnx.data").write_bytes(b"b" * 2000)
    assert onnx_export._size_mb(p) == pytest.approx(0.003)

    # Wrapper forward
    wrapper = onnx_export._EncoderWrapper(_FakeEncoder())
    wrapped_out = wrapper(torch.ones((1, 2)), torch.ones((1, 2)))
    assert wrapped_out.shape == (1, 2)

    # Passing export with parity check=True + int8=True and -inferred.onnx cleanup
    inferred_file = tmp_path / "out" / "encoder-inferred.onnx"

    def _quant_hook(src: str, dst: str, **kwargs: Any) -> None:
        Path(dst).write_bytes(b"quantized")
        inferred_file.write_bytes(b"scratch")

    rt = _install_fake_onnx_runtime(
        monkeypatch,
        session_outputs=[np.ones((3, 91), dtype=np.float32) * 0.5],  # mismatches real _FakeEncoder -> check separately
        quantize_hook=_quant_hook,
    )

    # Match _FakeEncoder exactly: input_ids * 0.5 + attention_mask
    class _MatchingOrtMod:
        SessionOptions = SimpleNamespace
        GraphOptimizationLevel = SimpleNamespace(ORT_ENABLE_ALL="all")

        class InferenceSession:
            def __init__(self, path: str, providers: list[str] | None = None):
                self.path = path

            def run(self, _out: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
                return [feeds["input_ids"].astype(np.float32) * 0.5 + feeds["attention_mask"].astype(np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", _MatchingOrtMod)
    out_dir = tmp_path / "out"
    res = onnx_export.export_encoder(str(tmp_path / "model"), out_dir=out_dir, int8=True, check=True)
    assert res == out_dir / onnx_export.ENCODER_FILE
    assert res.exists()
    assert (out_dir / onnx_export.INT8_FILE).exists()
    assert not inferred_file.exists()

    # Check excluded nodes filter left attention MatMul quantized and skipped FFN output/dense/MatMul
    assert len(rt["quant_calls"]) == 1
    assert rt["quant_calls"][0]["kwargs"]["nodes_to_exclude"] == ["/encoder/mlp/output/dense/MatMul"]

    # Also test check=False without int8 using default out_dir, and inferred missing branch in quantize_int8
    default_model_dir = tmp_path / "default_model"
    default_res = onnx_export.export_encoder(str(default_model_dir), out_dir=None, int8=False, check=False)
    assert default_res == default_model_dir / "onnx" / onnx_export.ENCODER_FILE

    _install_fake_onnx_runtime(monkeypatch)  # no inferred scratch created
    root_level_before = logging.getLogger().level
    q_dst = tmp_path / "q2.onnx"
    onnx_export.quantize_int8(default_res, q_dst, reduce_range=False)
    assert q_dst.exists()
    assert logging.getLogger().level == root_level_before

    # Diverging ORT output raises RuntimeError
    _install_fake_onnx_runtime(
        monkeypatch,
        session_outputs=[np.full((3, 91), 999.0, dtype=np.float32)],
    )
    with pytest.raises(RuntimeError, match="ONNX encoder diverges from torch"):
        onnx_export.export_encoder(str(tmp_path / "model"), out_dir=tmp_path / "div", int8=False, check=True)
