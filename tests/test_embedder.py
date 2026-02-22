"""Tests for the Embedder abstraction and StubEmbedder."""

import pytest

from toenails.embedder import StubEmbedder


def test_stub_embedder_dimensions():
    e = StubEmbedder(dims=8)
    assert e.dimensions == 8
    assert len(e.embed("hello")) == 8


def test_stub_embedder_is_deterministic():
    e = StubEmbedder(dims=16)
    v1 = e.embed("hello world")
    v2 = e.embed("hello world")
    assert v1 == v2


def test_stub_embedder_different_texts_differ():
    e = StubEmbedder(dims=16)
    assert e.embed("foo") != e.embed("bar")


def test_stub_embedder_values_in_range():
    e = StubEmbedder(dims=32)
    vec = e.embed("some code snippet")
    assert all(0.0 <= v < 1.0 for v in vec)


def test_stub_embedder_batch():
    e = StubEmbedder(dims=8)
    texts = ["alpha", "beta", "gamma"]
    batch = e.embed_batch(texts)
    assert len(batch) == 3
    assert all(len(v) == 8 for v in batch)
    # Batch results should match individual calls.
    for text, vec in zip(texts, batch):
        assert vec == e.embed(text)
