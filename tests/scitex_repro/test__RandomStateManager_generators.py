"""Named random streams and their lifecycle."""

import random

import numpy as np
import pytest

from scitex_repro import RandomStateManager

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

_TORCH_REQUIRED = pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")


# ============================================================================
# Named generators
# ============================================================================

def test_named_generator_is_not_none_when_requested_via_call():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    gen = mgr("test")
    # Assert
    assert gen is not None


def test_named_generator_via_call_has_random_method():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    gen = mgr("test")
    # Assert
    assert hasattr(gen, "random")


def test_same_name_under_same_seed_produces_identical_samples():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    data1 = mgr1("data").random(10)
    mgr2 = RandomStateManager(seed=42, verbose=False)
    # Act
    data2 = mgr2("data").random(10)
    # Assert
    assert np.array_equal(data1, data2)


def test_different_names_under_same_seed_produce_different_samples():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    data1 = mgr("data1").random(10)
    # Act
    data2 = mgr("data2").random(10)
    # Assert
    assert not np.array_equal(data1, data2)


def test_get_np_generator_returns_non_none_object():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    gen = mgr.get_np_generator("test")
    # Assert
    assert gen is not None


def test_get_np_generator_result_has_random_method():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    gen = mgr.get_np_generator("test")
    # Assert
    assert hasattr(gen, "random")


def test_call_and_get_np_generator_return_identical_samples_for_same_name():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    data1 = mgr1("test").random(5)
    mgr2 = RandomStateManager(seed=42, verbose=False)
    # Act
    data2 = mgr2.get_np_generator("test").random(5)
    # Assert
    assert np.array_equal(data1, data2)


# ============================================================================
# Reproducibility workflows
# ============================================================================

def test_named_generator_workflow_reproduces_random_array_under_same_seed():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    data1 = mgr1("experiment").random(100)
    mgr2 = RandomStateManager(seed=42, verbose=False)
    # Act
    data2 = mgr2("experiment").random(100)
    # Assert
    assert np.array_equal(data1, data2)


def test_two_named_generators_reproduce_first_stream_under_same_seed():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    data1 = mgr1("data").random(10)
    mgr2 = RandomStateManager(seed=42, verbose=False)
    # Act
    data2 = mgr2("data").random(10)
    # Assert
    assert np.array_equal(data1, data2)


def test_two_named_generators_reproduce_second_stream_under_same_seed():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    _ = mgr1("data").random(10)
    model1 = mgr1("model").random(10)
    mgr2 = RandomStateManager(seed=42, verbose=False)
    _ = mgr2("data").random(10)
    # Act
    model2 = mgr2("model").random(10)
    # Assert
    assert np.array_equal(model1, model2)


def test_generator_streams_independent_of_creation_order_for_data():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    data1 = mgr1("data").random(10)
    _ = mgr1("model").random(10)
    mgr2 = RandomStateManager(seed=42, verbose=False)
    _ = mgr2("model").random(10)
    # Act
    data2 = mgr2("data").random(10)
    # Assert
    assert np.array_equal(data1, data2)


def test_generator_streams_independent_of_creation_order_for_model():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    _ = mgr1("data").random(10)
    model1 = mgr1("model").random(10)
    mgr2 = RandomStateManager(seed=42, verbose=False)
    model2 = mgr2("model").random(10)
    # Act
    _ = mgr2("data").random(10)
    # Assert
    assert np.array_equal(model1, model2)


# ============================================================================
# Integration — scientific experiment workflow
# ============================================================================

def test_experiment_workflow_reproduces_data_array_under_same_seed():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    data1 = mgr1("data").random((100, 10))
    _ = mgr1("model").normal(size=(10, 5))
    mgr2 = RandomStateManager(seed=42, verbose=False)
    # Act
    data2 = mgr2("data").random((100, 10))
    # Assert
    assert np.array_equal(data1, data2)


def test_experiment_workflow_reproduces_model_weights_under_same_seed():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    _ = mgr1("data").random((100, 10))
    w1 = mgr1("model").normal(size=(10, 5))
    mgr2 = RandomStateManager(seed=42, verbose=False)
    _ = mgr2("data").random((100, 10))
    # Act
    w2 = mgr2("model").normal(size=(10, 5))
    # Assert
    assert np.array_equal(w1, w2)


def test_multi_seed_runs_produce_distinct_first_pair_of_means():
    # Arrange
    means = []
    for seed in (42, 43, 44):
        mgr = RandomStateManager(seed=seed, verbose=False)
        means.append(mgr("data").random(50).mean())
    # Act
    pair = (means[0], means[1])
    # Assert
    assert pair[0] != pair[1]


def test_multi_seed_runs_produce_distinct_second_pair_of_means():
    # Arrange
    means = []
    for seed in (42, 43, 44):
        mgr = RandomStateManager(seed=seed, verbose=False)
        means.append(mgr("data").random(50).mean())
    # Act
    pair = (means[1], means[2])
    # Assert
    assert pair[0] != pair[1]


# ============================================================================
# Checkpoint / restore
# ============================================================================

def test_checkpoint_writes_file_to_disk(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    mgr("data").random(10)
    # Act
    checkpoint_path = mgr.checkpoint("test_checkpoint")
    # Assert
    assert checkpoint_path.exists()


def test_checkpoint_writes_file_with_expected_pkl_name(tmp_path):
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    mgr._cache_dir = tmp_path
    mgr("data").random(10)
    # Act
    checkpoint_path = mgr.checkpoint("test_checkpoint")
    # Assert
    assert checkpoint_path.name == "test_checkpoint.pkl"


def test_restore_reproduces_post_checkpoint_stream_for_named_generator(tmp_path):
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    mgr1._cache_dir = tmp_path
    gen1 = mgr1("data")
    gen1.random(10)
    gen1.random(5)
    checkpoint_path = mgr1.checkpoint("restore_test")
    after_checkpoint = gen1.random(10)
    mgr2 = RandomStateManager(seed=99, verbose=False)
    mgr2._cache_dir = tmp_path
    mgr2.restore(checkpoint_path)
    # Act
    restored = mgr2("data").random(10)
    # Assert
    assert np.array_equal(after_checkpoint, restored)


def test_checkpoint_preserves_data_generator_state_across_restore(tmp_path):
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    mgr1._cache_dir = tmp_path
    data_gen = mgr1("data")
    model_gen = mgr1("model")
    data_gen.random(5)
    model_gen.random(5)
    checkpoint_path = mgr1.checkpoint()
    data_after = data_gen.random(10)
    _ = model_gen.random(10)
    mgr2 = RandomStateManager(seed=1, verbose=False)
    mgr2._cache_dir = tmp_path
    mgr2.restore(checkpoint_path)
    # Act
    data_restored = mgr2("data").random(10)
    # Assert
    assert np.array_equal(data_after, data_restored)


def test_checkpoint_preserves_model_generator_state_across_restore(tmp_path):
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    mgr1._cache_dir = tmp_path
    data_gen = mgr1("data")
    model_gen = mgr1("model")
    data_gen.random(5)
    model_gen.random(5)
    checkpoint_path = mgr1.checkpoint()
    _ = data_gen.random(10)
    model_after = model_gen.random(10)
    mgr2 = RandomStateManager(seed=1, verbose=False)
    mgr2._cache_dir = tmp_path
    mgr2.restore(checkpoint_path)
    _ = mgr2("data").random(10)
    # Act
    model_restored = mgr2("model").random(10)
    # Assert
    assert np.array_equal(model_after, model_restored)


# ============================================================================
# temporary_seed context manager
# ============================================================================

def test_temporary_seed_inside_block_matches_seed_seeded_random_value():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    with mgr.temporary_seed(999):
        temp_val = random.random()
    random.seed(999)
    expected = random.random()
    # Assert
    assert temp_val == expected


def test_temporary_seed_restores_python_random_state_after_block():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    random.seed(42)
    original_val = random.random()
    random.seed(42)
    # Act
    with mgr.temporary_seed(999):
        _ = random.random()
    after_val = random.random()
    # Assert
    assert original_val == after_val


def test_temporary_seed_restores_numpy_random_state_after_block():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    np.random.seed(42)
    original_val = np.random.rand()
    np.random.seed(42)
    # Act
    with mgr.temporary_seed(999):
        _ = np.random.rand()
    after_val = np.random.rand()
    # Assert
    assert original_val == after_val


def test_temporary_seed_propagates_inner_exception_to_caller():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    ctx = pytest.raises(ValueError)
    # Assert
    with ctx:
        with mgr.temporary_seed(999):
            raise ValueError("Test exception")


# ============================================================================
# sklearn random_state helper
# ============================================================================

def test_get_sklearn_random_state_returns_python_int():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    state = mgr.get_sklearn_random_state("split")
    # Assert
    assert isinstance(state, int)


def test_get_sklearn_random_state_returns_value_within_32_bit_range():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    state = mgr.get_sklearn_random_state("split")
    # Assert
    assert 0 <= state < 2**32


def test_get_sklearn_random_state_is_reproducible_for_same_name_and_seed():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    mgr2 = RandomStateManager(seed=42, verbose=False)
    state1 = mgr1.get_sklearn_random_state("train_test_split")
    # Act
    state2 = mgr2.get_sklearn_random_state("train_test_split")
    # Assert
    assert state1 == state2


def test_get_sklearn_random_state_differs_across_distinct_names():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    state1 = mgr.get_sklearn_random_state("split1")
    # Act
    state2 = mgr.get_sklearn_random_state("split2")
    # Assert
    assert state1 != state2


def test_get_sklearn_random_state_differs_across_distinct_base_seeds():
    # Arrange
    mgr1 = RandomStateManager(seed=42, verbose=False)
    mgr2 = RandomStateManager(seed=123, verbose=False)
    state1 = mgr1.get_sklearn_random_state("split")
    # Act
    state2 = mgr2.get_sklearn_random_state("split")
    # Assert
    assert state1 != state2


# ============================================================================
# torch generator helper
# ============================================================================

@_TORCH_REQUIRED
def test_get_torch_generator_returns_a_torch_generator_instance():
    # Arrange
    torch = pytest.importorskip("torch")
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    gen = mgr.get_torch_generator("model")
    # Assert
    assert isinstance(gen, torch.Generator)


@_TORCH_REQUIRED
def test_get_torch_generator_is_reproducible_for_same_name_and_seed():
    # Arrange
    torch = pytest.importorskip("torch")
    mgr1 = RandomStateManager(seed=42, verbose=False)
    val1 = torch.randn(10, generator=mgr1.get_torch_generator("model"))
    mgr2 = RandomStateManager(seed=42, verbose=False)
    # Act
    val2 = torch.randn(10, generator=mgr2.get_torch_generator("model"))
    # Assert
    assert torch.allclose(val1, val2)


@_TORCH_REQUIRED
def test_get_torch_generator_differs_across_distinct_names_in_one_manager():
    # Arrange
    torch = pytest.importorskip("torch")
    mgr = RandomStateManager(seed=42, verbose=False)
    val1 = torch.randn(10, generator=mgr.get_torch_generator("model1"))
    # Act
    val2 = torch.randn(10, generator=mgr.get_torch_generator("model2"))
    # Assert
    assert not torch.allclose(val1, val2)


@_TORCH_REQUIRED
def test_get_torch_generator_returns_cached_object_for_repeated_name():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    gen1 = mgr.get_torch_generator("model")
    # Act
    gen2 = mgr.get_torch_generator("model")
    # Assert
    assert gen1 is gen2


# ============================================================================
# get_generator alias
# ============================================================================

def test_get_generator_alias_returns_object_with_random_method():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    gen = mgr.get_generator("test")
    # Assert
    assert hasattr(gen, "random")


def test_get_generator_alias_returns_object_with_normal_method():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    # Act
    gen = mgr.get_generator("test")
    # Assert
    assert hasattr(gen, "normal")


def test_get_generator_alias_returns_same_object_as_get_np_generator():
    # Arrange
    mgr = RandomStateManager(seed=42, verbose=False)
    gen1 = mgr.get_generator("test")
    # Act
    gen2 = mgr.get_np_generator("test")
    # Assert
    assert gen1 is gen2
