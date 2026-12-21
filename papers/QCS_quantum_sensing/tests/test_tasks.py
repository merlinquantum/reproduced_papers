"""Checks of the task generators ported from the authors' code."""

from __future__ import annotations

import numpy as np
import pytest
from lib.tasks import interval_task_1d, logspirals_task


@pytest.mark.parametrize("equal_spacing", [False, True])
def test_interval_task_tiles_domain_with_alternating_classes(equal_spacing):
    task = interval_task_1d(num_regions=6, num_samples=50, equal_spacing=equal_spacing)
    edges = sorted(
        interval for intervals in task.class_intervals for interval in intervals
    )
    assert edges[0][0] == 0.0
    assert edges[-1][1] == pytest.approx(np.pi / 4)
    for (_, high), (low, _) in zip(edges[:-1], edges[1:]):
        assert high == pytest.approx(low)
    widths = [high - low for low, high in task.class_intervals[0]]
    if equal_spacing:
        assert np.allclose(widths, (np.pi / 4) / 12)
    else:
        assert np.all(np.diff(widths) > 0)


def test_interval_samples_lie_in_their_class_intervals():
    task = interval_task_1d(num_regions=3, num_samples=200)
    for x, label in zip(task.x_train[:, 0], task.y_train):
        assert any(low <= x <= high for low, high in task.class_intervals[label])


def test_generators_are_deterministic_and_splits_differ():
    first = interval_task_1d(num_regions=6, num_samples=30)
    second = interval_task_1d(num_regions=6, num_samples=30)
    np.testing.assert_array_equal(first.x_train, second.x_train)
    assert not np.array_equal(first.x_train, first.x_test)
    assert not np.array_equal(first.x_val, first.x_test)


@pytest.mark.parametrize("num_classes", [2, 4])
def test_logspirals_shapes(num_classes):
    task = logspirals_task(num_samples=20, num_classes=num_classes)
    assert task.x_train.shape == (20 * num_classes, 2)
    assert sorted(set(task.y_test.tolist())) == list(range(num_classes))
