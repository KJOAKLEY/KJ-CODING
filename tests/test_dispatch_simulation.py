"""Unit tests for the dispatch simulation package."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.dispatch_simulation import DispatchSimulation


def test_simulation_processes_deterministic_schedule() -> None:
    """A deterministic load schedule should yield reproducible metrics."""

    simulation = DispatchSimulation(
        num_bays=1,
        num_forklifts=1,
        travel_distance_meters=30.0,
        forklift_speed_m_per_min=60.0,
        handling_time_minutes=1.0,
        time_step_minutes=1.0,
        arrival_rate_per_hour=60.0,
    )
    schedule = [1] * 10
    duration_hours = (len(schedule) * simulation.time_step_minutes) / 60.0
    metrics = simulation.run(duration_hours=duration_hours, load_schedule=schedule)

    assert metrics.total_arrivals == len(schedule)
    assert metrics.loads_completed == 5
    assert metrics.loads_waiting_end == len(schedule) - metrics.loads_completed
    assert metrics.throughput_per_hour == pytest.approx(30.0)
    assert 0.0 <= metrics.forklift_utilization <= 1.0


def test_more_forklifts_improve_throughput() -> None:
    """Increasing the number of forklifts should improve performance."""

    simulation = DispatchSimulation(
        num_bays=3,
        num_forklifts=1,
        travel_distance_meters=80.0,
        forklift_speed_m_per_min=90.0,
        handling_time_minutes=1.0,
        time_step_minutes=1.0,
        arrival_rate_per_hour=120.0,
    )

    low_capacity = simulation.run(duration_hours=2.0)
    simulation.configure(num_forklifts=3)
    high_capacity = simulation.run(duration_hours=2.0)

    assert high_capacity.loads_completed > low_capacity.loads_completed
    assert high_capacity.average_delay_minutes <= low_capacity.average_delay_minutes


def test_longer_distance_reduces_throughput() -> None:
    """Travel distance is a critical parameter influencing throughput."""

    simulation = DispatchSimulation(
        num_bays=2,
        num_forklifts=2,
        travel_distance_meters=40.0,
        forklift_speed_m_per_min=120.0,
        handling_time_minutes=1.0,
        time_step_minutes=1.0,
        arrival_rate_per_hour=90.0,
    )

    near_metrics = simulation.run(duration_hours=1.5)
    simulation.configure(travel_distance_meters=200.0)
    far_metrics = simulation.run(duration_hours=1.5)

    assert far_metrics.loads_completed < near_metrics.loads_completed
    assert far_metrics.throughput_per_hour < near_metrics.throughput_per_hour
    assert far_metrics.average_delay_minutes >= near_metrics.average_delay_minutes
