"""Core dispatch simulation logic and command line interface."""

from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence


@dataclass
class SimulationMetrics:
    """Container for metrics returned by :class:`DispatchSimulation`.

    The class offers structured access to the computed metrics and provides the
    :meth:`as_dict` helper for serialisation. Only the fields that are exposed in
    :meth:`DispatchSimulation.run` are modelled here to ease unit testing and to
    encourage discoverability for users of the API.
    """

    loads_completed: int
    throughput_per_hour: float
    forklift_utilization: float
    average_delay_minutes: float
    average_queue_length: float
    max_queue_length: int
    total_arrivals: int
    loads_waiting_end: int

    def as_dict(self) -> Dict[str, float]:
        """Return the metrics as a plain dictionary."""

        return {
            "loads_completed": self.loads_completed,
            "throughput_per_hour": self.throughput_per_hour,
            "forklift_utilization": self.forklift_utilization,
            "average_delay_minutes": self.average_delay_minutes,
            "average_queue_length": self.average_queue_length,
            "max_queue_length": self.max_queue_length,
            "total_arrivals": self.total_arrivals,
            "loads_waiting_end": self.loads_waiting_end,
        }


class DispatchSimulation:
    """Simulation model for dispatch bay loading operations.

    Parameters
    ----------
    num_bays:
        Number of dispatch bays available for loading.
    num_forklifts:
        Size of the forklift fleet servicing the bays.
    travel_distance_meters:
        Average distance in metres covered in a single trip (one way).
    forklift_speed_m_per_min:
        Travel speed of forklifts expressed in metres per minute.
    handling_time_minutes:
        Average handling time to load a single bay once the forklift reaches it.
    time_step_minutes:
        Size of the discrete simulation time step used in :meth:`run`.
    arrival_rate_per_hour:
        Default deterministic arrival rate of loads into the system.
    """

    def __init__(
        self,
        *,
        num_bays: int = 3,
        num_forklifts: int = 4,
        travel_distance_meters: float = 120.0,
        forklift_speed_m_per_min: float = 90.0,
        handling_time_minutes: float = 1.5,
        time_step_minutes: float = 1.0,
        arrival_rate_per_hour: float = 30.0,
    ) -> None:
        if num_bays <= 0:
            raise ValueError("num_bays must be positive")
        if num_forklifts < 0:
            raise ValueError("num_forklifts must be zero or positive")
        self.num_bays = num_bays
        self.num_forklifts = num_forklifts
        self.travel_distance_meters = travel_distance_meters
        self.forklift_speed_m_per_min = forklift_speed_m_per_min
        self.handling_time_minutes = handling_time_minutes
        self.time_step_minutes = time_step_minutes
        self.arrival_rate_per_hour = arrival_rate_per_hour

    def configure(
        self,
        *,
        num_bays: Optional[int] = None,
        num_forklifts: Optional[int] = None,
        travel_distance_meters: Optional[float] = None,
        arrival_rate_per_hour: Optional[float] = None,
        time_step_minutes: Optional[float] = None,
    ) -> None:
        """Update the simulation parameters in place.

        The method allows callers (including the CLI) to adjust key levers
        without the need to re-create the :class:`DispatchSimulation` instance.
        """

        if num_bays is not None:
            if num_bays <= 0:
                raise ValueError("num_bays must be positive")
            self.num_bays = num_bays
        if num_forklifts is not None:
            if num_forklifts < 0:
                raise ValueError("num_forklifts must be zero or positive")
            self.num_forklifts = num_forklifts
        if travel_distance_meters is not None:
            self.travel_distance_meters = travel_distance_meters
        if arrival_rate_per_hour is not None:
            self.arrival_rate_per_hour = arrival_rate_per_hour
        if time_step_minutes is not None:
            self.time_step_minutes = time_step_minutes

    # ------------------------------------------------------------------
    # Simulation core
    # ------------------------------------------------------------------
    def run(
        self,
        *,
        duration_hours: float = 1.0,
        arrival_rate_per_hour: Optional[float] = None,
        load_schedule: Optional[Sequence[int]] = None,
        time_step_minutes: Optional[float] = None,
    ) -> SimulationMetrics:
        """Execute the simulation and return aggregated metrics.

        Parameters
        ----------
        duration_hours:
            Total horizon of the simulation.
        arrival_rate_per_hour:
            Optional override for the deterministic arrival rate. When
            ``load_schedule`` is supplied this argument is ignored.
        load_schedule:
            Deterministic number of loads arriving at each time step. If the
            schedule is shorter than the number of required steps, the
            remaining steps assume zero arrivals.
        time_step_minutes:
            Optional override for the discretisation step. When omitted the
            instance level configuration is used.
        """

        step_minutes = time_step_minutes or self.time_step_minutes
        if step_minutes <= 0:
            raise ValueError("time_step_minutes must be positive")
        total_minutes = max(duration_hours, 0.0) * 60.0
        if total_minutes == 0:
            return SimulationMetrics(
                loads_completed=0,
                throughput_per_hour=0.0,
                forklift_utilization=0.0,
                average_delay_minutes=0.0,
                average_queue_length=0.0,
                max_queue_length=0,
                total_arrivals=0,
                loads_waiting_end=0,
            )

        steps = int(total_minutes // step_minutes)
        if steps == 0:
            steps = 1
            step_minutes = total_minutes

        bay_queues: List[Deque[float]] = [deque() for _ in range(self.num_bays)]
        forklift_remaining: List[float] = [0.0 for _ in range(self.num_forklifts)]
        forklift_busy_time: List[float] = [0.0 for _ in range(self.num_forklifts)]
        delays: List[float] = []
        queue_lengths: List[int] = []
        total_arrivals = 0
        loads_completed = 0
        max_queue_length = 0
        arrival_rate = (
            self.arrival_rate_per_hour
            if arrival_rate_per_hour is None
            else arrival_rate_per_hour
        )
        arrival_carry_over = 0.0
        cycle_time = self._cycle_time_minutes()

        for step in range(steps):
            current_time = step * step_minutes

            # Determine arrivals either from schedule or from a deterministic rate
            if load_schedule is not None:
                arrivals = load_schedule[step] if step < len(load_schedule) else 0
            else:
                arrivals_expected = arrival_rate * (step_minutes / 60.0) + arrival_carry_over
                arrivals = int(math.floor(arrivals_expected + 1e-9))
                arrival_carry_over = arrivals_expected - arrivals

            total_arrivals += arrivals
            for _ in range(arrivals):
                bay_index = self._select_shortest_queue(bay_queues)
                bay_queues[bay_index].append(current_time)

            queue_total = sum(len(queue) for queue in bay_queues)
            queue_lengths.append(queue_total)
            max_queue_length = max(max_queue_length, queue_total)

            # Assign loads to available forklifts
            for index in range(self.num_forklifts):
                if forklift_remaining[index] > 0:
                    continue
                bay_index = self._select_bay_with_load(bay_queues)
                if bay_index is None:
                    continue
                arrival_time = bay_queues[bay_index].popleft()
                delays.append(current_time - arrival_time)
                forklift_remaining[index] = cycle_time

            # Advance time for all forklifts and capture completions/utilisation
            for index in range(self.num_forklifts):
                remaining_before = forklift_remaining[index]
                if remaining_before <= 0:
                    continue
                busy_increment = min(step_minutes, remaining_before)
                forklift_busy_time[index] += busy_increment
                remaining_after = remaining_before - step_minutes
                if remaining_after <= 0:
                    loads_completed += 1
                    remaining_after = 0.0
                forklift_remaining[index] = remaining_after

        total_time = steps * step_minutes
        busy_total = sum(forklift_busy_time)
        average_delay = sum(delays) / len(delays) if delays else 0.0
        average_queue = sum(queue_lengths) / len(queue_lengths) if queue_lengths else 0.0
        loads_waiting_end = sum(len(queue) for queue in bay_queues)
        throughput = (
            loads_completed / (total_time / 60.0)
            if total_time > 0
            else 0.0
        )
        utilisation = (
            busy_total / (self.num_forklifts * total_time)
            if self.num_forklifts > 0 and total_time > 0
            else 0.0
        )

        return SimulationMetrics(
            loads_completed=loads_completed,
            throughput_per_hour=throughput,
            forklift_utilization=utilisation,
            average_delay_minutes=average_delay,
            average_queue_length=average_queue,
            max_queue_length=max_queue_length,
            total_arrivals=total_arrivals,
            loads_waiting_end=loads_waiting_end,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _cycle_time_minutes(self) -> float:
        """Return the total time a forklift is busy per assigned load."""

        if self.forklift_speed_m_per_min <= 0:
            raise ValueError("forklift_speed_m_per_min must be positive")
        travel_time = (self.travel_distance_meters / self.forklift_speed_m_per_min) * 2
        return travel_time + self.handling_time_minutes

    @staticmethod
    def _select_shortest_queue(queues: Sequence[Deque[float]]) -> int:
        """Return the index of the bay with the shortest queue length."""

        shortest_length = None
        shortest_index = 0
        for index, queue in enumerate(queues):
            length = len(queue)
            if shortest_length is None or length < shortest_length:
                shortest_length = length
                shortest_index = index
        return shortest_index

    @staticmethod
    def _select_bay_with_load(queues: Sequence[Deque[float]]) -> Optional[int]:
        """Return the index of a bay with pending loads.

        The longest queue is prioritised to balance load over time and to avoid
        starvation of busy bays when multiple forklifts are available.
        """

        selected_index: Optional[int] = None
        longest_length = -1
        for index, queue in enumerate(queues):
            if queue and len(queue) > longest_length:
                longest_length = len(queue)
                selected_index = index
        return selected_index


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Simulate dispatch bay operations with configurable capacity and "
            "forklift fleet parameters."
        )
    )
    parser.add_argument("--bays", type=int, default=3, help="Number of loading bays")
    parser.add_argument(
        "--forklifts",
        type=int,
        default=4,
        help="Number of forklifts available for dispatch",
    )
    parser.add_argument(
        "--distance",
        type=float,
        default=120.0,
        help="Average one-way travel distance for forklifts (metres)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=90.0,
        help="Forklift travel speed in metres per minute",
    )
    parser.add_argument(
        "--handling-time",
        type=float,
        default=1.5,
        help="Handling time per load once at the bay (minutes)",
    )
    parser.add_argument(
        "--duration-hours",
        type=float,
        default=2.0,
        help="Duration of the simulation in hours",
    )
    parser.add_argument(
        "--arrival-rate",
        type=float,
        default=30.0,
        help="Deterministic arrival rate of loads per hour",
    )
    parser.add_argument(
        "--time-step",
        type=float,
        default=1.0,
        help="Length of the discrete simulation step in minutes",
    )
    parser.add_argument(
        "--load-schedule",
        type=str,
        default=None,
        help="Comma separated deterministic load arrivals per step",
    )
    return parser


def parse_load_schedule(raw: Optional[str]) -> Optional[List[int]]:
    """Parse a comma separated schedule string into a list of integers."""

    if not raw:
        return None
    schedule: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            schedule.append(int(part))
        except ValueError as exc:  # pragma: no cover - defensive programming
            raise argparse.ArgumentTypeError(
                f"Invalid load schedule value: {part!r}"
            ) from exc
    return schedule


def main(args: Optional[Sequence[str]] = None) -> SimulationMetrics:
    """Entry point used by the command line interface."""

    parser = build_argument_parser()
    parsed = parser.parse_args(args=args)

    simulation = DispatchSimulation(
        num_bays=parsed.bays,
        num_forklifts=parsed.forklifts,
        travel_distance_meters=parsed.distance,
        forklift_speed_m_per_min=parsed.speed,
        handling_time_minutes=parsed.handling_time,
        time_step_minutes=parsed.time_step,
        arrival_rate_per_hour=parsed.arrival_rate,
    )

    schedule = parse_load_schedule(parsed.load_schedule)
    metrics = simulation.run(
        duration_hours=parsed.duration_hours,
        load_schedule=schedule,
    )

    for key, value in metrics.as_dict().items():
        if isinstance(value, float):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")

    return metrics


if __name__ == "__main__":  # pragma: no cover - CLI execution
    main()
