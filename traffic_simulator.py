

import numpy as np

DIRECTIONS = ["NORTH", "EAST", "SOUTH", "WEST"]

# Average number of vehicles arriving per time-step at each approach.
# Deliberately uneven to mimic a real junction (e.g. one road is a main
# arterial road, others are feeder roads).
DEFAULT_ARRIVAL_RATES = {
    "NORTH": 1.30,   # busy arterial road
    "EAST": 0.20,    # quiet feeder road
    "SOUTH": 1.10,   # busy arterial road
    "WEST": 0.25,    # quiet feeder road
}

MAX_QUEUE = 40          # queue length cap (models physical road capacity)
DEPARTURE_RATE = 4      # vehicles that can cross per green time-step
YELLOW_TIME = 1         # steps lost to amber/clearance every switch


class TrafficIntersection:
    """A single 4-way signalised intersection."""

    def __init__(self, arrival_rates=None, seed=None):
        self.arrival_rates = arrival_rates or DEFAULT_ARRIVAL_RATES
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.queues = {d: 0 for d in DIRECTIONS}
        self.current_green = 0          # index into DIRECTIONS
        self.time_in_current_phase = 0
        self.total_wait_time = 0        # cumulative vehicle-steps waited
        self.total_departed = 0
        self.total_arrived = 0
        self.step_count = 0
        self.switch_penalty_steps = 0    # yellow-time counter (no flow while >0)
        return self._get_state()

    # ------------------------------------------------------------------
    # Core simulation dynamics
    # ------------------------------------------------------------------
    def _arrivals(self):
        for d in DIRECTIONS:
            n_new = self.rng.poisson(self.arrival_rates[d])
            self.queues[d] = min(MAX_QUEUE, self.queues[d] + n_new)
            self.total_arrived += n_new

    def _departures(self):
        """Vehicles in the green-lit direction move through the junction."""
        if self.switch_penalty_steps > 0:
            self.switch_penalty_steps -= 1
            return  # amber/clearance phase, nobody moves

        green_dir = DIRECTIONS[self.current_green]
        n_depart = min(DEPARTURE_RATE, self.queues[green_dir])
        self.queues[green_dir] -= n_depart
        self.total_departed += n_depart

    def _accumulate_wait(self):
        # Every vehicle still queued waits one more step.
        self.total_wait_time += sum(self.queues.values())

    def step(self, action):
        """
        action: index (0-3) of the direction to make GREEN this step.
        Returns: (state, reward, info)
        """
        if action != self.current_green:
            self.current_green = action
            self.time_in_current_phase = 0
            self.switch_penalty_steps = YELLOW_TIME
        else:
            self.time_in_current_phase += 1

        self._arrivals()
        self._departures()
        self._accumulate_wait()
        self.step_count += 1

        # Sum of squares (rather than plain sum) penalises any single queue
        # growing very long much more heavily than the same number of
        # vehicles spread evenly — this pushes the agent to actively
        # balance all four approaches, not just clear whichever is easiest.
        reward = -sum(q ** 2 for q in self.queues.values())
        state = self._get_state()
        info = {
            "queues": dict(self.queues),
            "green": DIRECTIONS[self.current_green],
            "total_wait_time": self.total_wait_time,
            "total_departed": self.total_departed,
            "total_arrived": self.total_arrived,
        }
        return state, reward, info

    # ------------------------------------------------------------------
    def _get_state(self):
        """
        Discretised state for the Q-learning agent:
        (bucket(N), bucket(E), bucket(S), bucket(W), current_green)
        Bucketing keeps the Q-table small enough for a university project
        to train in seconds, without needing deep RL / neural nets.
        """
        def bucket(q):
            if q == 0:
                return 0
            elif q <= 3:
                return 1
            elif q <= 7:
                return 2
            elif q <= 15:
                return 3
            else:
                return 4

        return tuple(bucket(self.queues[d]) for d in DIRECTIONS) + (self.current_green,)

    @property
    def avg_queue_length(self):
        """Average number of vehicles waiting in the system per time-step.
        This is the standard queueing-theory metric and is directly
        comparable across controllers regardless of how many vehicles
        happened to be fully serviced by the end of the episode."""
        if self.step_count == 0:
            return 0.0
        return self.total_wait_time / self.step_count


# ----------------------------------------------------------------------
# Baseline controller: classic fixed-time signal (no AI)
# ----------------------------------------------------------------------
class FixedTimeController:
    """
    Traditional traffic light: cycles N -> E -> S -> W, each direction
    green for a fixed number of steps, regardless of actual traffic.
    This is what most real-world intersections still use today, and is
    the baseline our AI controller is compared against.
    """

    def __init__(self, green_duration=8):
        self.green_duration = green_duration
        self.current_green = 0
        self.timer = 0

    def act(self, state=None):
        action = self.current_green
        self.timer += 1
        if self.timer >= self.green_duration:
            self.timer = 0
            self.current_green = (self.current_green + 1) % len(DIRECTIONS)
        return action

    def reset(self):
        self.current_green = 0
        self.timer = 0
