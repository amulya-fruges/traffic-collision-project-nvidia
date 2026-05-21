from collections import defaultdict, deque
import math
import numpy as np


class TrajectoryEngine:

    def __init__(self):

        # -----------------------------------
        # Trajectory history
        # -----------------------------------

        self.trajectories = defaultdict(
            lambda: deque(maxlen=60)
        )

        # -----------------------------------
        # Velocity smoothing
        # -----------------------------------

        self.velocity_history = defaultdict(
            lambda: deque(maxlen=15)
        )

        # -----------------------------------
        # Stability tracking
        # -----------------------------------

        self.stability_scores = defaultdict(
            float
        )

    # ===================================
    # BBOX CENTER
    # ===================================

    def get_center(
        self,
        bbox
    ):

        left, top, width, height = bbox

        center_x = int(
            left + width / 2
        )

        center_y = int(
            top + height / 2
        )

        return (
            center_x,
            center_y
        )

    # ===================================
    # UPDATE TRAJECTORY
    # ===================================

    def update(
        self,
        tracker_id,
        bbox
    ):

        center = self.get_center(
            bbox
        )

        self.trajectories[
            tracker_id
        ].append(center)

        # Update stability
        self.update_stability(
            tracker_id
        )

    # ===================================
    # GET TRAJECTORY
    # ===================================

    def get_trajectory(
        self,
        tracker_id
    ):

        return list(
            self.trajectories[
                tracker_id
            ]
        )

    # ===================================
    # TRACK AGE
    # ===================================

    def get_track_age(
        self,
        tracker_id
    ):

        return len(
            self.trajectories[
                tracker_id
            ]
        )

    # ===================================
    # MOTION VECTOR
    # ===================================

    def get_motion_vector(
        self,
        tracker_id
    ):

        trajectory = self.get_trajectory(
            tracker_id
        )

        if len(trajectory) < 10:

            return (
                0,
                0
            )

        x1, y1 = trajectory[-10]

        x2, y2 = trajectory[-1]

        dx = x2 - x1
        dy = y2 - y1

        return (
            dx,
            dy
        )

    # ===================================
    # VECTOR MAGNITUDE
    # ===================================

    def vector_magnitude(
        self,
        vector
    ):

        dx, dy = vector

        return math.sqrt(
            dx ** 2 +
            dy ** 2
        )

    # ===================================
    # EMA SPEED ESTIMATION
    # ===================================

    def estimate_speed(
        self,
        tracker_id
    ):

        trajectory = self.get_trajectory(
            tracker_id
        )

        if len(trajectory) < 8:
            return 0

        speeds = []

        for i in range(
            len(trajectory) - 6,
            len(trajectory) - 1
        ):

            x1, y1 = trajectory[i]

            x2, y2 = trajectory[i + 1]

            distance = math.sqrt(

                (x2 - x1) ** 2 +

                (y2 - y1) ** 2
            )

            # Reject tracking spikes
            if distance > 50:
                continue

            speeds.append(distance)

        if len(speeds) == 0:
            return 0

        raw_speed = np.mean(
            speeds
        )

        # EMA smoothing
        velocity_buffer = \
            self.velocity_history[
                tracker_id
            ]

        velocity_buffer.append(
            raw_speed
        )

        alpha = 0.35

        ema_speed = velocity_buffer[0]

        for speed in velocity_buffer:

            ema_speed = (
                alpha * speed
                +
                (1 - alpha)
                * ema_speed
            )

        # Clamp unrealistic motion
        ema_speed = min(
            ema_speed,
            35
        )

        return round(
            ema_speed,
            2
        )

    # ===================================
    # ACCELERATION
    # ===================================

    def estimate_acceleration(
        self,
        tracker_id
    ):

        velocity_buffer = \
            self.velocity_history[
                tracker_id
            ]

        if len(velocity_buffer) < 6:
            return 0

        old_avg = np.mean(
            list(velocity_buffer)[:3]
        )

        new_avg = np.mean(
            list(velocity_buffer)[-3:]
        )

        acceleration = (
            new_avg - old_avg
        )

        return round(
            acceleration,
            2
        )

    # ===================================
    # DIRECTION ESTIMATION
    # ===================================

    def get_direction(
        self,
        tracker_id
    ):

        vector = self.get_motion_vector(
            tracker_id
        )

        dx, dy = vector

        magnitude = self.vector_magnitude(
            vector
        )

        if magnitude < 12:
            return "STATIONARY"

        angle = math.degrees(
            math.atan2(dy, dx)
        )

        # Normalize angle
        if angle < 0:
            angle += 360

        if (
            angle >= 315 or
            angle < 45
        ):

            return "RIGHT"

        elif (
            angle >= 45 and
            angle < 135
        ):

            return "DOWN"

        elif (
            angle >= 135 and
            angle < 225
        ):

            return "LEFT"

        else:

            return "UP"

    # ===================================
    # TRACK STABILITY
    # ===================================

    def update_stability(
        self,
        tracker_id
    ):

        trajectory = self.get_trajectory(
            tracker_id
        )

        if len(trajectory) < 12:

            self.stability_scores[
                tracker_id
            ] = 0

            return

        jitter_values = []

        for i in range(
            1,
            len(trajectory)
        ):

            x1, y1 = trajectory[i - 1]

            x2, y2 = trajectory[i]

            movement = math.sqrt(

                (x2 - x1) ** 2 +

                (y2 - y1) ** 2
            )

            jitter_values.append(
                movement
            )

        std_dev = np.std(
            jitter_values
        )

        stability = max(
            0,
            100 - std_dev * 8
        )

        self.stability_scores[
            tracker_id
        ] = stability

    # ===================================
    # GET STABILITY SCORE
    # ===================================

    def get_stability_score(
        self,
        tracker_id
    ):

        return round(

            self.stability_scores[
                tracker_id
            ],

            2
        )

    # ===================================
    # VALID MOTION
    # ===================================

    def is_valid_motion(
        self,
        tracker_id
    ):

        age = self.get_track_age(
            tracker_id
        )

        if age < 15:
            return False

        speed = self.estimate_speed(
            tracker_id
        )

        stability = \
            self.get_stability_score(
                tracker_id
            )

        if speed < 0.5:
            return False

        if stability < 45:
            return False

        return True

    # ===================================
    # SUDDEN STOP
    # ===================================

    def sudden_stop(
        self,
        tracker_id
    ):

        velocity_buffer = \
            self.velocity_history[
                tracker_id
            ]

        if len(velocity_buffer) < 8:
            return False

        old_avg = np.mean(
            list(velocity_buffer)[:4]
        )

        recent_avg = np.mean(
            list(velocity_buffer)[-3:]
        )

        if (
            old_avg > 10 and
            recent_avg < 3 and
            (old_avg - recent_avg) > 6
        ):

            return True

        return False

    # ===================================
    # MOTION CONSISTENCY
    # ===================================

    def motion_consistency(
        self,
        tracker_id
    ):

        trajectory = self.get_trajectory(
            tracker_id
        )

        if len(trajectory) < 12:
            return 0

        directions = []

        for i in range(
            1,
            len(trajectory)
        ):

            x1, y1 = trajectory[i - 1]

            x2, y2 = trajectory[i]

            dx = x2 - x1
            dy = y2 - y1

            angle = math.atan2(
                dy,
                dx
            )

            directions.append(
                angle
            )

        std_angle = np.std(
            directions
        )

        consistency = max(
            0,
            100 - std_angle * 100
        )

        return round(
            consistency,
            2
        )