import math
from collections import defaultdict


class CollisionEngine:

    def __init__(self):

        # -----------------------------------
        # Multi-frame persistence
        # -----------------------------------

        self.collision_history = defaultdict(
            int
        )

        # -----------------------------------
        # Cooldowns
        # -----------------------------------

        self.cooldowns = {}

    # ===================================
    # CENTER DISTANCE
    # ===================================

    def calculate_distance(
        self,
        bbox1,
        bbox2
    ):

        x1, y1, w1, h1 = bbox1

        x2, y2, w2, h2 = bbox2

        c1x = x1 + w1 / 2
        c1y = y1 + h1 / 2

        c2x = x2 + w2 / 2
        c2y = y2 + h2 / 2

        distance = math.sqrt(

            (c1x - c2x) ** 2 +

            (c1y - c2y) ** 2
        )

        return distance

    # ===================================
    # NORMALIZED DISTANCE
    # ===================================

    def normalized_distance(
        self,
        bbox1,
        bbox2
    ):

        distance = self.calculate_distance(
            bbox1,
            bbox2
        )

        _, _, w1, h1 = bbox1

        _, _, w2, h2 = bbox2

        scale = (
            (w1 + h1 + w2 + h2) / 4
        )

        if scale == 0:
            return 999

        return distance / scale

    # ===================================
    # RELATIVE SPEED
    # ===================================

    def relative_speed(
        self,
        v1,
        v2
    ):

        return abs(
            v1["speed"] -
            v2["speed"]
        )

    # ===================================
    # OPPOSITE FLOW
    # ===================================

    def opposite_direction(
        self,
        dir1,
        dir2
    ):

        opposite_pairs = [

            ("LEFT", "RIGHT"),
            ("RIGHT", "LEFT"),

            ("UP", "DOWN"),
            ("DOWN", "UP")
        ]

        return (
            (dir1, dir2)
            in opposite_pairs
        )

    # ===================================
    # PARALLEL FLOW
    # ===================================

    def parallel_flow(
        self,
        v1,
        v2
    ):

        same_direction = (
            v1["direction"] ==
            v2["direction"]
        )

        speed_difference = abs(

            v1["speed"] -
            v2["speed"]
        )

        if (
            same_direction and
            speed_difference < 1.5
        ):

            return True

        return False

    # ===================================
    # APPROACHING LOGIC
    # ===================================

    def approaching(
        self,
        v1,
        v2
    ):

        distance = self.normalized_distance(

            v1["bbox"],
            v2["bbox"]
        )

        if distance < 2.2:
            return True

        return False

    # ===================================
    # MICRO IMPACT
    # ===================================

    def micro_impact(
        self,
        v1,
        v2
    ):

        distance = self.normalized_distance(

            v1["bbox"],
            v2["bbox"]
        )

        relative_speed = self.relative_speed(
            v1,
            v2
        )

        if (
            distance < 1.3 and
            relative_speed > 0.8
        ):

            return True

        return False

    # ===================================
    # REBOUND
    # ===================================

    def rebound_behavior(
        self,
        v1,
        v2
    ):

        if (
            v1["sudden_stop"] and
            v2["sudden_stop"]
        ):

            return True

        return False

    # ===================================
    # COLLISION SCORE
    # ===================================

    def collision_score(
        self,
        v1,
        v2
    ):

        score = 0

        distance = self.normalized_distance(

            v1["bbox"],
            v2["bbox"]
        )

        relative_speed = self.relative_speed(
            v1,
            v2
        )

        approaching = self.approaching(
            v1,
            v2
        )

        opposite = self.opposite_direction(

            v1["direction"],
            v2["direction"]
        )

        parallel = self.parallel_flow(
            v1,
            v2
        )

        sudden_stop = (

            v1["sudden_stop"] or
            v2["sudden_stop"]
        )

        micro_impact = self.micro_impact(
            v1,
            v2
        )

        rebound = self.rebound_behavior(
            v1,
            v2
        )

        # --------------------------------
        # Positive evidence
        # --------------------------------

        if approaching:
            score += 20

        if opposite:
            score += 15

        if sudden_stop:
            score += 35

        if relative_speed > 1.5:
            score += 15

        if distance < 1.5:
            score += 15

        if micro_impact:
            score += 30

        if rebound:
            score += 20

        # --------------------------------
        # False positive suppression
        # --------------------------------

        if parallel:
            score -= 25

        # --------------------------------
        # Clamp
        # --------------------------------

        score = max(
            0,
            min(score, 100)
        )

        return score

    # ===================================
    # MAIN DETECTION
    # ===================================

    def detect_collisions(
        self,
        vehicles
    ):

        confirmed_collisions = []

        for i in range(len(vehicles)):

            for j in range(i + 1, len(vehicles)):

                v1 = vehicles[i]
                v2 = vehicles[j]

                id1 = v1["id"]
                id2 = v2["id"]

                # --------------------------------
                # Skip unstable tracks
                # --------------------------------

                if not v1["valid_motion"]:
                    continue

                if not v2["valid_motion"]:
                    continue

                # --------------------------------
                # Adaptive distance
                # --------------------------------

                norm_distance = \
                    self.normalized_distance(

                        v1["bbox"],
                        v2["bbox"]
                    )

                if norm_distance > 2.8:
                    continue

                # --------------------------------
                # Score
                # --------------------------------

                score = self.collision_score(
                    v1,
                    v2
                )

                # --------------------------------
                # Threshold
                # --------------------------------

                if score < 45:
                    continue

                pair = tuple(
                    sorted([id1, id2])
                )

                # --------------------------------
                # Cooldown
                # --------------------------------

                if pair not in self.cooldowns:

                    self.cooldowns[pair] = 0

                if self.cooldowns[pair] > 0:

                    self.cooldowns[pair] -= 1

                    continue

                # --------------------------------
                # Persistence
                # --------------------------------

                self.collision_history[
                    pair
                ] += 1

                if (
                    self.collision_history[
                        pair
                    ] < 2
                ):

                    continue

                # --------------------------------
                # Confirm
                # --------------------------------

                collision_event = {

                    "vehicle_1": id1,

                    "vehicle_2": id2,

                    "score": score,

                    "normalized_distance":
                        round(
                            norm_distance,
                            2
                        ),

                    "relative_speed":
                        round(
                            self.relative_speed(
                                v1,
                                v2
                            ),
                            2
                        ),

                    "direction_1":
                        v1["direction"],

                    "direction_2":
                        v2["direction"],

                    "sudden_stop":

                        (
                            v1["sudden_stop"]
                            or
                            v2["sudden_stop"]
                        )
                }

                confirmed_collisions.append(
                    collision_event
                )

                print(

                    f"\n🚨 COLLISION DETECTED "

                    f"| {id1} <-> {id2} "

                    f"| Score: {score}"
                )

                # --------------------------------
                # Cooldown reset
                # --------------------------------

                self.cooldowns[
                    pair
                ] = 40

        return confirmed_collisions