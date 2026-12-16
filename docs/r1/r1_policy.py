class Background:
    def __init__(self):
        self.total = 0
        self.spans = {}
        self.cpu = 0
        self.duration = 0

    def assess_sample(self, previous, sample, original):
        reasons = [r for r in original if not r.startswith("busy process ")]
        if not sample["processes"]:
            raise ValueError("empty sample")
        if not previous:
            return reasons
        dt = sample["time"] - previous["time"]
        if not 0 < dt <= 12:
            raise ValueError("invalid sampling interval")
        before = {(p["pid"], p["born"]): p["cpu"] for p in previous["processes"]}
        spans = {}
        cores = 0
        for p in sample["processes"]:
            key = p["pid"], p["born"]
            if key not in before:
                continue
            delta = p["cpu"] - before[key]
            if delta < 0:
                raise ValueError("negative cpu delta")
            cores += delta / dt
            if delta >= dt * 0.5:
                spans[key] = self.spans.get(key, 0) + dt
                if spans[key] >= 60:
                    reasons.append(f"sustained process {key[0]}")
        self.spans = spans
        self.total = self.total + dt if cores >= 1 else 0
        if self.total >= 60:
            reasons.append("sustained background")
        self.cpu += cores * dt
        self.duration += dt
        return reasons
