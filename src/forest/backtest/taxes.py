"""Italian capital gains tax with loss carryforward ("zainetto fiscale").

Each sale with a gain pays `rate` on the gain, after using up past losses still
valid, oldest first. A loss realized in year Y offsets gains until 31 December
of year Y + `carryforward_years`. Losses never offset dividends.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LossCarryforward:
    rate: float
    carryforward_years: int
    losses: list[list] = field(default_factory=list)  # [last valid year, amount left]

    def available(self, year: int) -> float:
        return sum(amount for last, amount in self.losses if last >= year)

    def realize(self, gain: float, year: int) -> float:
        """Record a realized gain (or loss, if negative) and return the tax due on it."""
        self.losses = [entry for entry in self.losses if entry[0] >= year and entry[1] > 0]
        if gain < 0:
            self.losses.append([year + self.carryforward_years, -gain])
            return 0.0
        taxable = gain
        for entry in self.losses:  # oldest first: they expire first
            used = min(entry[1], taxable)
            entry[1] -= used
            taxable -= used
            if taxable == 0:
                break
        return self.rate * taxable

    def tax_if_realized(self, gain: float, year: int) -> float:
        """Tax due if `gain` were realized now, without changing the state."""
        return self.rate * max(0.0, gain - self.available(year))
