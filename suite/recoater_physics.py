"""Single-pass, unit-width, fixed-gap recoating model. Coefficients are illustrative.

Coordinates follow the working rollers; distances are mm, speeds mm/s, density
g/cm³ and normal pressure kPa. Keep the mass ledger in loose-equivalent mm²
and track physical heights separately through the two roller contacts.
"""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
import math

from recoater_aor import (
    _checked_input, _checked_scale, _number, event_starts,
)


@dataclass(frozen=True)
class Physics:
    efficiency_pct: float = 45.0   # reference at 60 rpm, 2 mm
    rpm_power: float = 1.0
    gap_power: float = 1.0
    spread_rpm: float = -60.0     # minus = counter-rotation
    compact_rpm: float = 60.0     # plus = rotation in rolling direction
    density_limit: float = 2.30
    half_pressure: float = 40.0   # kPa for half the remaining density gain
    mobility: float = 2.0         # mm² / (s kPa) for a stationary contact surface
    rebound_pct: float = 12.0     # fraction of density gain lost on unloading
    friction: float = 0.30        # slip response of pile slope and transport
    exchange_length: float = 5.0  # mm, decay distance for entrained pile mass

    def validate(self, loose, spread_on):
        for v, label in ((self.efficiency_pct, '피더 기준 효율'), (self.density_limit, '가압 한계밀도'),
                         (self.half_pressure, '반포화 압력'), (self.mobility, '유동 계수'),
                         (self.exchange_length, '더미 교환 길이')):
            _checked_input(v, label)
        if self.density_limit < loose:
            raise ValueError('가압 한계밀도는 겉보기 밀도 이상이어야 합니다.')
        if self.efficiency_pct > 100 or not 0 <= _number(self.rebound_pct) <= 100:
            raise ValueError('기준 효율과 회복률은 100% 이하로 설정하세요. 회복률은 0% 이상입니다.')
        if not 0 <= _number(self.friction) <= 2:
            raise ValueError('미끄럼 계수는 0~2로 설정하세요.')
        if any(not 0 < _number(k) <= 3 for k in (self.rpm_power, self.gap_power)):
            raise ValueError('유량 보정 지수는 0 초과 3 이하로 설정하세요.')
        if not math.isfinite(_number(self.compact_rpm)) or (
                spread_on and not math.isfinite(_number(self.spread_rpm))):
            raise ValueError('작업 롤러 RPM을 확인하세요.')

    def thickness(self, diameter, rpm, gap, speed):
        """Separable metering curve, no static leakage. Mean supply, not setpoint."""
        if not rpm or not gap:
            return 0.0
        sweep = math.pi * diameter * 2.0 * self.efficiency_pct / 100
        flux = sweep * (rpm / 60) ** self.rpm_power * (gap / 2) ** self.gap_power
        return _checked_scale(flux / speed, positive=True)


@dataclass(frozen=True, slots=True)
class Roller:
    gap: float
    slip: float
    slope: float
    diversion: float  # loose thickness diverted per kPa
    exchange: float

    @property
    def angle(self):
        return math.degrees(math.atan(self.slope))


def roller(cfg, diameter, rpm, speed, gap, static_slope):
    """Signed lower surface speed in travel coordinates relative to resting bed.

    Quasi-steady friction closure: bounded signed Froude response. Counter-
    rotation pushes more material ahead. This is a calibration law, not DEM.
    """
    if diameter <= 0 or gap <= 0:
        raise ValueError('물리 예측은 양수인 롤러 지름과 간극이 필요합니다.')
    slip = _checked_scale(speed - math.pi * diameter * rpm / 60)
    drag = math.exp(cfg.friction * math.tanh(slip / math.sqrt(9810.0 * diameter)))
    return Roller(gap, slip, _checked_scale(static_slope * drag, positive=True),
                  _checked_scale(cfg.mobility * drag / speed, positive=True),
                  _checked_scale(cfg.exchange_length * drag, positive=True))


@dataclass(frozen=True, slots=True)
class Layer:
    equivalent: float
    height: float
    pressure: float

    def density(self, loose):
        return loose * self.equivalent / self.height if self.height > 0 else None


def nip(incoming, stock, dx, roll, cfg, limit_ratio):
    """Conservative moving control volume with finite pile re-entrainment.

    Stock is loose powder. Incoming retains any prior compaction. A nip can
    only produce pressure when the mixed free surface reaches the roller.
    """
    # Exchange a fraction of the leading pile per mm, not once per grid cell.
    length = roll.exchange + math.sqrt(2 * stock / roll.slope)
    returned = stock * -math.expm1(-dx / length)
    extra = returned / dx
    volume = incoming.height + extra
    mass = incoming.equivalent + extra
    if volume <= roll.gap or math.isclose(volume, roll.gap, rel_tol=1e-11, abs_tol=1e-13):
        return Layer(mass, volume, 0.0), stock - returned

    ratio = mass / volume
    # Solve m = gap*(r + (rmax-r)*z/(1+z)) + K*Pc*z, z=p/Pc.
    # The positive root is unique. Use the conjugate near zero pressure.
    excess = (volume - roll.gap) * ratio
    a = _checked_scale(roll.diversion * cfg.half_pressure, positive=True)
    b = a + roll.gap * max(0.0, limit_ratio - ratio) - excess
    disc = math.hypot(b, 2 * math.sqrt(a) * math.sqrt(excess))
    z = 2 * excess / (b + disc) if b >= 0 else (disc - b) / (2 * a)
    pressure = _checked_scale(cfg.half_pressure * z, positive=True)
    gain = max(0.0, limit_ratio - ratio) * (z / (1 + z))
    retained = min(mass, roll.gap * (ratio + gain))
    if not math.isclose(retained + roll.diversion * pressure, mass, rel_tol=1e-10):
        raise ValueError('롤러 접촉 계산이 불안정합니다. 간극과 물성값을 확인하세요.')
    recovered = retained / (ratio + (1 - cfg.rebound_pct / 100) * gain)
    return Layer(retained, recovered, pressure), stock - returned + (mass - retained) * dx


@dataclass(frozen=True, slots=True)
class Section:
    passed: Layer
    formed: Layer


@dataclass(frozen=True, slots=True)
class _Inventory:
    raw: float = 0.0
    passed: float = 0.0
    formed: float = 0.0
    spread_pile: float = 0.0
    compact_pile: float = 0.0
    overflow: float = 0.0


@dataclass(frozen=True, slots=True)
class BedState(_Inventory):
    pass_height: float = 0.0
    formed_height: float = 0.0


@dataclass(frozen=True)
class PhysicalHistory:
    positions: tuple[float, ...]
    sections: tuple[Section, ...] = field(repr=False)
    ledger: tuple[_Inventory, ...] = field(repr=False)
    areas: tuple[tuple[float, float], ...] = field(repr=False)
    compact: Roller
    spread: Roller | None
    contact_x: float
    max_spread: float
    max_compact: float
    loose: float
    _step: Callable[[_Inventory, float, float], tuple[_Inventory, Section]] = field(repr=False, compare=False)

    @property
    def average_density(self):
        area = self.areas[-1][1]
        return self.loose * self.ledger[-1].formed / area if area else None

    def first_pressure(self, *, spreader=False):
        for x, cell in zip(self.positions, self.sections):
            if (cell.passed if spreader else cell.formed).pressure > 0:
                return x
        return None

    def index(self, x):
        return bisect_right(self.positions, x, lo=1, hi=len(self.positions)-1) - 1

    def at(self, x):
        i = self.index(x)
        left, right = self.positions[i:i+2]
        acc = self.ledger[i]
        if x >= right:
            acc = self.ledger[i+1]
        elif x > left:
            acc, _ = self._step(acc, x-left, x)
        s = self.sections[i]
        return BedState(acc.raw, acc.passed, acc.formed, acc.spread_pile, acc.compact_pile,
                        acc.overflow, s.passed.height, s.formed.height)

    def height_at(self, x, key):
        return getattr(self.sections[self.index(x)], key).height

    def area_at(self, x, key):
        """Physical height integral for zoomed-out screen columns."""
        i = self.index(x)
        return (self.areas[i][int(key == 'formed')] +
                (x - self.positions[i]) * getattr(self.sections[i], key).height)

    def pile_area_at(self, x, *, spreader):
        state = self.at(x)
        return state.spread_pile if spreader else state.compact_pile


def _grid(run, length, reverse_feed, release_tau, entry_phase, refinement):
    """Resolve both the mixing distance and short release peaks, in travel order."""
    cycles = _checked_scale(length / run.pitch)
    count = max(1024, math.ceil(min(16384, max(length * 8, cycles * 64)))) * refinement
    limit = 32768 * refinement
    error = '토출 파형을 분해하기에 격자가 부족합니다. 베드 길이와 방출 시간상수를 확인하세요.'
    pulsed = run.mean > 0 and run.wave.min != run.wave.max
    if pulsed and count < 8 * cycles:
        raise ValueError(error)
    extra = []
    if pulsed:
        width = _checked_scale(release_tau * run.speed, positive=True)
        step = width / (4 * refinement)
        # Resolve 16 time constants after each release, including the tail
        # of the event before entering the bed. Avoid tiny round-off cells.
        if step < length / count:
            if step < length * 1e-10:
                raise ValueError(error)
            if length / step < min(limit, count + (cycles + 2) * 64 * refinement):
                count = math.ceil(length / step)
            else:
                for cycle in event_starts(run.wave, entry_phase, -16 * width / run.pitch, cycles):
                    start = cycle * run.pitch
                    if start > length or start + 16 * width < 0:
                        continue
                    for i in range(64 * refinement + 1):
                        x = start + i * step
                        if 0 < x < length:
                            extra.append(length - x if reverse_feed else x)
                    if count + len(extra) > limit:
                        raise ValueError(error)
    if not extra:
        return tuple(length * (i / count) for i in range(count+1))
    extra.extend(length * (i / count) for i in range(1, count))
    positions = [0.]
    tol = length * 1e-12
    for x in sorted(extra):
        if positions[-1] + tol < x < length - tol:
            positions.append(x)
    return (*positions, length)


def solve_bed(run, cfg, length, loose, compact, spread, capacity, reverse_feed, *,
              release_tau, entry_phase, refinement=1):
    """Conservative spatial sweep, using actual integrated delivery in each cell."""
    pos = _grid(run, length, reverse_feed, release_tau, entry_phase, refinement)
    limit = _checked_scale(cfg.density_limit / loose, positive=True)
    total = _checked_scale(run.area_at(length))

    def step(prev, dx, x):
        raw = total - run.area_at(length-x) if reverse_feed else run.area_at(x)
        height = max(0., raw - prev.raw) / dx
        fed = Layer(height, height, 0.)
        if spread is None:
            passed, front = fed, 0.
        else:
            passed, front = nip(fed, prev.spread_pile, dx, spread, cfg, limit)
        formed, back = nip(passed, prev.compact_pile, dx, compact, cfg, limit)
        acc = _Inventory(raw, prev.passed + dx * passed.equivalent,
                         prev.formed + dx * formed.equivalent, front, min(back, capacity),
                         prev.overflow + max(0., back - capacity))
        return acc, Section(passed, formed)

    ledger = [_Inventory()]
    cells = []
    areas = [(0., 0.)]
    contact = math.inf
    for left, right in zip(pos, pos[1:]):
        dx = right - left
        if dx <= 0:
            raise ValueError('물리 예측 격자 길이를 확인하세요.')
        acc, cell = step(ledger[-1], dx, right)
        if not math.isfinite(contact) and math.isfinite(capacity) and (
                acc.compact_pile >= capacity > 0 or acc.overflow > 0):
            contact = right
        ledger.append(acc)
        cells.append(cell)
        a, b = areas[-1]
        areas.append((a + dx * cell.passed.height, b + dx * cell.formed.height))
    residual = total - acc.formed - acc.spread_pile - acc.compact_pile - acc.overflow
    if not math.isfinite(residual) or abs(residual) > 1e-9 * max(1., total):
        raise ValueError('분말 수지 오차가 큽니다. 입력 범위를 확인하세요.')
    return PhysicalHistory(pos, tuple(cells), tuple(ledger), tuple(areas), compact, spread,
                           contact, max(r.spread_pile for r in ledger),
                           max(r.compact_pile for r in ledger), loose, step)
