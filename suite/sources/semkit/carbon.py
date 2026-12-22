"""Check C candidates against the original (possibly balanced) 8-bit ROI.

All distances are relative to the two darker phase anchors. We estimate
spatial support for a dark pit, not its chemical identity. Pixels in the Si
interval, the two automatic cuts and the input arrays are never changed.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def _ramp(value, start, width):
    return max(0.0, min(1.0, (value - start) / width))


def _sum(a, width):
    return cv2.boxFilter(a, -1, (width, width), normalize=False)


@dataclass(frozen=True)
class CarbonProbe:
    dark: float | None
    middle: float
    sigma: float
    offset: float
    low: int
    high: int

    @property
    def gap(self):
        if self.dark is None:
            raise ValueError("암부 피크가 없는 경우 절대 신호를 사용해야 합니다.")
        return self.middle - self.dark

    @property
    def noise(self):
        return max(0.10, self.sigma / self.gap)

    @property
    def depth(self):
        return (self.middle - self.offset - self.low + 0.5) / self.gap

    @classmethod
    def create(cls, refs, sigma, offset, bounds):
        if not refs or refs[0] is None or not bounds or bounds[0] < 1:
            return
        q = cls(float(refs[0]), float(refs[1]), float(sigma), float(offset), *map(int, bounds))
        if q.gap >= max(15.0, 2.95 * q.sigma) and 0.08 < q.depth < 0.97:
            return q


def _contour(a, fine, broad, n):
    """Loose test along a resolved edge. Detached spots need stronger support."""
    near = cv2.dilate(broad, np.ones((3, 3), np.uint8))
    profile = 0.52 * fine + 0.48 * broad
    keep = (
        ((profile > 0.44) & (a > 0.07))
        | ((a > 0.65) & (n >= 4) & (fine > 0.34))
        | ((fine > 0.49) & (a > 0.25))
    )
    keep |= (near > 0.57) & ((profile > 0.285) | (a > 0.38))
    add = ((profile > 0.51) & (a > 0.14)) | ((fine > 0.515) & (broad > 0.37) & (n >= 4) & (a > 0.32))
    add |= (near > 0.60) & (fine > 0.43) & (a > 0.41)
    return keep, add


def _spot_features(a, fine, broad, n, noise):
    """Look for a dark minimum surrounded by SiC, outside large dark interiors."""
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    axial = 0.25 * (cv2.filter2D(a, -1, cross) - a)
    ring = (_sum(a, 7) - _sum(a, 5)) / 24.0
    center = (fine == cv2.dilate(fine, cross)) & (fine < 0.8) & (fine > max(1.55 * noise, 0.315))
    center &= (fine - np.maximum(ring, 0) > 0.28) & (ring > -0.18) & (broad > 0.19) & (broad < 0.50)
    center &= (n >= 4) & (a > max(0.40, 1.1 * noise)) & (axial > 0.26)
    center[:3] = center[-3:] = False
    center[:, :3] = center[:, -3:] = False
    strong = center & (fine > 0.43) & (a > 0.56) & (axial > 0.38)
    neighbors = _sum(a, 3) - a
    impulse = (a >= max(0.50, 2.6 * noise)) & (neighbors < 1.55) & (neighbors > -0.9)
    impulse &= (fine > 0.12) & (ring > -0.25) & (ring < 0.24)
    impulse[:3] = impulse[-3:] = False
    impulse[:, :3] = impulse[:, -3:] = False
    return center, strong, impulse, axial


def _support(probe, counts, pixels):
    """Empirical support ramps, never an expected fraction or a file-specific rule.

    The two small-spot paths are disabled unless there are well resolved C
    interiors, repeated local minima, and a substantial unresolved population.
    """
    prior, inside, cores, peaks, strong, dots, clear = counts
    if prior < 30 or inside < 30 or 2 * cores <= inside:
        return 0.0, 0.0
    broad = (
        _ramp(inside / prior, 0.235, 0.115)
        * _ramp(strong / prior, 0.08, 0.065)
        * _ramp(peaks / prior, 0.13, 0.14)
        * min(1.0, strong / 60)
        * _ramp(clear / max(1, strong), 0.29, 0.21)
    )
    single = min(
        _ramp(dots / prior, 0.88, 0.60),
        _ramp(dots / pixels, 0.005, 0.004),
        _ramp(inside / prior, 0.34, 0.14),
        _ramp(probe.depth, 0.58, 0.13),
    )
    return broad, single


def _small(probe, features, a, fine, broad, n, support):
    gain, single = support
    center, _, impulse, axial = features
    selected = np.zeros(a.shape, bool)
    if gain > 0:
        lack = 1.0 - gain
        seed = center & (fine > 0.315 + lack * 0.27) & (broad > 0.19 + lack * 0.16)
        arms = cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0
        selected |= seed | (
            arms & (fine > 0.22 + 0.20 * lack) & (a > 0.22 + 0.22 * lack) & (n >= 3) & (axial > 0.115)
        )
    if single > 0:
        selected |= impulse & (a > max(0.50, 2.6 * probe.noise) + 0.46 * (1.0 - single))
    return selected


def _render(output, original, a, fine, broad, take, probe):
    """Preserve within-class contrast at changed locations. Do not edit the input."""
    lo, hi = probe.low, probe.high
    removed = (original < lo) & ~take
    added = take & (original >= lo) & (original < hi)
    down = int(np.count_nonzero(added))
    up = int(np.count_nonzero(removed))
    if up:
        # Map the measured lack of support to the SiC side of the same cut.
        level = 0.5 * (fine[removed] + broad[removed])
        light = np.clip(1.0 - level / 0.49, 0, 1)
        values = lo - 0.5 + light * (probe.middle - probe.offset - lo + 0.5)
        output[removed] = np.clip(np.rint(values), lo, hi - 1).astype("B")
    if down:
        level = np.maximum(fine[added], 0.70 * a[added] + 0.30 * fine[added])
        depth = np.clip((level - 0.26) / 0.74, 0, 1)
        values = lo - 0.5 - depth * (lo - 0.5 - probe.dark + probe.offset)
        output[added] = np.clip(np.rint(values), 0, lo - 1).astype("B")
    return down, up


def _blocks(shape, step):
    h, w = shape
    # Five pixels for the broad filter, one for each neighbour operation.
    for y in range(0, h, step):
        for x in range(0, w, step):
            i, j = max(0, y - 9), max(0, x - 9)
            yield (
                np.s_[i : y + step + 9, j : x + step + 9],
                np.s_[y - i : y - i + step, x - j : x - j + step],
                np.s_[y : y + step, x : x + step],
            )


def _faint_features(raw, prior, probe):
    """No reliable dark anchor. Use signal in units of the measured noise.

    The central pixel is omitted from both neighbour votes. An impulse
    alone cannot qualify a new spot. A local peak gates growth at edges.
    """
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    a = (probe.middle - raw.astype(np.float32)) / probe.sigma
    fine = cv2.GaussianBlur(a, (7, 7), 0.75)
    broad = cv2.GaussianBlur(a, (11, 11), 1.2)
    axial = (cv2.filter2D(a, -1, cross) - a) * 0.25
    count = _sum(np.uint8(a > 0.95), 3)
    neighbors = 0.125 * (_sum(a, 3) - a)
    near = cv2.dilate(fine, cross)
    peak = cv2.dilate(fine, np.ones((5, 5), np.uint8))
    keep = (fine > 1.54) & (broad > 0.87) & (neighbors > 0.65) & (count >= 4)
    keep |= (near > 2.45) & (a > 0.92) & (neighbors > 0.69)
    keep |= (broad > 1.6) & (a > 0.33)
    keep &= (a > 1.22) | (fine > peak * 0.53)
    keep &= (peak > 2.12) | (broad > 1.22)
    keep &= (broad > 1.02) | (a > 1.70)
    add = (fine > 2.21) & (neighbors > 1.1) & (broad > 1.05)
    add |= (near > 2.70) & (fine > 1.38) & (axial > 0.95) & (a > 2.05)
    add &= (count >= 4) & (a > np.maximum(1.95, peak * 0.51)) & (fine > peak * 0.39)
    return (prior & keep) | add, a, fine


def _faint_check(raw, image, probe, check, step):
    """Apply only to a sparse lower tail, never extrapolate a C peak.

    Convert supported pixels back to display intensities using the measured
    contrast in the input. Keep both class boundaries and every Si pixel.
    """
    lo, hi = probe.low, probe.high
    count = cv2.countNonZero(cv2.compare(image, lo, cv2.CMP_LT))
    if count == 0 or 200 * count > image.size:
        return image, 0, 0
    added = removed = touching = 0
    out = image.copy()
    for tile, valid, block in _blocks(raw.shape, step):
        check()
        take, a, fine = _faint_features(raw[tile], image[tile] < lo, probe)
        before = image[block]
        use = take[valid]
        add = use & (before >= lo) & (before < hi)
        remove = (~use) & (before < lo)
        adjacent = cv2.dilate(np.uint8(image[tile] < lo), np.ones((3, 3), np.uint8))
        touching += int(np.count_nonzero(add & adjacent[valid]))
        added += int(np.count_nonzero(add))
        removed += int(np.count_nonzero(remove))
        target = out[block]
        center = probe.middle - probe.offset
        relative = 0.6 * a[valid][add] + 0.4 * fine[valid][add]
        target[add] = np.clip(np.rint(center - relative * probe.sigma), 0, lo - 1).astype(np.uint8)
        target[remove] = np.clip(np.rint(center - fine[valid][remove] * probe.sigma), lo, hi - 1).astype(
            np.uint8
        )
    # A widespread mismatch is not evidence of isolated inclusions.
    if 500 * added > image.size or (added > 0.35 * count and 10 * touching < 7 * added):
        return image, 0, 0
    return out if added + removed else image, added, removed


def verify_carbon(raw, image, probe, check, *, step=1280):
    """Estimate field support once. Larger frames are re-read in bounded tiles."""
    if probe is None or min(raw.shape) < 96:
        return image, 0, 0
    check()
    if probe.dark is None:
        return _faint_check(raw, image, probe, check, step)
    dark = cv2.compare(image, probe.low, cv2.CMP_LT)
    count = cv2.countNonZero(dark)
    if count < 30:
        return image, 0, 0
    inside = cv2.erode(dark, np.ones((3, 3), np.uint8))
    area = cv2.countNonZero(inside)
    del dark
    possible = area >= 30 and area / count > 0.235
    counts = [count, area, 0, 0, 0, 0, 0]
    single_block = max(raw.shape) <= step
    output = image.copy()
    added = removed = 0
    # A large frame with active spot detection needs a statistics pass
    # and a rendering pass. Other frames can be rendered immediately.
    stages = ("count", "apply") if possible and not single_block else ("both",)
    for stage in stages:
        for tile, valid, block in _blocks(raw.shape, step):
            check()
            a = (probe.middle - raw[tile].astype("f")) / probe.gap
            fine = cv2.GaussianBlur(a, (7, 7), 0.75)
            broad = cv2.GaussianBlur(a, (11, 11), 1.2)
            n = _sum(np.uint8(a > 0.26), 3)
            features = None
            if possible:
                features = _spot_features(a, fine, broad, n, probe.noise)
                if stage != "apply":
                    counts[2] += int(
                        np.count_nonzero(((inside[tile] != 0) & (fine > 0.79) & (fine < 1.20))[valid])
                    )
                    for index, mask in enumerate(features[:3], 3):
                        counts[index] += int(np.count_nonzero(mask[valid]))
                    # Count compact minima well above the local noise floor.
                    clear = features[1] & (fine > max(0.50, 2.25 * probe.noise))
                    counts[6] += int(np.count_nonzero(clear[valid]))
                    if stage == "count":
                        continue
            check()
            keep, add = _contour(a, fine, broad, n)
            # At the interface with bright Si the wider Gaussian contains
            # bright pixels. A deep filtered signal with neighboring support
            # still indicates a possible narrow C inclusion.
            if area < 0.50 * count:
                deep = image[tile] < probe.middle - probe.offset - 0.60 * probe.gap
                keep |= deep & (n >= 3) & ((broad < 0.25) | (a > max(0.55, 2.5 * probe.noise)))
                keep |= (n >= 4) & (a > 0.42) & (broad < 0.19)
            # As separation deteriorates, demand a deeper minimum before
            # growing beyond a conservative cut. Respect very sparse tails.
            if probe.noise > 0.18 or 500 * count < image.size:
                required = max(0.42, min(0.84 * probe.depth, 0.80))
                add &= (fine > required) & (a > 0.31) & (broad > 0.30)
            if probe.noise > 0.20 and area < 0.50 * count:
                add &= (image[tile] < probe.middle - probe.offset - 0.51 * probe.gap) | (fine > 0.62)
            if 500 * count < image.size:
                # With little evidence, only extend an existing dark core.
                adjacent = _sum(np.uint8(image[tile] < probe.low), 3)
                add &= (adjacent >= 2) & (broad > 0.44) & (fine > max(0.5, 0.88 * probe.depth))
                keep &= (broad > 0.345) | ((fine > 0.49) & (n >= 5)) | ((a > 0.66) & (n >= 4))
            take = ((image[tile] < probe.low) & keep) | add
            if possible and features is not None:
                gains = _support(probe, counts, image.size)
                if any(gains):
                    take |= _small(probe, features, a, fine, broad, n, gains)
            down, up = _render(
                output[block], image[block], a[valid], fine[valid], broad[valid], take[valid], probe
            )
            added += down
            removed += up
    # Reject a disproportionate expansion in isolated noise. A population
    # of well-supported tiny objects can legitimately exceed the old area.
    if (
        added > count * 0.25
        and count < 0.01 * image.size
        and not (possible and any(_support(probe, counts, image.size)))
    ):
        return image, 0, 0
    return output if added + removed else image, added, removed
