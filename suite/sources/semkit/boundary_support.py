"""Cross-check disputed automatic cuts in the balanced source, before restoration.

Neither a target area fraction nor a file name or nominal magnification is
used. All selected-image cuts use the first bin of the next class. The source
and the selected image may have different zero levels.
"""

from __future__ import annotations

import cv2
import numpy as np

from semkit.evidence import measure_peaks


def tile_parity(length):
    # Symmetric tiles keep both partitions unchanged by a reflection.
    axis = np.arange(length, dtype=np.int32)
    return (np.minimum(axis, length - 1 - axis) // 48) & 1


def _band_counts(raw, selected, old, target, center, span, check, *, dark):
    """Count support for crossing each intervening bin, separately in two partitions."""
    left, right = sorted((old, target))
    # Increasing either cut relabels the disputed band towards lower levels.
    sign = -1 if target > old else 1
    height, width = raw.shape
    rows, cols = tile_parity(height), tile_parity(width)
    size = right - left
    totals = np.zeros(2 * size, np.int64)
    support = np.zeros_like(totals)
    # Bound temporary arrays even for a nearly flat field. Halo equals the
    # radius of the larger kernel, so internal block edges are not reflected.
    block, halo = 512, 5
    for y in range(0, height, block):
        for x in range(0, width, block):
            check()
            z = selected[y : y + block, x : x + block]
            mask = cv2.inRange(z, left, right - 1)
            if not cv2.countNonZero(mask):
                continue
            i, j = np.nonzero(mask)
            bins = z[i, j].astype(np.int32) - left
            if sign > 0:
                bins = size - 1 - bins
            bins += (rows[y + i] ^ cols[x + j]) * size
            totals += np.bincount(bins, minlength=2 * size)

            y0, x0 = max(y - halo, 0), max(x - halo, 0)
            tile = raw[y0 : y + block + halo, x0 : x + block + halo].astype(np.float32)
            i += y - y0
            j += x - x0
            fine = cv2.GaussianBlur(tile, (7, 7), 0.85)[i, j]
            broad = cv2.GaussianBlur(tile, (11, 11), 1.30)[i, j]
            # The broader footprint may dilute a narrow inclusion. It must
            # not contradict the sign of the finer signal by more than 8%.
            agrees = ((fine - center) * sign > (0.02 * span if dark else 0)) & (
                (broad - center) * sign > -0.08 * span
            )
            if dark:
                # A three-pixel inclusion can be diluted in both smooths.
                # Count distinct axial neighbours only, including on the ROI edge.
                sites = np.uint8(tile < center + 0.10 * span)
                cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
                count = cv2.filter2D(sites, -1, cross, borderType=cv2.BORDER_CONSTANT)
                core = np.uint8((count >= 3) & (tile < center - 0.05 * span))
                near_core = cv2.dilate(core, cross)[i, j] != 0
                supported = (
                    near_core
                    & (tile[i, j] < center)
                    & (fine < center + 0.20 * span)
                    & (broad < center + 0.35 * span)
                )
                if sign < 0:
                    agrees |= supported
                else:
                    agrees &= ~supported
            support += np.bincount(bins[agrees], minlength=2 * size)
    return totals.reshape(2, size), support.reshape(2, size)


def dark_cut(raw, selected, cut, refs, offset, sigma, check):
    """Limit false C on the SiC shoulder or recover supported missed dark interiors."""
    c, mid, _ = refs
    span = mid - c
    if span < max(18, 3 * sigma) or min(raw.shape) < 128:
        return cut
    position = (cut + offset - 0.5 - c) / span
    if 0.30 <= position <= 0.60:
        return cut
    center = (mid + c) / 2
    # When the middle mode has been split, search down to the edge of
    # the core, stopping where source support for removing pixels runs out.
    # A low cut can only move towards (never beyond) the mid-point.
    end = c + 0.30 * span if position > 0.60 else center
    target = int(np.floor(end)) + 1 - offset
    if target < 1 or abs(target - cut) < 3:
        return cut
    check()
    already = cv2.countNonZero(cv2.compare(selected, cut, cv2.CMP_LT))
    if not already:
        return cut
    left, right = sorted((cut, target))
    disputed = cv2.countNonZero(cv2.inRange(selected, left, right - 1))
    # A few blurred pixels around genuine inclusions are not evidence of a
    # split middle mode. Insist on a substantial unsupported tail to shrink it.
    if target < cut and disputed < max(0.005 * raw.size, 0.20 * already):
        return cut
    if disputed < max(64, 0.001 * raw.size):
        return cut
    counts, votes = _band_counts(raw, selected, cut, target, center, span, check, dark=True)
    if min(counts.sum(axis=1)) < 0.20 * disputed:
        return cut
    # Penalize contradictory votes more heavily (7:5). Both fits must show
    # positive gain over keeping the cut. Use only their shared prefix.
    gain = (12 * votes - 7 * counts).cumsum(axis=1)
    peaks = gain.argmax(axis=1)
    if abs(int(peaks[0]) - int(peaks[1])) > max(3, 0.12 * span):
        return cut
    step = int(min(peaks)) + 1
    moved = counts[:, :step].sum(axis=1)
    if step < 2 or min(moved) < max(25, raw.size * 0.00025):
        return cut
    if target < cut and moved.sum() < max(0.005 * raw.size, 0.20 * already):
        return cut
    if np.any(gain[:, step - 1] < np.maximum(50, 0.75 * moved)):
        return cut
    return cut + step if target > cut else cut - step


def supported_bright_cut(raw, selected, cut, refs, offset, proof, sigma, check):
    """Check a moderate two-axis edge displacement against pixels actually changing class."""
    _, mid, bright = refs
    span = bright - mid
    if not proof or proof["support"] < 500 or proof["bias"] < 0.10 or proof["gain"] < 0.02:
        return cut
    target = proof["target"]
    if abs(target - cut) < max(2, 0.06 * span) or not mid < target + offset <= bright:
        return cut
    left, right = sorted((int(cut), int(target)))
    if cv2.countNonZero(cv2.inRange(selected, left, right - 1)) < selected.size * 0.0075:
        return cut
    proposal = round((cut + 2 * target) / 3)
    candidate = confirm_bright_cut(raw, selected, cut, proposal, refs, check)
    if candidate == cut:
        return cut
    # Strong edges can coexist with a narrow shoulder rather than a second
    # mode. Verify both levels on a separately smoothed source histogram.
    check()
    peaks = measure_peaks(raw, sigma)
    if peaks is None:
        return cut
    _, _, _, measured_mid, measured_bright, distinct = peaks
    error = max(abs(measured_mid - mid), abs(measured_bright - bright))
    if not distinct or error > 0.10 * span:
        return cut
    return candidate


def confirm_bright_cut(raw, selected, cut, proposal, refs, check):
    """A global area change alone is not sufficient evidence of a shifted Si cut."""
    if proposal == cut:
        return cut
    _, mid, bright = refs
    counts, votes = _band_counts(
        raw, selected, cut, proposal, (mid + bright) / 2, bright - mid, check, dark=False
    )
    changed = counts.sum(axis=1)
    if min(changed) < max(32, 0.2 * changed.sum()) or np.any(3 * votes.sum(axis=1) < 2 * changed):
        return cut
    return proposal
