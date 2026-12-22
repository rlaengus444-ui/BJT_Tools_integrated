"""Three-way settings merge with separate snapshots of the view and the file."""
from __future__ import annotations

from copy import deepcopy
import os

from suite_input_schema import supports_tool_state


MISSING = object()
_OPAQUE = object()


def same(first, second):
    if first is second:
        return True
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(same(first[k], second[k]) for k in first)
    if isinstance(first, list):
        return len(first) == len(second) and all(same(a, b) for a, b in zip(first, second))
    return first == second


def _put(mapping, key, value):
    if value is MISSING:
        mapping.pop(key, None)
    else:
        mapping[key] = value


def _keyed(items, favorites):
    keyed = {}
    for index, item in enumerate(items if items is not MISSING else ()):
        key = (_OPAQUE, index)
        if favorites and isinstance(item, str):
            key = item
        elif not favorites and isinstance(item, dict):
            tool, role, path = item.get('key'), item.get('role'), item.get('path')
            if all(isinstance(part, str) for part in (tool, role, path)):
                key = tool, role, os.path.normcase(path)
        keyed.setdefault(key, item)
    return keyed


def _order(items, shared):
    return [key for key in items if key in shared]


def _ordered_values(items, original, wanted, reorder, favorites):
    rows = _order(original, items)
    if reorder:
        reordered = iter(_order(wanted, set(rows)))
        rows = [next(reordered) if key in wanted else key for key in rows]

    leading, pending = [], []
    before_key = {}
    anchored = False
    for key in _order(wanted, items):
        if key not in original:
            pending.append(key)
        else:
            if anchored:
                before_key[key] = pending
            else:
                leading = pending
            pending = []
            anchored = True
    if not anchored and not favorites:
        # With no shared entries, append favorites and prepend recent paths.
        leading, pending = pending, []
    order = leading
    for key in rows:
        order.extend(before_key.get(key, ()))
        order.append(key)
    order.extend(pending)
    return [items[key] for key in order]


def _merge_studio_list(before, wanted, expected, current, path, conflicts):
    favorites = path[-1] == 'favorites'
    if expected is MISSING:
        # Work from the displayed defaults when the file had no list yet.
        expected = before
        if current is MISSING:
            current = before
    before, wanted, expected, current = (
        _keyed(seq, favorites) for seq in (before, wanted, expected, current)
    )
    merged, accepted_view, accepted_disk = current.copy(), before.copy(), expected.copy()
    for key in dict.fromkeys((*before, *wanted)):
        previous, value = before.get(key, MISSING), wanted.get(key, MISSING)
        if same(previous, value):
            continue
        on_disk = current.get(key, MISSING)
        if same(on_disk, expected.get(key, MISSING)) or same(on_disk, value):
            snapshot = MISSING if value is MISSING else deepcopy(value)
            for mapping in (merged, accepted_view, accepted_disk):
                _put(mapping, key, snapshot)
        else:
            conflicts.add(path)

    shared_view = before.keys() & wanted.keys()
    reorder = _order(before, shared_view) != _order(wanted, shared_view)
    shared_disk = shared_view & expected.keys() & current.keys()
    if (reorder and _order(before, shared_disk) != _order(wanted, shared_disk)
            and _order(expected, shared_disk) != _order(current, shared_disk)
            and _order(wanted, shared_disk) != _order(current, shared_disk)):
        conflicts.add(path)
        reorder = False
    return (
        _ordered_values(merged, current, wanted, reorder, favorites),
        _ordered_values(accepted_view, before, wanted, reorder, favorites),
        _ordered_values(accepted_disk, expected, wanted, reorder, favorites),
    )


def _coupled_fields(path):
    # Reject the whole edit on a stale pair, even when different axes changed.
    if path == ('tools', 'arrange', 'inputs'):
        return (('sources', 'source_by_folder', 'placements', 'placement_order',
                 'selected_id', 'copied_id', 'current_layer'),)
    if len(path) == 3 and path[:2] == ('studio', 'profiles'):
        return (('width', 'height', 'dpi_x', 'dpi_y'), ('size_x', 'size_y', 'size_z'),
                ('initial_z', 'feeding_drop', 'recoating_rise'))
    if len(path) == 3 and path[0] == 'tools' and path[2] == 'variables':
        if path[1] in ('arrange', 'inspection', 'bjt'):
            return (('dpi_x_var', 'dpi_y_var', 'same_dpi_var'),
                    ('canvas_width_var', 'canvas_height_var'), ('width_var', 'height_var'))
        if path[1] == 'sequence_z':
            return (('initial_z_var', 'feeding_drop_var', 'recoating_rise_var'),)
    return ()


def _blocked_fields(path, old, wanted, baseline, latest, conflicts):
    blocked = set()
    for group in _coupled_fields(path):
        def changed(left, right):
            return {k for k in group if not same(left.get(k, MISSING), right.get(k, MISSING))}
        edits = changed(old, wanted)
        concurrent = changed(baseline, latest)
        if edits and concurrent and changed(latest, wanted):
            blocked.update(group)
            for key in (edits & concurrent or concurrent):
                conflicts.add((*path, key))
    return blocked


def merge(before, wanted, expected, current, *, path=(), conflicts):
    """Return the merged value and the snapshots advanced by accepted edits.

    Keep the startup value for untouched fields. An open window still shows
    that value and must detect a conflict if the user later edits the field.
    """
    if same(before, wanted):
        return current, before, expected
    if len(path) == 2 and path[0] == 'tools' and not supports_tool_state(path[1], current):
        conflicts.add(path)
        return current, before, expected
    if path in (('studio', 'favorites'), ('studio', 'recents')) and all(
        value is MISSING or isinstance(value, list) for value in (before, wanted, expected, current)
    ) and isinstance(wanted, list):
        return _merge_studio_list(before, wanted, expected, current, path, conflicts)

    if (isinstance(wanted, dict) and (wanted or isinstance(before, dict))
            and all(value is MISSING or isinstance(value, dict) for value in (before, expected, current))
            and not (isinstance(expected, dict) and current is MISSING)):
        old, baseline, latest = ({} if value is MISSING else value for value in (before, expected, current))
        merged, accepted_view, accepted_disk = latest.copy(), old.copy(), baseline.copy()
        blocked = _blocked_fields(path, old, wanted, baseline, latest, conflicts)
        for key in dict.fromkeys((*old, *wanted)):
            if key in blocked:
                continue
            values = merge(old.get(key, MISSING), wanted.get(key, MISSING), baseline.get(key, MISSING),
                           latest.get(key, MISSING), path=(*path, key), conflicts=conflicts)
            for mapping, value in zip((merged, accepted_view, accepted_disk), values):
                _put(mapping, key, value)
        return tuple(MISSING if prior is MISSING and not obj else obj
                     for prior, obj in zip((current, before, expected), (merged, accepted_view, accepted_disk)))

    if same(current, expected) or same(current, wanted):
        value = MISSING if wanted is MISSING else deepcopy(wanted)
        return value, value, value
    conflicts.add(path)
    return current, before, expected
