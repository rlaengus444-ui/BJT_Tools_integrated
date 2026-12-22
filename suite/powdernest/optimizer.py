"""Seeded mesh nesting: extreme points, mesh contacts, annealing and reinsertion.

All allowed rotation identities remain available, including identical AABBs.
This bounded heuristic provides no optimality certificate. Independent final
verification runs outside the search budget; elapsed includes that verification.
"""
from __future__ import annotations

from dataclasses import asdict
from numbers import Integral
import threading
import time
from typing import Callable

import numpy as np

from . import native
from .search import _Budget, _Search
from .types import Model, RequestItem, Result, Settings


def optimize(models: dict[str, Model], items: list[RequestItem], settings: Settings,
             cancel: threading.Event | None = None,
             progress: Callable[[dict], None] | None = None, *,
             policy=None, learn: bool = False, initial_placements=None) -> Result:
    """Return the best independently verified lexicographic layout.

    ``iterations`` fixes improvement moves after one greedy construction. With
    a sufficient time ceiling, identical inputs and seed reproduce the layout.
    Cancellation/time limit can interrupt construction and preserve the incumbent.
    Status describes termination; metadata ``complete`` distinguishes full/partial.
    """
    from .geometry import revalidate_model
    from .validation import validate

    if not isinstance(settings, Settings):
        raise TypeError('settings must be Settings')
    settings = Settings(**asdict(settings))
    if isinstance(settings.iterations, bool):
        raise ValueError('iterations must be a nonnegative integer, excluding booleans')
    if not isinstance(settings.seed, Integral) or isinstance(settings.seed, bool):
        raise ValueError('seed must be an integer')
    counts: dict[str, int] = {}
    for item in items:
        if not isinstance(item, RequestItem):
            raise TypeError('items must be RequestItem records')
        if (not isinstance(item.quantity, Integral) or isinstance(item.quantity, bool)
                or item.quantity < 0):
            raise ValueError('quantities must be nonnegative integers')
        if item.model_id not in models:
            raise ValueError(f'unknown model: {item.model_id}')
        counts[item.model_id] = counts.get(item.model_id, 0) + int(item.quantity)
    for key, model in models.items():
        if key != model.model_id:
            raise ValueError('model dictionary keys must equal model_id')
    requests = [RequestItem(key, count) for key, count in counts.items()]
    overall_start = time.perf_counter()
    native_before = native.status()['kernels']
    budget = _Budget(settings.time_limit, cancel)
    # Raw Model records and mutable imported meshes must pass solid validation
    # before they can support fit/volume certificates or collision decisions.
    checked_models = {key: revalidate_model(model, model_id=key)
                      for key, model in models.items()}
    search_class = _Search
    if settings.precision:
        from .precision import PrecisionSearch
        search_class = PrecisionSearch
    search = search_class(checked_models, requests, settings, budget, progress)
    if initial_placements is not None:
        try:
            initial_report = validate(models, requests, settings, initial_placements)
        except BaseException:
            search.engine.close()
            raise
        if not initial_report.get('valid', False):
            search.engine.close()
            raise ValueError('학습 시작 배치 검증 실패: ' + '; '.join(initial_report.get('errors', [])))
        search.starting = list(initial_placements)
    if settings.learning:
        from .rl import default_policy, OperatorPolicy
        if policy is not None and not isinstance(policy, OperatorPolicy):
            search.engine.close()
            raise TypeError('policy must be an OperatorPolicy')
        search.policy = default_policy() if policy is None else policy
        search.learn_updates = bool(learn)
        search.learning_stats.update(enabled=True, policy_before=search.policy.digest,
                                     requested=True, checkpoint_updates=search.policy.updates, alternating=bool(learn))
        context = search._learning_state([])
        if learn:
            search.policy.observe_context(context)
        else:
            supported, distance = search.policy.supports(context)
            search.learning_stats.update(context_distance=distance, context_supported=supported)
            if not supported:
                search.learning_stats.update(enabled=False, fallback='outside_training_context')
                search.policy = None
    # A complex but valid mesh may need longer to validate than the requested
    # packing time. Input/starting-layout checks must not exhaust the search
    # allowance before the first placement is even attempted.
    budget = _Budget(settings.time_limit, cancel)
    search.budget = budget
    preparation_elapsed = budget.start-overall_start
    try:
        best = search.run()
    finally:
        search.engine.close()
    search_elapsed = time.perf_counter() - budget.start
    reason = budget.reason or ('iterations' if settings.iterations is not None else 'finished')

    balance_checkpoint, balanced_proposal = None, None
    balance_report = {}
    if settings.xy_balance != 'off' and not learn:
        from .balance import balance_xy
        balance_checkpoint = list(best)
        search.emit(force=True, status='xy_balancing')
        try:
            best, balance_report = balance_xy(checked_models, settings, best, engine=search.engine,
                                             cancel=cancel, progress=progress)
            # The postprocessor cannot trade inventory, poses or Z positions
            # for symmetry, even if a future implementation makes a mistake.
            signature = lambda layout: sorted((p.model_id, p.copy_index, p.rotation_id, p.position[2])
                                               for p in layout)
            if signature(best) != signature(balance_checkpoint):
                raise ValueError('XY adjustment changed inventory, a rotation or a Z coordinate')
            balanced_proposal = list(best)
        except Exception as exc:
            best = list(balance_checkpoint)
            balance_report = {'enabled': True, 'mode': settings.xy_balance, 'applied': False,
                              'fallback': str(exc), 'final_validation_passed': False}
        finally:
            search.engine.close()
    elif settings.xy_balance != 'off':
        balance_report = {'enabled': False, 'skipped': 'training_episode'}

    # Fresh independent count/transform/wall/material/gap checks are mandatory,
    # outside the search deadline. A geometry failure is never exported as valid.
    verification_started = time.perf_counter()
    search.emit(force=True, status='validating')
    validation = validate(models, requests, settings, best)
    validation_recovery = False
    if not validation.get('valid') and balance_checkpoint is not None and list(best) != balance_checkpoint:
        balance_report['fallback'] = 'postprocessing_failed_independent_validation'
        balance_report['rejected_validation'] = validation
        best = list(balance_checkpoint)
        validation = validate(models, requests, settings, best)
        validation_recovery = True
    precision_checkpoint = getattr(search, 'precision_checkpoint', None)
    if precision_checkpoint is not None:
        standard_validation = (validation if list(best) == precision_checkpoint else
                               validate(models, requests, settings, precision_checkpoint))
        search.precision_stats['standard_validation'] = standard_validation
        if standard_validation.get('valid') and (
                not validation.get('valid') or search.score(precision_checkpoint) < search.score(best)):
            best, validation = list(precision_checkpoint), standard_validation
            validation_recovery = True
            search.precision_stats['selected'] = 'standard_checkpoint'
            if search.stage_report:
                search.stage_report['selected'] = 'standard_checkpoint'
    checkpoint = search.rl_checkpoint
    if checkpoint is not None:
        search.stage_report['algorithm']['validation'] = (standard_validation if precision_checkpoint is not None else validation)
        checkpoint_validation = validate(models, requests, settings, checkpoint)
        search.stage_report['reinforcement']['validation'] = checkpoint_validation
        if checkpoint_validation.get('valid') and (
                not validation.get('valid') or search.score(checkpoint) < search.score(best)):
            best, validation = list(checkpoint), checkpoint_validation
            validation_recovery = True
            search.stage_report['selected'] = 'reinforcement'
            search.stage_report['algorithm_rejected_by_final_verification'] = True
        elif not checkpoint_validation.get('valid'):
            search.stage_report['reinforcement']['rejected_by_final_verification'] = True
            search.stage_report['selected'] = 'algorithm' if validation.get('valid') else 'none'
    if not validation.get('valid', False):
        validation_recovery = True
        baseline_validation = validate(models, requests, settings, search.initial)
        if baseline_validation.get('valid', False):
            best, validation = search.initial, baseline_validation
            if search.stage_report:
                search.stage_report['selected'] = 'initial'
        else:
            best = []
            validation = validate(models, requests, settings, best)
            if search.stage_report:
                search.stage_report['selected'] = 'empty'
    if balance_report.get('enabled'):
        balance_report['applied'] = balanced_proposal is not None and list(best) == balanced_proposal
        balance_report['final_validation_passed'] = bool(validation.get('valid'))
        if not balance_report['applied']:
            if list(best) == balance_checkpoint and 'before' in balance_report:
                balance_report['after'] = balance_report['before']
            else:
                try:
                    from .balance import XYBalancer
                    scorer = XYBalancer(checked_models, settings, best, engine=search.engine)
                    points = np.asarray([p.position[:2] for p in best], dtype=float).reshape((-1, 2))
                    balance_report['after'] = scorer.metrics(points)
                except Exception as exc:
                    balance_report.pop('after', None)
                    balance_report['metrics_error'] = str(exc)
            balance_report['changed'] = False
            balance_report.setdefault('fallback', 'search_checkpoint_selected_by_final_verification')
    placed_counts: dict[str, int] = {}
    if precision_checkpoint is not None:
        search.precision_stats['final_objective'] = search.score(best)
    for p in best:
        placed_counts[p.model_id] = placed_counts.get(p.model_id, 0) + 1
    unplaced = {key: count - placed_counts.get(key, 0) for key, count in counts.items()
                if count > placed_counts.get(key, 0)}
    valid = bool(validation.get('valid', False))
    complete = valid and not unplaced
    if cancel is not None and cancel.is_set():
        reason = 'cancelled'
    if not valid:
        status = 'validation_failed'
    elif reason == 'cancelled':
        status = 'cancelled'
    elif search.certificate:
        status = 'proven_infeasible'
    elif reason == 'time_limit':
        status = 'time_limit'
    else:
        status = 'best_found' if best or complete else 'not_found'
    feasibility = ('unknown' if not valid else 'feasible' if complete else 'proven_infeasible' if search.certificate
                   else 'partial' if best else 'unknown')
    native_report = native.status()
    native_report['kernels'] = {key: value - native_before.get(key, 0)
                                for key, value in native_report['kernels'].items()
                                if value != native_before.get(key, 0)}
    result = Result(
        placements=list(best), unplaced=unplaced, status=status,
        elapsed=time.perf_counter() - overall_start, height=float(search.height(best)),
        seed=int(settings.seed), iterations=search.iterations,
        initial_score=search.initial_score, validation=validation,
        metadata={'requested': search.requested, 'placed': len(best), 'complete': complete,
                  'objective': search.score(best), 'termination': reason,
                  'native_backend': native_report,
                  'feasibility': feasibility, 'optimality_proven': False,
                  'height_lower_bound_mm': max(0., search.height_lower_bound),
                  'early_stop_at_height_bound': reason == 'height_bound',
                  'infeasibility_certificate': search.certificate,
                  'conservative_envelope_blocked_models': sorted(search.impossible),
                  'search_elapsed': search_elapsed,
                  'preparation_elapsed': preparation_elapsed,
                  'input_preparation_outside_search_budget': True,
                  'verification_elapsed': time.perf_counter() - verification_started,
                  'verification_outside_search_budget': True,
                  'candidate_checks': search.candidate_checks,
                  'quality_search': dict(search.quality_stats),
                  'initial_strategy': search.initial_strategy,
                  'reinforcement_learning': dict(search.learning_stats),
                  'staged_search': dict(search.stage_report),
                  'precision_search': dict(getattr(search, 'precision_stats', {})),
                  'xy_balance': balance_report,
                  'destroy_operator_weights': dict(search.operator_weights),
                  'destroy_operators': {key: dict(value) for key, value in search.operator_stats.items()},
                  'callback_errors': search.callback_errors,
                  'validation_recovery': validation_recovery,
                  'mode': settings.mode,
                  'rotation_policy': 'all allowed rotation identities; no AABB deduplication',
                  'deterministic_if_budget_sufficient': settings.iterations is not None,
                  'limitations': ['Finite extreme-point/contact/grid candidates; narrow cavities may be missed.',
                                  'Seeded local search gives no global optimality certificate.',
                                  'AABB mode is conservative; final mesh verification is mandatory.',
                                  'Geometry claims apply to tessellated meshes and recorded CAD error margins.']})
    search.best, search.best_score = list(best), search.score(best)
    search.emit(force=True, status=status)
    return result
