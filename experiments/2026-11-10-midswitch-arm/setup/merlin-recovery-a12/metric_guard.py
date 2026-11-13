"""Read only public numeric Trainer records from the child stream; never open logs.

Does not import or patch the model/trainer. A violating child process group is
terminated by the worker. Checkpoint log_history must corroborate every record.
"""
import ast
import json
import math
import re
import statistics


class GateFailure(RuntimeError):
    def __init__(self, rule, **values):
        self.rule, self.values = rule, values
        super().__init__(rule)


def parse_record(line):
    """Read only the opt-in, full-precision public protocol; never rounded stdout."""
    prefix = 'svlm-public-training-metrics: '
    if not line.startswith(prefix):
        return None
    try:
        payload = json.loads(line[len(prefix):])
    except (ValueError, TypeError):
        raise GateFailure('invalid-public-metric-json') from None
    if not isinstance(payload, dict) or payload.get('schema') != 1:
        raise GateFailure('invalid-public-metric-schema')
    value = payload.get('metrics')
    if not isinstance(value, dict) or not {'loss', 'grad_norm', 'step'} <= value.keys():
        raise GateFailure('invalid-training-record')
    allowed = re.compile(r'^(loss|grad_norm|learning_rate|epoch|step|num_input_tokens_seen|peak_memory_allocated_gib|step_time_s|samples_seen(_session)?|total_flos|train_runtime|train_tokens_per_second|tflops_per_gpu|caption_[a-z_]+|route_[a-z_0-9]+)$')
    if any(not isinstance(k, str) or not allowed.fullmatch(k) for k in value):
        raise GateFailure('unexpected-public-metric-field')
    marked = payload.get('nonfinite_fields')
    if not isinstance(marked, list) or any(not isinstance(k, str) for k in marked):
        raise GateFailure('invalid-nonfinite-marker')
    result = dict(value)
    for key in marked:
        if result.get(key) not in ('nan', 'inf', '-inf'):
            raise GateFailure('invalid-nonfinite-marker')
        result[key] = float(result[key])
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in result.values()):
        raise GateFailure('nonnumeric-training-record')
    if {k for k, v in result.items() if not math.isfinite(v)} != set(marked):
        raise GateFailure('invalid-nonfinite-marker')
    return result


def relative(actual, reference, tolerance, keys=('loss',)):
    report = {}
    for k in keys:
        a, b = float(actual[k]), float(reference[k])
        error = abs(a - b) / max(abs(b), 1e-30)
        report[k] = dict(actual=a, reference=b, relative_error=error, tolerance=tolerance)
        if not math.isfinite(a) or error > tolerance:
            raise GateFailure('step1-anchor', metrics=report)
    return report


class Guard:
    def __init__(self, pr, arm, smoke, anchor=None, reader_guard_shift=680):
        self.pr, self.arm, self.smoke, self.anchor = pr, arm, smoke, anchor
        self.rows, self.anchor_result = [], None
        assert reader_guard_shift in (0, 680)
        self.reader_guard_shift, self.reader_check_result = reader_guard_shift, None

    def update(self, row):
        row = dict(row)
        step = len(self.rows) + 1
        if 'step' in row and row['step'] != step:
            raise GateFailure('nonsequential-training-record', expected=step, actual=row['step'])
        row['step'] = step
        self.rows.append(row)
        for key, value in row.items():
            if not math.isfinite(value):
                raise GateFailure('nonfinite', step=step, key=key, value=str(value))
        if self.pr in (101,115) or (self.pr == 102 and self.arm in ('n-twopass','n-twopass-rsep','n-none-twopass')):
            # The approved model returns only two-pass CE. Trainer loss averages
            # independently normalized microbatch means; this diagnostic pools
            # token sums/counts. They need not be equal under accumulation.
            # Objective flags/source and both original step-1 anchors stay checked.
            forbidden = {'caption_single_ce','caption_self_distill_kl'} & row.keys()
            if forbidden or 'caption_two_pass_ce' not in row:
                raise GateFailure('two-pass-objective',step=step,forbidden=sorted(forbidden),loss=row['loss'],caption_two_pass_ce=row.get('caption_two_pass_ce'))
        if step == 1 and self.anchor:
            if self.anchor.get('mode', 'strict') == 'diagnostic':
                if self.pr != 114 or self.arm != 'n-midswitch' or self.smoke:
                    raise GateFailure('invalid-diagnostic-anchor-scope')
                for key, expected in self.anchor['first_batch'].items():
                    if row.get(key) != expected:
                        raise GateFailure('first-batch-identity', key=key, actual=row.get(key), expected=expected)
                try:
                    metrics = relative(row, self.anchor['row'], self.anchor['tolerance'], self.anchor['keys'])
                    within = True
                except GateFailure as error:
                    if error.rule != 'step1-anchor':
                        raise
                    metrics, within = error.values['metrics'], False
                self.anchor_result = dict(mode='diagnostic', within_previous_tolerance=within, metrics=metrics)
            else:
                self.anchor_result = relative(row, self.anchor['row'], self.anchor['tolerance'], self.anchor['keys'])
        if self.smoke:
            if row['peak_memory_allocated_gib'] >= 80:
                raise GateFailure('smoke-memory', step=step, peak=row['peak_memory_allocated_gib'])
            if self.arm.startswith('x-route-'):
                for i in range(1, 29):
                    if abs(row[f'route_keep_l{i:02}'] - 1) > 1e-6:
                        raise GateFailure('smoke-keep', step=step, layer=i, keep=row[f'route_keep_l{i:02}'])
                if abs(row['route_gate'] - 0.95257413) > 1e-4 or row['route_penalty_weight'] != 0:
                    raise GateFailure('smoke-gate-or-penalty', step=step, gate=row['route_gate'], penalty=row['route_penalty_weight'])
            if self.pr == 89 and not all(row[k] > 0 for k in ('caption_single_ce','caption_two_pass_ce','caption_self_distill_kl')):
                raise GateFailure('smoke-selfdistill-components', step=step)
        elif self.pr in (101,102) and step == self.reader_guard_shift + 200:
            offset = self.reader_guard_shift
            median = statistics.median(r['grad_norm'] for r in self.rows[offset+19:offset+200])
            worst = max(self.rows[offset:offset+200], key=lambda r:r['grad_norm'])
            result = dict(step=step, window=[offset+1,offset+200], median_window=[offset+20,offset+200], offending_step=worst['step'], grad_norm=worst['grad_norm'], median=median, threshold=10*median)
            if worst['grad_norm'] > 10 * median:
                raise GateFailure('reader-grad-spike', **result)
            self.reader_check_result = dict(status='passed', **result)
        elif not self.smoke and self.pr == 94:
            if step > 680:
                high = sum(r['grad_norm'] > 10 for r in self.rows[-500:] if r['step'] > 680)
                if row['grad_norm'] > 1000 or high > 30:
                    raise GateFailure('router-grad-spike', step=step, grad_norm=row['grad_norm'], above10_in500=high)
            if step > 2267:
                keep = statistics.mean(r['route_keep'] for r in self.rows[-50:])
                if keep < 0.03:
                    raise GateFailure('router-collapse', step=step, mean_keep_50=keep)
        return row


def startup_record(line):
    """Only fixed numeric/enum startup facts; no arbitrary text is published."""
    result = {}
    m = re.search(r'• (self_distill_teacher|visual_expert|separate_image_reader):\s*([0-9.,MKBG]+ \([0-9.]+% of [0-9.,MKBG]+\))\s*\[(trainable|frozen)\]', line)
    if m:
        result = dict(kind='parameters', component=m[1], count=m[2].strip(), state=m[3])
    m = re.search(r'\b(model|vision_model|connector|reader|separate_image_reader|self_distill_teacher) lr: ([0-9.e+-]+), weight_decay: ([0-9.e+-]+)', line)
    if m:
        result = dict(kind='optimizer', group=m[1], lr=float(m[2]), weight_decay=float(m[3]))
    if 'Training throughput levers applied:' in line:
        payload = line.split('Training throughput levers applied:', 1)[1]
        applied, _, skipped = payload.partition('; skipped:')
        result = dict(kind='throughput', flex_applied=bool(re.search(r"['\"]flex_attention['\"]", applied)), source_reader_sdpa='source-routed attention readers keep SDPA' in skipped)
    return result or None
