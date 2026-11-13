"""Exact future closeout jobs; no task creation or scheduler access."""
ARMS = ('n-twopass-rsep', 'n-reader-joint', 'n-none-twopass')
LABELS = ('n-twopass-rsep-s42-twopass', 'n-reader-joint-s42', 'n-none-twopass-s42-twopass')


def allowed():
    evaluations = []
    for arm in ARMS:
        evaluations.append('eval-' + arm + '-final-22667-a20')
        evaluations.extend('eval-' + arm + '-milestone-' + str(s) + '-a20' for s in (1000, 2500, 5000, 10000))
        if arm != 'n-reader-joint':
            evaluations.append('eval-' + arm + '-single-diagnostic-22667-a20')
    return {
        'posteval-a20': ('posteval-a20', evaluations),
        'final-judge-a15': ('final-judge-a15', ['judge-' + x + '-a15' for x in LABELS]),
        'checkpoint-return-a10': ('checkpoint-return-a10', ['return-' + x + '-a10' for x in ARMS]),
        'cost-a16': ('cost-a16', ['inference-cost-a16']),
        'periodfree-a17': ('periodfree-a17', ['imagenet65-a17']),
        'compare-a22': ('compare-a22', ['compare-a22']),
        'wandb-a23': ('wandb-a23', ['upload-completed-formals-a23']),
    }


def select(kind, stem):
    mapping = allowed(); assert kind in mapping
    folder, stems = mapping[kind]; assert stem in stems
    return folder, stem
