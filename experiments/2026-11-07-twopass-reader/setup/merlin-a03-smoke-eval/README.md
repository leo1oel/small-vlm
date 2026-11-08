# SMA-65 a03: retained-checkpoint smoke evaluation recovery

One fresh one-H100, four-CPU evaluation job per arm. No training call. Each
checkpoint-4 is the full-SHA verified output of the successful a02 four-step
training phase; its failed scoring completion remains preserved. Run exactly
the missing two-pass scores and 20 captions, LIMIT=20, PASSES=1, four evaluation
workers, MATH scoring and the approved cap/tolerances at 16c9545e. A separate
one-pass CPU judge remains required. Formal release still requires firstmate's
answer under the original smoke-failure rule.

The unmodified launcher is invoked through a shell Python observer. It runs the
same interpreter, source and argv, and exports only unhandled exception classes
and frame coordinates at production. It never opens a private log and exports
no exception message, locals, environment, arguments or credentials. A failed
recovery is not retried automatically. Original outputs and partials are kept.
