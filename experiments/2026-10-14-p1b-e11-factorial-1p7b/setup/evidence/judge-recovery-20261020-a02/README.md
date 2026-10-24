# PR73 judge dependency recovery, 2026-10-20

The four original a01 workers failed on import before any API evaluation. Public stack locations identify the missing CAPEval package; the archived outputs-empty assertion confirms no scored rows exist. Original jobs, outputs and controller records remain retained. The a01 STOP fence and controller error are terminal; never invoke it again.

The a02 bundle adds only the original CAPEval Python package and ground-truth captions to the local verified inputs. Actual approved imports and preparation pass offline for four 300-image caption sets, with API requests disabled. Three CPU fixtures pass. Source, parameters, captions, checklist and judge configuration are unchanged. The dependency manifest and original file SHA256 are archived alongside the source.

Four a02 CPU jobs were submitted once at 10:51 UTC. One finite controller waits for verified X-dist captions before releasing the fifth; a failed replacement judge stops remaining release. It has no automatic retries. Do not invoke it again or mistake the observer snapshot for live state. Recurring chat automation remains paused.

`transfer-and-validation.json` binds every archived public file to its source, full byte count and SHA256. Raw launch templates, credential contents and private logs are excluded. `observation.json` records actual observation time. Successful GPU evaluations remain in the existing results archive and are not repeated.
